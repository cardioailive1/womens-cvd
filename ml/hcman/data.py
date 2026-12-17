"""Turn the adapter's study tables into model-ready tensors.

All fitted statistics (the tabular EHR model and its feature list, lab z-scores, ELM weights)
come from the TRAINING split only and are saved with the model so inference applies the same
transform. Training women get out-of-fold EHR scores (hcman.ehr_model).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from mcp_adapter import concepts as C
from mcp_adapter.config import StudyConfig
from mcp_adapter.features.labs_ehr import LabEncoder
from mcp_adapter.features.repro import FEATURE_NAMES
from mcp_adapter.features.waveforms import ECHO_VIEWS, N_SAMPLES, load_echo, load_ecg

from .ehr_model import EHRModel, N_SCORES, featurize

COND_Y = [f"y_{c}" for c in C.CONDITION_ORDER]


def _opt_int(v):
    return None if v is None or pd.isna(v) else int(v)


@dataclass
class Preprocessors:
    ehr: EHRModel | None             # fitted during fine-tuning (None after pre-training)
    labs: LabEncoder
    sites: list[str]
    def save(self, path): Path(path).write_bytes(pickle.dumps(self))
    @staticmethod
    def load(path) -> "Preprocessors": return pickle.loads(Path(path).read_bytes())


class StudyData:
    def __init__(self, study_dir: str | Path, cfg: StudyConfig, pre: Preprocessors | None = None):
        d = Path(study_dir)
        t = {n: pd.read_pickle(d / f"{n}.pkl") for n in
             ("cohort", "labels", "repro", "measurements", "ehr_tokens", "ecg_records", "echo_records")}
        self.cfg = cfg
        self.cohort = t["cohort"].merge(t["labels"], on="person_id").merge(t["repro"], on="person_id")
        ids = self.cohort.person_id.tolist()
        train_ids = self.cohort.loc[self.cohort.split == "train", "person_id"]
        if pre is None:
            pre = Preprocessors(
                ehr=None,
                labs=LabEncoder(window_days=cfg.labs_window_days).fit(t["measurements"], train_ids),
                sites=sorted(self.cohort.loc[self.cohort.split == "train", "site"].astype(str).unique()))
        self.pre = pre
        self.ehr_scores, self.ehr_present = self._ehr(t["ehr_tokens"], ids, train_ids, cfg)
        self.labs = pre.labs.transform(t["measurements"], ids)
        self.ecg = t["ecg_records"].set_index("person_id").path.to_dict() if len(t["ecg_records"]) else {}
        self.echo = {pid: g for pid, g in t["echo_records"].groupby("person_id")} if len(t["echo_records"]) else {}
        self.cohort["site_id"] = self.cohort.site.astype(str).map({s: i for i, s in enumerate(pre.sites)}).fillna(-1)
        # fairness groups: Black (8516) vs not; unknown race (0 / missing) is masked
        r = self.cohort.race_concept_id.fillna(0)
        self.cohort["fair_group"] = np.where(r == C.BLACK_RACE_CONCEPT_ID, 1, np.where(r == 0, -1, 0))

    def _ehr(self, tokens, ids, train_ids, cfg):
        """Scores of the tabular EHR model: out-of-fold for training women, full-fit otherwise."""
        # an already-fitted EHR model keeps the window it was built with; a new one takes the config's
        incl = (getattr(self.pre.ehr, "include_index_day", False) if self.pre.ehr is not None
                else bool((cfg.ehr_model or {}).get("include_index_day", False)))
        feats = featurize(tokens, ids, cfg.lookback_days, incl)
        tr = self.cohort.set_index("person_id").loc[list(train_ids)].reset_index()
        refit = self.pre.ehr is None
        if refit:
            self.pre.ehr = EHRModel(**{k: v for k, v in (cfg.ehr_model or {}).items() if k in
                                       ("kind", "C", "min_count", "min_class", "n_folds", "xgb",
                                        "include_index_day")},
                                    seed=cfg.seed).fit_vocab(feats, tr.person_id)
        m = self.pre.ehr
        X_tr = m.matrix(feats, tr.person_id.tolist())
        S_tr = m.oof_scores(X_tr, tr) if refit else None
        if refit:
            m.fit(X_tr, tr)
        X = m.matrix(feats, ids)
        S = m.scores(X)
        present = m.present(X)
        scores = {int(p): S[i] for i, p in enumerate(ids)}
        if S_tr is not None:
            scores.update({int(p): S_tr[i] for i, p in enumerate(tr.person_id)})
        return scores, {int(p): bool(present[i]) for i, p in enumerate(ids)}

    def split(self, name: str, **kw) -> "HCMANDataset":
        return HCMANDataset(self, self.cohort[self.cohort.split == name].reset_index(drop=True), **kw)

    def repro_matrix(self, name: str = "train") -> torch.Tensor:
        return torch.tensor(self.cohort.loc[self.cohort.split == name, FEATURE_NAMES].to_numpy(np.float32))


class HCMANDataset(Dataset):
    def __init__(self, data: StudyData, rows: pd.DataFrame, echo_frames: int = 8,
                 load_imaging: bool = True, load_echo: bool | None = None):
        """load_imaging=False skips ECG and echo (EHR-only ablation). load_echo=False keeps ECG
        but skips echo, for training before echo access is granted; echo then counts as missing."""
        self.d, self.rows, self.T = data, rows, echo_frames
        self.load_ecg = load_imaging
        self.load_echo = load_imaging if load_echo is None else (load_imaging and load_echo)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows.iloc[i]
        pid = r.person_id
        item = {"person_id": int(pid)}
        ecg = np.zeros((12, N_SAMPLES), np.float32); has_ecg = False
        src = self.d.cfg.ecg_source
        if self.load_ecg and pid in self.d.ecg:
            try:
                ecg, has_ecg = load_ecg(self.d.ecg[pid], src.kind), True
            except Exception:
                pass
        item["ecg"], item["ecg_present"] = ecg, has_ecg

        V, T = len(ECHO_VIEWS), self.T
        echo = np.zeros((V * T, 3, 224, 224), np.float32) if self.load_echo else np.zeros((V * T, 3, 1, 1), np.float32)
        fmask = np.zeros(V * T, bool)
        if self.load_echo and pid in self.d.echo:
            for _, rec in self.d.echo[pid].iterrows():
                v = ECHO_VIEWS.index(rec.view) if rec.get("view") in ECHO_VIEWS else None
                if v is None:
                    continue
                try:
                    echo[v * T:(v + 1) * T] = load_echo(rec.path, T, _opt_int(rec.get("ed_frame")),
                                                         _opt_int(rec.get("es_frame")))
                    fmask[v * T:(v + 1) * T] = True
                except Exception:
                    pass
        item["echo"], item["echo_mask"] = echo, fmask

        item["ehr_scores"] = self.d.ehr_scores.get(int(pid), np.zeros(N_SCORES, np.float32))
        item["ehr_present"] = self.d.ehr_present.get(int(pid), False)
        item["labs"] = self.d.labs[pid]
        item["repro"] = r[FEATURE_NAMES].to_numpy(np.float32)
        item["y_condition"] = r[COND_Y].to_numpy(np.float32)
        for k in ("mace", "postpartum_cvd", "atypical", "fmd_trigger", "risk_tier"):
            item[f"y_{k}"] = float(r[f"y_{k}"]); item[f"m_{k}"] = float(r[f"m_{k}"])
        item["site_id"] = int(r.site_id); item["fair_group"] = int(r.fair_group)
        return item


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    B = len(items)
    out: dict[str, torch.Tensor] = {}
    out["person_id"] = torch.tensor([x["person_id"] for x in items])
    out["ecg"] = torch.from_numpy(np.stack([x["ecg"] for x in items]))
    out["ecg_present"] = torch.tensor([x["ecg_present"] for x in items])
    out["echo"] = torch.from_numpy(np.stack([x["echo"] for x in items]))
    out["echo_mask"] = torch.from_numpy(np.stack([x["echo_mask"] for x in items]))
    out["ehr_scores"] = torch.from_numpy(np.stack([x["ehr_scores"] for x in items]).astype(np.float32))
    out["ehr_present"] = torch.tensor([x["ehr_present"] for x in items])
    for key, width in (("labs", 3),):
        L = max(1, max(len(x[key]) for x in items))
        arr = np.zeros((B, L, width), np.float32); m = np.zeros((B, L), bool)
        for i, x in enumerate(items):
            n = len(x[key]); arr[i, :n] = x[key]; m[i, :n] = True
        out[key], out[f"{key}_mask"] = torch.from_numpy(arr), torch.from_numpy(m)
    out["repro"] = torch.from_numpy(np.stack([x["repro"] for x in items]))
    out["y_condition"] = torch.from_numpy(np.stack([x["y_condition"] for x in items]))
    for k in ("mace", "postpartum_cvd", "atypical", "fmd_trigger", "risk_tier"):
        out[f"y_{k}"] = torch.tensor([x[f"y_{k}"] for x in items], dtype=torch.float32)
        out[f"m_{k}"] = torch.tensor([x[f"m_{k}"] for x in items], dtype=torch.float32)
    out["site_id"] = torch.tensor([x["site_id"] for x in items])
    out["fair_group"] = torch.tensor([x["fair_group"] for x in items])
    return out
