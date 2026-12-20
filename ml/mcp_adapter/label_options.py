"""Candidate label definitions for PPCM and CMD/INOCA, counted before anyone decides on them.

Nothing here changes the labels the model trains on. `compare_label_options` rebuilds the condition
labels for the cohort under each candidate definition and reports how many positives each split
would get, aggregate and small-cell suppressed (proposal of 18 Dec 2026).

PPCM, wider: O90.3 as today, OR a new cardiomyopathy (I42, I43) or heart-failure (I50) code from 30 days
    before to 150 days after a delivery (the clinical window: last month of pregnancy to 5 months
    postpartum), in a woman with no cardiomyopathy or heart-failure code earlier than 280 days before
    that delivery (no known disease before the pregnancy).
CMD/INOCA, stricter: an I20.81 / I25.85 code counts only with supporting procedure evidence, either
    a coronary function test (CPT 93571-93572: flow reserve / pressure wire) within 365 days of the
    code, or a coronary angiogram (CPT 93454-93461) from 365 days before to 30 days after the code
    with no PCI or CABG within 90 days after that angiogram (a proxy for non-obstructive arteries).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backend import Backend
from .config import StudyConfig
from .labels import condition_labels
from .privacy import suppress

CPT_GROUPS: dict[str, list[str]] = {
    "proc_coronary_angio": [str(c) for c in range(93454, 93462)],
    "proc_coronary_function": ["93571", "93572"],
    "proc_pci": ["92920", "92921", "92924", "92925", "92928", "92929", "92933", "92934", "92937",
                 "92938", "92941", "92943", "92944"] + [f"C96{n:02d}" for n in range(0, 9)],
    "proc_cabg": [str(c) for c in range(33510, 33517)] + [str(c) for c in range(33517, 33524)]
                 + [str(c) for c in range(33533, 33537)],
}
PPCM_WINDOW = (-30, 150)            # days from delivery: last month of pregnancy to 5 months postpartum
PPCM_PRIOR_FREE_DAYS = 280          # no cardiomyopathy / HF before the pregnancy
CMD_FUNCTION_DAYS = 365
CMD_ANGIO_WINDOW = (-365, 30)       # angiogram relative to the CMD code
CMD_NO_REVASC_DAYS = 90


def cohort_procedures(be: Backend, cfg: StudyConfig) -> pd.DataFrame:
    """Coronary angiography, coronary function testing, PCI and CABG (CPT4 / HCPCS) for cohort women.
    Needs the cohort registered (queries.register_cohort)."""
    from .queries import COHORT_VIEW, _q
    cdm, voc = cfg.cdm_schema, cfg.vocab_schema
    cases = " ".join(f"WHEN c.concept_code IN ({', '.join(_q(x) for x in codes)}) THEN {_q(g)}"
                     for g, codes in CPT_GROUPS.items())
    allc = ", ".join(_q(x) for codes in CPT_GROUPS.values() for x in codes)
    return be.sql(f"""
SELECT DISTINCT po.person_id, CASE {cases} END AS grp, CAST(po.procedure_date AS DATE) AS event_date,
       ch.index_date
FROM {cdm}.procedure_occurrence po
JOIN {voc}.concept c ON c.concept_id = po.procedure_concept_id
JOIN {COHORT_VIEW} ch ON ch.person_id = po.person_id
WHERE c.vocabulary_id IN ('CPT4', 'HCPCS') AND c.concept_code IN ({allc})
""")


def _days(a: pd.Series, b: pd.Series) -> pd.Series:
    return (pd.to_datetime(a) - pd.to_datetime(b)).dt.days


def ppcm_wide_events(ev: pd.DataFrame) -> pd.DataFrame:
    """ev with extra cond_PPCM rows for peripartum cardiomyopathy / HF codes (see module docstring)."""
    deliv = ev[ev.grp == "repro_delivery"][["person_id", "event_date"]].rename(columns={"event_date": "deliv"})
    cm = ev[ev.grp.isin(["out_cardiomyopathy", "out_heart_failure"])]
    if cm.empty or deliv.empty:
        return ev
    m = cm.merge(deliv, on="person_id")
    d = _days(m.event_date, m.deliv)
    m = m.assign(d=d)
    hit = m[d.between(*PPCM_WINDOW)]
    # no cardiomyopathy / HF code before the pregnancy that this delivery ends
    early = m[m.d < -PPCM_PRIOR_FREE_DAYS][["person_id", "deliv"]].drop_duplicates().assign(prior=True)
    hit = hit.merge(early, on=["person_id", "deliv"], how="left")
    hit = hit[hit.prior.isna()]
    new = hit[ev.columns].drop_duplicates().assign(grp="cond_PPCM")
    return pd.concat([ev, new], ignore_index=True).drop_duplicates()


def cmd_strict_events(ev: pd.DataFrame, procs: pd.DataFrame) -> pd.DataFrame:
    """ev with CMD/INOCA codes kept only when procedure evidence supports them."""
    cmd = ev[ev.grp == "cond_CMD_INOCA"]
    rest = ev[ev.grp != "cond_CMD_INOCA"]
    if cmd.empty:
        return ev
    p = procs[["person_id", "grp", "event_date"]].rename(columns={"grp": "pgrp", "event_date": "pdate"})
    m = cmd.reset_index().merge(p, on="person_id")
    d = _days(m.pdate, m.event_date)
    func = m[(m.pgrp == "proc_coronary_function") & (d.abs() <= CMD_FUNCTION_DAYS)]["index"]
    angio = m[(m.pgrp == "proc_coronary_angio") & d.between(*CMD_ANGIO_WINDOW)][["index", "person_id", "pdate"]]
    revasc = p[p.pgrp.isin(["proc_pci", "proc_cabg"])].rename(columns={"pdate": "rdate"})[["person_id", "rdate"]]
    a = angio.merge(revasc, on="person_id", how="left")
    dr = _days(a.rdate, a.pdate)
    bad = a[dr.between(0, CMD_NO_REVASC_DAYS)][["index", "pdate"]].drop_duplicates().assign(bad=True)
    clean = angio.merge(bad, on=["index", "pdate"], how="left")
    clean = clean[clean.bad.isna()]["index"]
    keep = set(func) | set(clean)
    return pd.concat([rest, cmd.loc[cmd.index.isin(keep)]], ignore_index=True)


def compare_label_options(study_dir: str | Path, cfg: StudyConfig, procs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Positives per split for PPCM and CMD/INOCA under the current and candidate definitions.
    Reads cohort.pkl and code_events.pkl from build_study; procs from cohort_procedures (CMD rows are
    left out if it is None). Aggregate and suppressed below cfg.min_cell_size."""
    d = Path(study_dir)
    cohort = pd.read_pickle(d / "cohort.pkl")
    ev = pd.read_pickle(d / "code_events.pkl")
    split = cohort.set_index("person_id").split

    def count(e, cond):
        y = condition_labels(e, cohort, cfg)[f"y_{cond}"]
        s = split.reindex(y.index)
        return {k: int(y[s == k].sum()) for k in ("train", "val", "test")} | {"total": int(y.sum())}

    rows = [{"condition": "PPCM", "definition": "current: O90.3 only", **count(ev, "PPCM")},
            {"condition": "PPCM", "definition": "wider: O90.3, or new I42/I43/I50 from 30 d before to 150 d "
                                                "after delivery", **count(ppcm_wide_events(ev), "PPCM")},
            {"condition": "CMD_INOCA", "definition": "current: I20.81 / I25.85", **count(ev, "CMD_INOCA")}]
    if procs is not None:
        rows.append({"condition": "CMD_INOCA", "definition": "stricter: code + coronary function test, or "
                     "angiogram without PCI/CABG", **count(cmd_strict_events(ev, procs), "CMD_INOCA")})
    out = pd.DataFrame(rows)
    out["test_reportable"] = np.where(out.test >= cfg.min_cell_size, "yes", "no (<11 in test)")
    out = suppress(out, ["train", "val", "test", "total"], cfg.min_cell_size)
    # a row's total is the sum of its splits: hide it when any split is hidden, or the hidden
    # count could be worked out by subtraction
    hidden = out[["train", "val", "test"]].apply(lambda r: r.astype(str).str.startswith("<").any(), axis=1)
    out.loc[hidden, "total"] = "suppressed"
    return out


# ---- approved definitions (labels: in study.yaml, decided 20 Dec 2026) --------------------------

def needs_procedures(cfg: StudyConfig) -> bool:
    return (cfg.label_definitions or {}).get("cmd_inoca_definition", "code") == "strict"


def apply_label_definitions(ev: pd.DataFrame, cfg: StudyConfig, procs: pd.DataFrame | None) -> pd.DataFrame:
    """The events the condition labels are built from, under the configured definitions.
    Only the label input changes: code_events.pkl and the reproductive features keep the raw events."""
    d = cfg.label_definitions or {}
    ppcm, cmd = d.get("ppcm_definition", "o90_3"), d.get("cmd_inoca_definition", "code")
    if ppcm not in ("o90_3", "wide") or cmd not in ("code", "strict"):
        raise ValueError(f"labels: ppcm_definition must be o90_3 or wide, cmd_inoca_definition code or "
                         f"strict (got {ppcm!r}, {cmd!r})")
    if ppcm == "wide":
        ev = ppcm_wide_events(ev)
    if cmd == "strict":
        if procs is None:
            raise ValueError("cmd_inoca_definition: strict needs the coronary procedures (cohort_procedures)")
        ev = cmd_strict_events(ev, procs)
    return ev


AFFECTED = {"ppcm_definition": "y_PPCM", "cmd_inoca_definition": "y_CMD_INOCA"}


def relabel_study(study_dir: str | Path, cfg: StudyConfig, be: Backend | None = None, audit=None,
                  allow_without_audit: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild y_PPCM and y_CMD_INOCA in an existing study under the configured definitions,
    without rebuilding the cohort. Every other label column, the splits and the cohort stay as
    they are. The adjudicated labels are re-applied from `audit` (a signed-off LabelAudit), so a
    cardiologist's answer still wins over the new rule. The previous labels are kept as
    labels_before_relabel.pkl (written once, never overwritten).
    -> (new labels, before/after positives per split, suppressed: report 04c)."""
    d = Path(study_dir)
    if audit is None and not allow_without_audit:
        raise ValueError("pass the signed-off LabelAudit as audit= so adjudicated labels are re-applied "
                         "(or allow_without_audit=True if no condition was adjudicated)")
    cohort = pd.read_pickle(d / "cohort.pkl")
    ev = pd.read_pickle(d / "code_events.pkl")
    old = pd.read_pickle(d / "labels.pkl")
    procs = None
    if needs_procedures(cfg):
        pp = d / "procedures.pkl"
        if pp.exists():
            procs = pd.read_pickle(pp)
        else:
            if be is None:
                raise ValueError("cmd_inoca_definition: strict needs be= once, to query the procedures")
            from .queries import register_cohort
            register_cohort(be, cohort)
            procs = cohort_procedures(be, cfg)
            procs.to_pickle(pp)
    fresh = condition_labels(apply_label_definitions(ev, cfg, procs), cohort, cfg)
    new = old.copy()
    cols = [AFFECTED[k] for k in AFFECTED if k in (cfg.label_definitions or {})]
    idx = new.person_id
    for c in cols:
        new[c] = fresh[c].reindex(idx).fillna(0).astype(np.float32).values
    if audit is not None:
        from annotate.audit import apply_to_labels
        new, _ = apply_to_labels(audit, new)
    backup = d / "labels_before_relabel.pkl"
    if not backup.exists():
        old.to_pickle(backup)
    new.to_pickle(d / "labels.pkl")

    split = cohort.set_index("person_id").split.reindex(idx).values
    rows = []
    for c in cols:
        for name, lab in (("before", old), ("after", new)):
            y = lab[c].values > 0.5
            rows.append({"label": c, "labels": name,
                         **{k: int(y[split == k].sum()) for k in ("train", "val", "test")}, "total": int(y.sum())})
    rep = suppress(pd.DataFrame(rows), ["train", "val", "test", "total"], cfg.min_cell_size)
    hidden = rep[["train", "val", "test"]].apply(lambda r: r.astype(str).str.startswith("<").any(), axis=1)
    rep.loc[hidden, "total"] = "suppressed"
    return new, rep


def new_positive_sample(before: pd.DataFrame, after: pd.DataFrame, condition: str = "PPCM", n: int = 22,
                        seed: int = 0) -> pd.DataFrame:
    """Spot-check S1: n women positive for `condition` after the relabel but not before, in the
    format of annotate.phenotype.sample_for_review, ready for the usual review steps."""
    c = f"y_{condition}"
    b, a = before.set_index("person_id")[c], after.set_index("person_id")[c]
    new = a[(a > 0.5) & (b.reindex(a.index).fillna(0) < 0.5)].index.to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.choice(new, min(n, len(new)), replace=False) if len(new) else []
    return pd.DataFrame({"person_id": [int(p) for p in pick], "condition": condition, "algo_label": 1,
                         "stratum": "positive (new under approved definition)"})
