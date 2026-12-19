"""Why is MACE discrimination lower for Black women? Compare the groups' data, not the model.

Reads the saved study tables (cohort, labels, measurements, ehr_tokens, ecg_records, code_events) and
returns one table: a row per measure, a column per group (Black, non-Black, race unknown). Whole cohort,
all splits, since this describes the data rather than scoring the model. Counts under the small-cell
limit are suppressed; percentages of a suppressed count are blanked.

    from hcman.fairness_diagnostics import group_profile
    print(group_profile(f"{WB}/hcman_study", cfg).to_string())
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mcp_adapter import concepts as C

GROUPS = {1: "Black", 0: "non-Black", -1: "race unknown"}
INPATIENT = set(C.INPATIENT_VISIT_IDS) | set(C.ED_VISIT_IDS)


def _group(cohort: pd.DataFrame) -> pd.Series:
    r = cohort.race_concept_id.fillna(0)
    return pd.Series(np.where(r == C.BLACK_RACE_CONCEPT_ID, 1, np.where(r == 0, -1, 0)), index=cohort.person_id)


def group_profile(study_dir: str | Path, cfg) -> pd.DataFrame:
    d = Path(study_dir)
    co = pd.read_pickle(d / "cohort.pkl")
    lab = pd.read_pickle(d / "labels.pkl")
    if "person_id" in lab.columns:
        lab = lab.set_index("person_id")
    g = _group(co)
    k = cfg.min_cell_size
    rows: list[tuple[str, dict]] = []

    def count_pct(name, mask_by_person: pd.Series, denom: pd.Series | None = None):
        """mask_by_person: bool per person_id; denom: bool per person_id (default: everyone)."""
        out_n, out_p = {}, {}
        for gid, gname in GROUPS.items():
            base = g[g == gid].index
            if denom is not None:
                base = base[denom.reindex(base).fillna(False).astype(bool).values]
            n = int(mask_by_person.reindex(base).fillna(False).astype(bool).sum())
            out_n[gname] = n
            out_p[gname] = 100 * n / len(base) if len(base) else np.nan
        rows.append((f"{name}: n", out_n))
        rows.append((f"{name}: %", out_p))

    rows.append(("women", {n: int((g == i).sum()) for i, n in GROUPS.items()}))
    rows.append(("age, median", {n: float(co[g.values == i].age.median()) for i, n in GROUPS.items()}))

    # data coverage: what the model has to work with
    ecg = pd.read_pickle(d / "ecg_records.pkl")
    count_pct("has an ECG", pd.Series(True, index=pd.Index(ecg.person_id.unique())))
    meas = pd.read_pickle(d / "measurements.pkl")
    for item in ["troponin_i", "troponin_t", "bnp", "nt_probnp", "creatinine", "hemoglobin", "sbp"]:
        who = meas[meas["item"] == item].person_id.unique()
        if len(who):
            count_pct(f"has {item}", pd.Series(True, index=pd.Index(who)))
    nlab = meas.groupby("person_id")["item"].nunique()
    rows.append(("distinct labs/vitals, median", {n: float(nlab.reindex(g[g == i].index).fillna(0).median())
                                                  for i, n in GROUPS.items()}))
    tok = pd.read_pickle(d / "ehr_tokens.pkl")
    ntok = tok.groupby("person_id").size()
    rows.append(("EHR codes in lookback, median", {n: float(ntok.reindex(g[g == i].index).fillna(0).median())
                                                   for i, n in GROUPS.items()}))
    count_pct("outcome observable (follow-up)", co.set_index("person_id").outcome_observable.astype(bool))

    # MACE: how often, and what kind
    elig = lab.m_mace > 0
    count_pct("MACE event (eligible women)", lab.y_mace > 0, denom=elig)
    ev = pd.read_pickle(d / "code_events.pkl")
    ev = ev.assign(rel=(pd.to_datetime(ev.event_date) - pd.to_datetime(ev.index_date)).dt.days)
    fut = ev[ev.rel.between(1, cfg.outcome_window_days)]
    cases = lab.y_mace > 0
    comp = {
        "MI": fut[fut.grp == "out_mi"],
        "stroke": fut[fut.grp == "out_stroke"],
        "heart failure (inpatient/ED)": fut[(fut.grp == "out_heart_failure") & fut.visit_concept_id.isin(INPATIENT)],
    }
    for name, e in comp.items():
        count_pct(f"MACE cases with {name}", pd.Series(True, index=pd.Index(e.person_id.unique())), denom=cases)
    died = co.set_index("person_id").death_date.notna()
    count_pct("MACE cases with a death recorded", died, denom=cases)

    # where they come from
    for s in sorted(co.stratum.dropna().unique()):
        count_pct(f"stratum {s}", co.set_index("person_id").stratum.eq(s))
    for s in sorted(co.site.dropna().astype(str).unique()):
        count_pct(f"site {s}", co.set_index("person_id").site.astype(str).eq(s))

    out = pd.DataFrame({name: vals for name, vals in rows}).T[list(GROUPS.values())].astype(object)
    # suppress small counts and their percentages
    for i, name in enumerate(out.index):
        if name.endswith(": n"):
            pct = name[:-3] + ": %"
            for c in out.columns:
                v = out.at[name, c]
                if 0 < v < k:
                    out.at[name, c] = f"<{k}"
                    out.at[pct, c] = "suppressed"
        elif name == "women":
            for c in out.columns:
                if 0 < out.at[name, c] < k:
                    out.at[name, c] = f"<{k}"
    for name in out.index:
        if name.endswith(": %") or "median" in name:
            out.loc[name] = [round(v, 1) if isinstance(v, float) and v == v else v for v in out.loc[name]]
    return out
