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


STRATUM_FAMILY = {"A": "pregnancy-related (A, B, F)", "B": "pregnancy-related (A, B, F)",
                  "F": "pregnancy-related (A, B, F)", "C": "acute (C, D, G)", "D": "acute (C, D, G)",
                  "G": "acute (C, D, G)", "E": "other (E)"}


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def stratified_mace_fairness(pred: pd.DataFrame, cohort: pd.DataFrame, min_cell: int = 11, n_boot: int = 500,
                             seed: int = 0) -> pd.DataFrame:
    """MACE AUROC for Black vs non-Black women inside slices of age band, site and stratum family.

    If the gap shrinks inside the slices, it comes from case mix (who the Black women in the cohort
    are), not from the model treating similar women differently. pred: one row per woman with
    person_id, fair_group, y_mace, p_mace, m_mace (test predictions). A slice is reported only when
    both groups have at least min_cell MACE cases and min_cell non-cases."""
    co = cohort.set_index("person_id")
    d = pred[pred.m_mace > 0].copy()
    d["age_band"] = pd.cut(d.person_id.map(co.age), [0, 44, 64, 200], labels=["<45", "45-64", "65+"]).astype(str)
    d["site"] = d.person_id.map(co.site).astype(str)
    d["stratum_family"] = d.person_id.map(co.stratum).astype(str).str[0].map(STRATUM_FAMILY).fillna("other")
    rng = np.random.default_rng(seed)
    rows = [{"slice": "all", "value": "all", **_gap(d, min_cell, n_boot, rng)}]
    for dim in ("age_band", "site", "stratum_family"):
        for v, sub in d.groupby(dim):
            rows.append({"slice": dim, "value": v, **_gap(sub, min_cell, n_boot, rng)})
    return pd.DataFrame(rows)


def _gap(d, k, n_boot, rng):
    b, o = d[d.fair_group == 1], d[d.fair_group == 0]
    out = {"black_women": len(b), "black_mace": int(b.y_mace.sum()), "nonblack_women": len(o),
           "nonblack_mace": int(o.y_mace.sum())}
    ok = all(x >= k for x in (out["black_mace"], len(b) - out["black_mace"],
                              out["nonblack_mace"], len(o) - out["nonblack_mace"]))
    if not ok:
        for c in ("black_women", "black_mace", "nonblack_women", "nonblack_mace"):
            if 0 < out[c] < k:
                out[c] = f"<{k}"
        return out | {"auroc_black": "suppressed", "auroc_nonblack": "suppressed", "gap": "suppressed",
                      "gap_lo": "", "gap_hi": ""}
    yb, pb, yo, po = b.y_mace.values, b.p_mace.values, o.y_mace.values, o.p_mace.values
    ab, ao = _auc(yb, pb), _auc(yo, po)
    gaps = []
    for _ in range(n_boot):
        i, j = rng.integers(0, len(yb), len(yb)), rng.integers(0, len(yo), len(yo))
        gaps.append(_auc(yo[j], po[j]) - _auc(yb[i], pb[i]))
    lo, hi = np.nanpercentile(gaps, [2.5, 97.5])
    return out | {"auroc_black": round(ab, 3), "auroc_nonblack": round(ao, 3), "gap": round(ao - ab, 3),
                  "gap_lo": round(lo, 3), "gap_hi": round(hi, 3)}
