"""Cohort construction: strata, index date, eligibility.

Design: retrospective cohort of women undergoing cardiac evaluation. Each woman gets ONE index
date — a cardiac evaluation event (ECG, echo, troponin or BNP) that falls inside one of the six
strata from the Model Details Form. Inputs come from before/at index, labels from after it.

Strata (priority order when a woman qualifies for several — rarest first):
  C_scad_fmd               first SCAD code; index = earliest cardiac eval in [-30, 0] days of it
  D_postmeno_takotsubo_cmd first Takotsubo / CMD code in a postmenopausal woman; same anchoring
  B_postpartum             cardiac eval within 182 days after a delivery
  A_pregnant_high_risk     cardiac eval during a high-risk pregnancy (O09) or pregnancy at age >= 35
  F_prior_preeclampsia     cardiac eval >= 42 days after a preeclampsia code, not currently pregnant
  E_pcos_endo_autoimmune   cardiac eval on/after a PCOS, endometriosis, SLE or RA code
  G_acute_comparator       acute presentation (ACS code, or chest-pain code with a troponin) and no
                           SCAD / Takotsubo / CMD / FMD code ever; same anchoring as C and D; only
                           women in no other stratum; frequency-matched to the C and D cases
                           (sampling.comparator in study.yaml)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StudyConfig

from . import concepts as C

STRATA = ["C_scad_fmd", "D_postmeno_takotsubo_cmd", "B_postpartum",
          "A_pregnant_high_risk", "F_prior_preeclampsia", "E_pcos_endo_autoimmune",
          "G_acute_comparator"]
DISEASE_ANCHORED = {"C_scad_fmd", "D_postmeno_takotsubo_cmd"}
COMPARATOR = "G_acute_comparator"
MATCHED_TO = ("C_scad_fmd", "D_postmeno_takotsubo_cmd")


def _first(ev: pd.DataFrame, groups: list[str]) -> pd.Series:
    sub = ev[ev.grp.isin(groups)]
    return sub.groupby("person_id").event_date.min()


def _earliest_eval_in(evals: pd.DataFrame, anchor: pd.Series, lo: int, hi: int,
                      fallback_to_anchor: bool) -> pd.Series:
    """Earliest cardiac evaluation within [anchor+lo, anchor+hi] per person."""
    a = anchor.rename("anchor").reset_index()
    m = evals.merge(a, on="person_id")
    d = (m.event_date - m.anchor).dt.days
    m = m[(d >= lo) & (d <= hi)]
    out = m.groupby("person_id").event_date.min()
    if fallback_to_anchor:
        out = out.reindex(anchor.index).fillna(anchor)
    return out


def acute_presentations(ev: pd.DataFrame, evals: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """First acute cardiac presentation per woman, for stratum G: columns anchor, route.
    Routes: 'acs' (an ACS code) and 'chest_pain_troponin' (a chest-pain code with a troponin result
    within troponin_window_days). Women with a SCAD, Takotsubo, CMD/INOCA or FMD code at any time are
    dropped. On the same day an ACS code wins over chest pain."""
    c = cfg.comparator or {}
    routes = list(c.get("routes", ["acs", "chest_pain_troponin"]))
    unknown = set(routes) - {"acs", "chest_pain_troponin"}
    if unknown:
        raise ValueError(f"sampling.comparator.routes: unknown {sorted(unknown)}")
    parts = []
    if "acs" in routes:
        a = ev.loc[ev.grp == C.COMPARATOR_ACS_GROUP, ["person_id", "event_date"]].drop_duplicates()
        parts.append(a.assign(route="acs"))
    if "chest_pain_troponin" in routes:
        win = pd.Timedelta(days=int(c.get("troponin_window_days", 1)))
        cp = (ev.loc[ev.grp == C.COMPARATOR_CHEST_PAIN_GROUP, ["person_id", "event_date"]]
              .drop_duplicates().sort_values("event_date"))
        kind = evals.kind if "kind" in evals else pd.Series("", index=evals.index)
        tro = (evals.loc[kind == "troponin", ["person_id", "event_date"]].drop_duplicates()
               .rename(columns={"event_date": "trop_date"}).sort_values("trop_date"))
        if len(cp) and len(tro):
            m = pd.merge_asof(cp, tro, left_on="event_date", right_on="trop_date", by="person_id",
                              direction="nearest", tolerance=win)
            parts.append(m.loc[m.trop_date.notna(), ["person_id", "event_date"]].assign(route="chest_pain_troponin"))
    if not parts:
        return pd.DataFrame(columns=["anchor", "route"])
    p = pd.concat(parts, ignore_index=True)
    p["event_date"] = pd.to_datetime(p.event_date)
    p = p.sort_values(["person_id", "event_date", "route"]).drop_duplicates("person_id")
    excluded = set(ev.loc[ev.grp.isin(C.COMPARATOR_EXCLUDE_GROUPS), "person_id"])
    p = p[~p.person_id.isin(excluded)]
    return p.rename(columns={"event_date": "anchor"}).set_index("person_id")[["anchor", "route"]]


def match_comparators(cases: pd.DataFrame, pool: pd.DataFrame, cfg: StudyConfig) -> tuple[pd.DataFrame, dict]:
    """Frequency-match the comparator pool to the cases of strata C and D: per_case comparators per
    case in each matching cell (age band, index year, site), drawn at random with the study seed and
    never reused. A cell with too few comparators gives all it has; the shortfall is counted."""
    c = cfg.comparator or {}
    k, band = int(c.get("per_case", 3)), int(c.get("age_band_years", 5))
    keys = list(c.get("match_on", ["age_band", "index_year", "site"]))
    unknown = set(keys) - {"age_band", "index_year", "site"}
    if unknown:
        raise ValueError(f"sampling.comparator.match_on: unknown {sorted(unknown)}")

    def cell(d: pd.DataFrame) -> pd.Series:
        cols = {"age_band": lambda: (d.age // band * band).astype(int).astype(str),
                "index_year": lambda: pd.to_datetime(d.index_date).dt.year.astype(str),
                "site": lambda: d.site.astype(str)}
        if not keys:
            return pd.Series("all", index=d.index)
        return pd.concat([cols[x]().rename(x) for x in keys], axis=1).agg("|".join, axis=1)

    pool = pool.sample(frac=1.0, random_state=cfg.seed)
    groups = {g: df for g, df in pool.assign(_cell=cell(pool)).groupby("_cell", sort=False)}
    used = {g: 0 for g in groups}
    taken, wanted, short = [], 0, 0
    for stratum in MATCHED_TO:
        cs = cases[cases.stratum == stratum]
        for g, n in cell(cs).value_counts().items():
            need = int(n) * k
            wanted += need
            avail = groups.get(g)
            got = 0 if avail is None else min(need, len(avail) - used[g])
            if got:
                taken.append(avail.iloc[used[g]:used[g] + got]); used[g] += got
            short += need - got
    out = (pd.concat(taken) if taken else pool.iloc[:0]).drop(columns="_cell", errors="ignore")
    return out, {"wanted": wanted, "matched": len(out), "short": short}


def known_birth_year(yob: pd.Series, cfg: StudyConfig) -> pd.Series:
    """False where the birth year is missing or the platform's unknown marker (MCP OMOP stores
    redacted birth years as 1800, month and day NULL). Such women cannot be shown to be adults."""
    ok = yob.notna()
    if cfg.unknown_birth_year is not None:
        ok &= yob != cfg.unknown_birth_year
    return ok


def build_candidates(ev: pd.DataFrame, evals: pd.DataFrame, people: pd.DataFrame,
                     cfg: StudyConfig) -> pd.DataFrame:
    """One row per (person, stratum) with that stratum's index date."""
    ev = ev.copy(); evals = evals.copy()
    ev["event_date"] = pd.to_datetime(ev.event_date)
    evals["event_date"] = pd.to_datetime(evals.event_date)
    yob = people.drop_duplicates("person_id").set_index("person_id").year_of_birth
    cands: list[pd.DataFrame] = []

    def add(stratum: str, idx: pd.Series, route: pd.Series | None = None) -> None:
        idx = idx.dropna()
        if len(idx):
            df = pd.DataFrame({"person_id": idx.index, "stratum": stratum, "index_date": idx.values})
            if route is not None:
                df["comparator_route"] = route.reindex(idx.index).values
            cands.append(df)

    # C — SCAD
    scad = _first(ev, ["cond_SCAD"])
    add("C_scad_fmd", _earliest_eval_in(evals, scad, -30, 0, fallback_to_anchor=True))

    # D — postmenopausal Takotsubo / CMD (menopause code before, or age >= 52 as proxy)
    tc = _first(ev, ["cond_TAKOTSUBO", "cond_CMD_INOCA"])
    meno = _first(ev, ["repro_menopause_natural", "repro_menopause_premature",
                       "repro_menopause_surgical"])
    age_at = tc.dt.year - yob.reindex(tc.index)
    post = (meno.reindex(tc.index) <= tc) | (age_at >= 52)
    add("D_postmeno_takotsubo_cmd",
        _earliest_eval_in(evals, tc[post.fillna(False)], -30, 0, fallback_to_anchor=True))

    # B — postpartum: each delivery opens a 182-day window; take the first eval in any window
    deliv = ev[ev.grp == "repro_delivery"][["person_id", "event_date"]].drop_duplicates()
    m = evals.merge(deliv.rename(columns={"event_date": "deliv"}), on="person_id")
    d = (m.event_date - m.deliv).dt.days
    add("B_postpartum", m[(d >= 0) & (d <= cfg.postpartum_max_days)]
        .groupby("person_id").event_date.min())

    # A — high-risk pregnancy: O09 window, or pregnancy at >= 35; eval within 280 days after
    hr = _first(ev, ["repro_high_risk_pregnancy"])
    preg = _first(ev, ["repro_pregnant_state"])
    amg = preg[(preg.dt.year - yob.reindex(preg.index)) >= 35]
    a_anchor = pd.concat([hr, amg]).groupby(level=0).min()
    add("A_pregnant_high_risk", _earliest_eval_in(evals, a_anchor, 0, 280, False))

    # F — prior preeclampsia, >= 42 days later, not pregnant at index
    pe = _first(ev, ["repro_preeclampsia", "repro_hellp"])
    f_idx = _earliest_eval_in(evals, pe, 42, 10 * 365, False)
    preg_dates = ev[ev.grp == "repro_pregnant_state"][["person_id", "event_date"]]
    chk = preg_dates.merge(f_idx.rename("idx").reset_index(), on="person_id")
    pregnant_now = chk[((chk.event_date - chk.idx).dt.days.abs() <= 90)].person_id.unique()
    add("F_prior_preeclampsia", f_idx.drop(index=pregnant_now, errors="ignore"))

    # E — PCOS / endometriosis / autoimmune
    e_anchor = _first(ev, ["repro_pcos", "repro_endometriosis", "repro_sle", "repro_ra"])
    add("E_pcos_endo_autoimmune", _earliest_eval_in(evals, e_anchor, 0, 50 * 365, False))

    # G — acute comparators (ranked last in STRATA: women in another stratum stay there)
    if (cfg.comparator or {}).get("enabled", False):
        acute = acute_presentations(ev, evals, cfg)
        add(COMPARATOR, _earliest_eval_in(evals, acute.anchor, -30, 0, fallback_to_anchor=True),
            route=acute.route)

    if not cands:
        return pd.DataFrame(columns=["person_id", "stratum", "index_date"])
    return pd.concat(cands, ignore_index=True)


def apply_eligibility(cands: pd.DataFrame, ev: pd.DataFrame, people: pd.DataFrame,
                      cfg: StudyConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cohort, attrition table). Cohort has one row per woman."""
    attr = []
    def log(step: str, df: pd.DataFrame) -> None:
        attr.append({"step": step, "n_women": int(df.person_id.nunique())})

    log("candidates in any stratum", cands)
    p = people.copy()
    for c in ("obs_start", "obs_end", "death_date"):
        p[c] = pd.to_datetime(p[c])
    # people can have several observation periods: keep the one containing the index
    df = cands.merge(p, on="person_id", how="left")
    df["index_date"] = pd.to_datetime(df.index_date)
    in_period = (df.obs_start <= df.index_date) & (df.obs_end >= df.index_date)
    df = df[in_period | df.obs_start.isna()]

    excl = set(ev.loc[ev.grp == "excl", "person_id"])
    df = df[~df.person_id.isin(excl)]; log("after congenital HD / transplant exclusion", df)

    df = df[known_birth_year(df.year_of_birth, cfg)]
    log("birth year known (adults only: age must be verifiable)", df)
    df["age"] = df.index_date.dt.year - df.year_of_birth
    ok_age = df.age >= cfg.min_age
    preg_strata = df.stratum.isin(["A_pregnant_high_risk", "B_postpartum"])
    ok_age &= ~preg_strata | (df.age <= cfg.max_age_pregnancy_strata)
    df = df[ok_age]; log(f"age >= {cfg.min_age} (<= {cfg.max_age_pregnancy_strata} in A/B)", df)

    prior = (df.index_date - df.obs_start).dt.days
    df = df[prior >= cfg.min_prior_observation_days]
    log(f">= {cfg.min_prior_observation_days} days observation before index", df)

    start, end = pd.Timestamp(cfg.study_start), pd.Timestamp(cfg.study_end)
    df = df[(df.index_date >= start + pd.Timedelta(days=cfg.lookback_days)) & (df.index_date <= end)]
    log("index inside study window", df)

    # one index per woman: highest-priority stratum, then earliest date
    df["prio"] = df.stratum.map({s: i for i, s in enumerate(STRATA)})
    memberships = df.groupby("person_id").stratum.apply(lambda s: sorted(set(s)))
    df = df.sort_values(["person_id", "prio", "index_date"]).drop_duplicates("person_id")
    df["all_strata"] = df.person_id.map(memberships)

    follow = (df.obs_end - df.index_date).dt.days
    died = df.death_date.notna() & ((df.death_date - df.index_date).dt.days <= cfg.outcome_window_days)
    df["outcome_observable"] = (follow >= cfg.outcome_window_days) | died
    log("one index per woman (final cohort)", df)
    log("  of which with full 12-month follow-up", df[df.outcome_observable])

    df["site"] = df.care_site_name.fillna(df.care_site_id.astype("string")).fillna("unknown")
    pool = df[df.stratum == COMPARATOR]
    df = df[df.stratum != COMPARATOR]
    if cfg.max_per_stratum:
        df = (df.groupby("stratum", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), cfg.max_per_stratum), random_state=cfg.seed)))
        log(f"capped at {cfg.max_per_stratum} per stratum", df)
    if len(pool):
        log("acute comparator pool (G, before matching)", pool)
        g, m = match_comparators(df, pool, cfg)
        attr.append({"step": f"acute comparators wanted ({(cfg.comparator or {}).get('per_case', 3)} per C/D case)",
                     "n_women": m["wanted"]})
        attr.append({"step": "acute comparators short of that (matching cells too small)", "n_women": m["short"]})
        df = pd.concat([df, g], ignore_index=True)
        log("final cohort with matched acute comparators", df)

    if "comparator_route" not in df:
        df["comparator_route"] = None
    cols = ["person_id", "stratum", "all_strata", "index_date", "age", "year_of_birth",
            "race_concept_id", "ethnicity_concept_id", "site", "obs_start", "obs_end",
            "death_date", "cause_concept_id", "outcome_observable", "comparator_route"]
    return df[cols].reset_index(drop=True), pd.DataFrame(attr)


def stratum_shortfall(cohort: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    got = cohort.stratum.value_counts()
    rows = [{"stratum": s, "target": t, "available": int(got.get(s, 0)),
             "meets_target": bool(got.get(s, 0) >= t)} for s, t in cfg.stratum_targets.items()]
    return pd.DataFrame(rows)
