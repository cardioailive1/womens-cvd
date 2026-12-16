"""Comparator stratum G, CMD/INOCA held back, leakage baselines (comparator group proposal,
approved 16 Dec 2026: D1-D5)."""
import copy
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from mcp_adapter import concepts as C
from mcp_adapter import queries as Q
from mcp_adapter.backend import DuckDBBackend
from mcp_adapter.cohort import (COMPARATOR, acute_presentations, apply_eligibility, build_candidates,
                                match_comparators)
from mcp_adapter.config import StudyConfig
from tests.synthetic_omop import load_into_duckdb

ROOT = Path(__file__).resolve().parents[1]
D = pd.Timestamp


def _cfg(tmp_path):
    return StudyConfig.load(ROOT / "config/study.yaml", dialect="duckdb", cdm_schema="omop_cdm",
                            vocab_schema="omop_cdm", report_dir=str(tmp_path / "rep"))


# ------------------------------------------------------------------ D1: who is an acute comparator
def test_acute_presentation_routes_and_exclusions(tmp_path):
    cfg = _cfg(tmp_path)
    ev = pd.DataFrame([
        (1, "out_acs", D("2020-03-01")),                          # ACS code
        (2, "sym_chest_pain", D("2020-03-01")),                   # chest pain, troponin next day
        (3, "sym_chest_pain", D("2020-03-01")),                   # chest pain, troponin 3 days later: no
        (4, "out_acs", D("2020-03-01")), (4, "cond_FMD", D("2015-01-01")),   # FMD ever: excluded
        (5, "sym_chest_pain", D("2020-02-01")), (5, "out_acs", D("2020-02-01")),  # same day: ACS wins
        (6, "sym_chest_pain", D("2019-01-01")), (6, "out_acs", D("2021-01-01")),  # earliest presentation
        (7, "out_acs", D("2020-03-01")), (7, "cond_SCAD", D("2023-01-01")),  # SCAD later: excluded
    ], columns=["person_id", "grp", "event_date"])
    evals = pd.DataFrame([(2, D("2020-03-02"), "troponin"), (3, D("2020-03-04"), "troponin"),
                          (5, D("2020-02-01"), "troponin"), (6, D("2019-01-01"), "troponin"),
                          (2, D("2020-03-01"), "lab")], columns=["person_id", "event_date", "kind"])
    got = acute_presentations(ev, evals, cfg)
    assert set(got.index) == {1, 2, 5, 6}
    assert got.loc[1, "route"] == "acs" and got.loc[2, "route"] == "chest_pain_troponin"
    assert got.loc[5, "route"] == "acs"
    assert got.loc[6, "anchor"] == D("2019-01-01") and got.loc[6, "route"] == "chest_pain_troponin"
    only_acs = copy.deepcopy(cfg); only_acs.comparator["routes"] = ["acs"]
    assert set(acute_presentations(ev, evals, only_acs).index) == {1, 5, 6}


# ------------------------------------------------------------------ D2-D3: matching
def test_matching_three_per_case_per_cell_without_reuse(tmp_path):
    cfg = _cfg(tmp_path)
    cases = pd.DataFrame({"person_id": [1, 2, 3], "stratum": ["C_scad_fmd", "C_scad_fmd", "D_postmeno_takotsubo_cmd"],
                          "age": [41, 43, 66], "index_date": pd.to_datetime(["2019-05-01"] * 3),
                          "site": ["Rochester", "Rochester", "Arizona"]})
    pool = pd.DataFrame({"person_id": range(100, 120), "stratum": COMPARATOR,
                         "age": [42] * 8 + [65] * 2 + [30] * 10,
                         "index_date": pd.to_datetime(["2019-02-01"] * 20),
                         "site": ["Rochester"] * 8 + ["Arizona"] * 2 + ["Rochester"] * 10})
    g, m = match_comparators(cases, pool, cfg)
    assert m == {"wanted": 9, "matched": 8, "short": 1}       # 6 SCAD-cell + 2 of 3 Takotsubo-cell
    assert g.person_id.is_unique and set(g.age) == {42, 65}   # the 30-year-olds match no case
    g2, _ = match_comparators(cases, pool, cfg)
    assert list(g.person_id) == list(g2.person_id)            # same seed, same draw


# ------------------------------------------------------------------ whole cohort on synthetic data
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cmp")
    con = duckdb.connect(); load_into_duckdb(con); be = DuckDBBackend(con)
    cfg = _cfg(tmp)
    Q.resolve_icd_groups(be, cfg, C.all_icd_groups()); Q.resolve_loinc(be, cfg)
    ev, evals, people = Q.stratum_events(be, cfg), Q.cardiac_eval_events(be, cfg), Q.persons(be, cfg)
    off = copy.deepcopy(cfg); off.comparator["enabled"] = False
    on_co, att = apply_eligibility(build_candidates(ev, evals, people, cfg), ev, people, cfg)
    off_co, _ = apply_eligibility(build_candidates(ev, evals, people, off), ev, people, off)
    return {"on": on_co, "off": off_co, "att": att, "ev": ev}


def test_existing_strata_unchanged_by_the_comparator(built):
    on, off = built["on"], built["off"]
    keep = on[on.stratum != COMPARATOR].sort_values("person_id").reset_index(drop=True)
    cols = ["person_id", "stratum", "index_date"]
    assert keep[cols].equals(off.sort_values("person_id").reset_index(drop=True)[cols])
    g = on[on.stratum == COMPARATOR]
    assert len(g) > 100 and set(g.comparator_route) == {"acs", "chest_pain_troponin"}
    assert not g.person_id.isin(off.person_id).any()


def test_comparators_have_none_of_the_excluded_codes_and_are_reported(built):
    g = built["on"][built["on"].stratum == COMPARATOR]
    ev = built["ev"]
    bad = ev[ev.grp.isin(C.COMPARATOR_EXCLUDE_GROUPS) & ev.person_id.isin(g.person_id)]
    assert bad.empty
    steps = " ".join(built["att"].step)
    assert "acute comparators wanted (3 per C/D case)" in steps and "short of that" in steps


# ------------------------------------------------------------------ D4: CMD/INOCA held back
def test_held_back_condition_gets_no_gradient():
    torch = pytest.importorskip("torch")
    from hcman.losses import LossWeights, hcman_loss
    from mcp_adapter.concepts import CONDITION_ORDER
    B, K = 6, len(CONDITION_ORDER)
    j = CONDITION_ORDER.index("CMD_INOCA")
    out = {"condition": torch.randn(B, K, requires_grad=True), "mace": torch.zeros(B), "postpartum": torch.zeros(B),
           "atypical": torch.zeros(B), "fmd_trigger": torch.zeros(B), "risk_tier": torch.zeros(B, 4),
           "site_logits": torch.zeros(B, 3), "fair_logits": torch.zeros(B, 2)}
    yc = torch.zeros(B, K); yc[0, j] = 1; yc[1, 0] = 1
    b = {"y_condition": yc, "site_id": torch.zeros(B, dtype=torch.long), "fair_group": torch.zeros(B, dtype=torch.long),
         **{f"{p}_{k}": torch.zeros(B) for k in ("mace", "postpartum_cvd", "atypical", "fmd_trigger", "risk_tier")
            for p in ("y", "m")}}
    total, _ = hcman_loss(out, b, LossWeights(held_back=("CMD_INOCA",), fair=0.0, site_adv=0.0))
    total.backward()
    g = out["condition"].grad
    assert torch.all(g[:, j] == 0) and g[:, 0].abs().sum() > 0
    with pytest.raises(ValueError):
        hcman_loss(out, b, LossWeights(held_back=("NOT_A_CONDITION",)))


# ------------------------------------------------------------------ D5: leakage baseline in report 10
def _frame(n, seed):
    from mcp_adapter.concepts import CONDITION_ORDER
    rng = np.random.default_rng(seed)
    strata = rng.choice(["C_scad_fmd", "G_acute_comparator", "E_pcos_endo_autoimmune"], n, p=[.1, .3, .6])
    df = pd.DataFrame({"person_id": np.arange(n), "stratum": strata})
    scad = (strata == "C_scad_fmd").astype(float)
    acute = np.isin(strata, ["C_scad_fmd", "G_acute_comparator"])
    for c in CONDITION_ORDER:
        y = scad if c == "SCAD" else (rng.random(n) < .05).astype(float)
        # the model's SCAD score only knows "acute", the leak the baseline is built to catch
        p = acute * .6 + rng.random(n) * .1 if c == "SCAD" else np.clip(.3 * y + .5 * rng.random(n), 0, 1)
        df[f"y_{c}"], df[f"p_{c}"] = y, p
    for h in ("mace", "postpartum", "atypical", "fmd_trigger"):
        y = scad if h == "fmd_trigger" else (rng.random(n) < .1).astype(float)
        df[f"y_{h}"], df[f"p_{h}"], df[f"m_{h}"] = y, np.clip(.4 * y + .5 * rng.random(n), 0, 1), 1.0
    df["p_tier"] = list(np.full((n, 4), .25)); df["y_tier"] = rng.integers(0, 4, n); df["m_tier"] = 1.0
    df["fair_group"] = 0; df["site_id"] = 0
    return df


def test_report_10_flags_a_score_that_only_knows_the_presentation():
    pytest.importorskip("torch")
    from hcman.evaluate import evaluate
    acute = ["C_scad_fmd", "D_postmeno_takotsubo_cmd", "G_acute_comparator"]
    out = evaluate(_frame(3000, 0), _frame(3000, 1), n_boot=10, held_back=("CMD_INOCA",), acute_strata=acute)
    r = out.set_index("task")
    assert float(r.loc["SCAD", "auroc"]) > .8                       # looks good on the whole cohort ...
    assert r.loc["SCAD", "flag_not_beating_baseline"] is True       # ... but no better than knowing "acute"
    assert float(r.loc["SCAD", "auroc_acute"]) < .65                # and near chance among acute presenters
    assert r.loc["CMD_INOCA", "held_back"] is True and pd.isna(r.loc["CMD_INOCA", "target"])
    assert "auroc_acute" not in r.columns or pd.isna(r.loc["mace", "auroc_acute"])
