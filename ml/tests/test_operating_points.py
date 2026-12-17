"""Operating points, the EHR window and spot-check sizing (PR: thresholds + EHR window)."""
import numpy as np
import pandas as pd
import pytest

from annotate.phenotype import spot_checks_needed, wilson
from hcman.ehr_model import featurize

torch = pytest.importorskip("torch")
from hcman.evaluate import evaluate, operating_threshold, youden_threshold  # noqa: E402
from mcp_adapter.concepts import CONDITION_ORDER  # noqa: E402


def _rare(n=4000, prev=0.004, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(float)
    p = np.clip(0.002 + 0.25 * y * rng.random(n) + 0.05 * rng.random(n), 0, 1)   # all scores far below 0.5
    return y, p


def test_rare_outcome_gets_a_usable_cut_off():
    y, p = _rare()
    assert ((p >= 0.5) & (y == 1)).sum() == 0                 # the old fixed 0.5 flags no one
    thr = operating_threshold(y, p, "auroc", None)
    assert thr == youden_threshold(y, p) and thr < 0.5
    assert ((p >= thr) & (y == 1)).sum() / (y == 1).sum() > 0.5


def test_sensitivity_margin_and_accuracy_rule():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.1).astype(float)
    p = np.clip(0.3 * y + 0.7 * rng.random(3000), 0, 1)
    plain = operating_threshold(y, p, "sensitivity", 0.92, 0.0)
    safer = operating_threshold(y, p, "sensitivity", 0.92, 0.02)
    sens = lambda t: ((p >= t) & (y == 1)).sum() / (y == 1).sum()
    assert safer <= plain and sens(safer) >= 0.94 - 1e-9 and sens(plain) >= 0.92 - 1e-9
    assert operating_threshold(y, p, "sensitivity", 0.99, 0.05) == operating_threshold(y, p, "sensitivity", 0.99, 0.0)
    assert operating_threshold(y, p, "accuracy", 0.85) == youden_threshold(y, p)


def test_ehr_window_leaves_out_the_index_day_by_default():
    tok = pd.DataFrame({"person_id": [1, 1, 1, 1], "ttype": ["DX", "DX", "RX", "DX"],
                        "code": ["I21.4", "I10", "C07AB02", "E78.5"], "rel_day": [0, -3, 0, -400]})
    assert featurize(tok, [1])[1] == {"DX:I10"}                              # day 0 and day -400 out
    assert featurize(tok, [1], include_index_day=True)[1] == {"DX:I21", "DX:I10", "RX:C07AB"}


def test_spot_checks_needed():
    assert [spot_checks_needed(t) for t in (0.95, 0.90, 0.85, 0.80)] == [73, 35, 22, 16]
    for t in (0.95, 0.85):
        n = spot_checks_needed(t)
        assert wilson(n, n)[0] >= t > wilson(n - 1, n - 1)[0]
    assert wilson(20, 20)[0] < 0.95                                           # the setup that could not pass


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"person_id": np.arange(n)})
    for c in CONDITION_ORDER:
        y = (rng.random(n) < 0.05).astype(float)
        df[f"y_{c}"], df[f"p_{c}"] = y, np.clip(0.02 + 0.3 * y * rng.random(n) + 0.05 * rng.random(n), 0, 1)
    for h in ("mace", "postpartum", "atypical", "fmd_trigger"):
        y = df["y_SCAD"].values if h == "fmd_trigger" else (rng.random(n) < 0.1).astype(float)
        df[f"y_{h}"], df[f"p_{h}"], df[f"m_{h}"] = y, np.clip(0.4 * y + 0.5 * rng.random(n), 0, 1), 1.0
    df["p_tier"] = list(np.full((n, 4), 0.25)); df["y_tier"] = rng.integers(0, 4, n); df["m_tier"] = 1.0
    df["fair_group"] = 0; df["site_id"] = 0
    return df


def test_evaluate_reports_operating_point_and_alias():
    out = evaluate(_frame(3000, 0), _frame(3000, 1), n_boot=20)
    r = out.set_index("task")
    assert r.loc["fmd_trigger", "alias_of"] == "SCAD" and pd.isna(r.loc["SCAD", "alias_of"])
    assert r.loc["mace", "operating_point"] == "Youden" and r.loc["SCAD", "operating_point"].startswith("sensitivity")
    assert r.loc["postpartum", "operating_point"] == "Youden (balanced accuracy)"
    for c in ("CMD_INOCA", "FMD", "TAKOTSUBO"):
        if c in r.index:
            assert float(r.loc[c, "sensitivity"]) > 0                         # rare outcomes now flag someone


def test_rare_outcome_with_accuracy_target_is_not_met_by_flagging_no_one():
    """Postpartum CVD, 17 Dec run: accuracy 0.97 at 0.5 with sensitivity 0.0 read as 'met'."""
    from hcman.evaluate import binary_metrics, target_value
    y, p = _rare(prev=0.03)
    flat = binary_metrics(y, p, 0.5)
    assert flat["sensitivity"] == 0 and flat["accuracy"] > 0.95 and flat["balanced_accuracy"] == 0.5
    assert target_value(flat, "accuracy") < 0.85                    # no longer counts as met
    thr = operating_threshold(y, p, "accuracy", 0.85)
    r = binary_metrics(y, p, thr)
    assert r["sensitivity"] > 0.5 and target_value(r, "accuracy") == r["balanced_accuracy"]
