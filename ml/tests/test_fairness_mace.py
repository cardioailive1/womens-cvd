"""MACE fairness: Black women's MACE loss can be up-weighted; report 11 gives CIs and the gap."""
import numpy as np
import pandas as pd
import torch

from hcman.evaluate import fairness_table
from hcman.losses import LossWeights, hcman_loss
from mcp_adapter.concepts import CONDITION_ORDER


def _batch(n=8):
    g = torch.tensor([1, 1, 0, 0, 0, 0, -1, 0])[:n]
    b = {"y_condition": torch.zeros(n, len(CONDITION_ORDER)), "fair_group": g,
         "site_id": torch.zeros(n, dtype=torch.long), "y_risk_tier": torch.zeros(n), "m_risk_tier": torch.ones(n)}
    for k in ("mace", "postpartum_cvd", "atypical", "fmd_trigger"):
        b[f"y_{k}"] = torch.zeros(n); b[f"m_{k}"] = torch.ones(n)
    b["y_mace"][:2] = 1.0                       # only the two Black women have MACE: their loss is large
    out = {"condition": torch.zeros(n, len(CONDITION_ORDER)), "risk_tier": torch.zeros(n, 4),
           "site_logits": torch.zeros(n, 2), "fair_logits": torch.zeros(n, 2)}
    for h in ("mace", "postpartum", "atypical", "fmd_trigger"):
        out[h] = torch.full((n,), -2.0)
    return out, b


def test_fair_mace_weight_raises_black_womens_share_of_mace_loss():
    out, b = _batch()
    _, p1 = hcman_loss(out, b, LossWeights(fair=0.0, site_adv=0.0))
    _, p3 = hcman_loss(out, b, LossWeights(fair=0.0, site_adv=0.0, fair_mace=3.0))
    assert p3["mace"] > p1["mace"]                       # weighted toward the (mis-predicted) Black cases
    assert p3["postpartum"] == p1["postpartum"]          # other heads untouched


def test_fairness_table_has_ci_and_gap_row():
    rng = np.random.default_rng(0)
    rows = []
    for g, n, sep in ((1, 400, 1.0), (0, 3000, 2.0), (-1, 200, 1.5)):
        y = rng.random(n) < 0.15
        p = 1 / (1 + np.exp(-(rng.normal(size=n) + sep * y - 2)))
        rows.append(pd.DataFrame({"fair_group": g, "y_mace": y.astype(float), "p_mace": p, "m_mace": 1.0,
                                  "y_PPCM": 0.0, "p_PPCM": 0.1}))
    t = pd.concat(rows, ignore_index=True)
    f = fairness_table(t, t, n_boot=200).set_index("group")
    gap = f.loc["gap (non-Black minus Black)"]
    assert gap.mace_auroc > 0 and gap.mace_auroc_lo <= gap.mace_auroc <= gap.mace_auroc_hi
    b = f.loc["Black"]
    assert b.mace_auroc_lo <= b.mace_auroc <= b.mace_auroc_hi
    assert b.ppcm_fnr == "suppressed"                     # no PPCM cases: suppressed as before
