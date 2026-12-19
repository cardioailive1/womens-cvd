"""Group profile for the MACE fairness gap: aggregate, suppressed, per race group."""
import numpy as np
import pandas as pd

from hcman.fairness_diagnostics import group_profile


class Cfg:
    min_cell_size = 11
    outcome_window_days = 365


def test_group_profile(tmp_path):
    n = 300
    rng = np.random.default_rng(0)
    pid = np.arange(n)
    race = np.where(pid < 60, 8516, np.where(pid < 280, 8527, 0))          # 60 Black, 220 other, 20 unknown
    idx = pd.Timestamp("2024-01-01")
    co = pd.DataFrame({"person_id": pid, "race_concept_id": race, "age": rng.integers(25, 80, n), "index_date": idx,
                       "stratum": np.where(pid % 2, "E_pcos_endo_autoimmune", "G_acute_comparator"),
                       "site": np.where(pid % 3, "Rochester", "Arizona"), "outcome_observable": True,
                       "death_date": pd.NaT})
    lab = pd.DataFrame({"y_mace": (pid % 5 == 0).astype(float), "m_mace": 1.0}, index=pd.Index(pid, name="person_id"))
    ecg = pd.DataFrame({"person_id": pid[pid >= 30], "path": "x"})                 # half of Black women lack an ECG
    meas = pd.DataFrame({"person_id": np.repeat(pid, 2), "item": ["troponin_i", "creatinine"] * n,
                         "index_date": idx, "event_date": idx, "value_as_number": 1.0, "unit": ""})
    tok = pd.DataFrame({"person_id": np.repeat(pid, 3), "ttype": "DX", "code": "I10", "rel_day": -5})
    ev = pd.DataFrame({"person_id": pid[pid % 5 == 0], "grp": "out_mi", "concept_code": "I21.4",
                       "event_date": idx + pd.Timedelta(days=30), "index_date": idx, "visit_concept_id": 9201})
    for name, df in dict(cohort=co, labels=lab, ecg_records=ecg, measurements=meas, ehr_tokens=tok,
                         code_events=ev).items():
        df.to_pickle(tmp_path / f"{name}.pkl")
    out = group_profile(tmp_path, Cfg())
    assert list(out.columns) == ["Black", "non-Black", "race unknown"]
    assert out.at["women", "Black"] == 60 and out.at["women", "race unknown"] == 20
    assert out.at["has an ECG: %", "Black"] == 50.0 and out.at["has an ECG: %", "non-Black"] == 100.0
    assert out.at["MACE cases with MI: %", "Black"] == 100.0
    # race unknown has 4 MACE cases: count suppressed, its percentage blanked
    assert out.at["MACE event (eligible women): n", "race unknown"] == "<11"
    assert out.at["MACE event (eligible women): %", "race unknown"] == "suppressed"
