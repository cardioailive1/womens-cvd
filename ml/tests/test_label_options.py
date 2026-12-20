"""Candidate PPCM / CMD-INOCA definitions: counted only, never applied to training labels."""
import pandas as pd

from mcp_adapter.label_options import cmd_strict_events, compare_label_options, ppcm_wide_events


def _ev(rows):
    return pd.DataFrame([{"person_id": p, "grp": g, "concept_code": c, "event_date": pd.Timestamp(d),
                          "visit_concept_id": 9201, "index_date": pd.Timestamp(i)} for p, g, c, d, i in rows])


IDX = "2024-03-01"


def test_ppcm_wide_adds_peripartum_cardiomyopathy_only():
    ev = _ev([
        (1, "repro_delivery", "O80", "2024-02-20", IDX), (1, "out_cardiomyopathy", "I42.0", "2024-03-10", IDX),
        (2, "repro_delivery", "O80", "2024-02-20", IDX), (2, "out_heart_failure", "I50.9", "2024-09-30", IDX),
        (3, "repro_delivery", "O80", "2024-02-20", IDX), (3, "out_cardiomyopathy", "I42.0", "2024-03-10", IDX),
        (3, "out_cardiomyopathy", "I42.0", "2022-01-01", IDX),            # known before the pregnancy
        (4, "out_cardiomyopathy", "I42.0", "2024-03-10", IDX),            # no delivery
    ])
    new = ppcm_wide_events(ev)
    assert set(new[new.grp == "cond_PPCM"].person_id) == {1}             # 2 too late, 3 prior disease, 4 no delivery


def test_cmd_strict_needs_function_test_or_clean_angiogram():
    ev = _ev([(p, "cond_CMD_INOCA", "I20.81", "2024-03-10", IDX) for p in (1, 2, 3, 4)])
    procs = pd.DataFrame([
        {"person_id": 1, "grp": "proc_coronary_function", "event_date": pd.Timestamp("2024-03-05")},
        {"person_id": 2, "grp": "proc_coronary_angio", "event_date": pd.Timestamp("2024-02-01")},
        {"person_id": 3, "grp": "proc_coronary_angio", "event_date": pd.Timestamp("2024-02-01")},
        {"person_id": 3, "grp": "proc_pci", "event_date": pd.Timestamp("2024-02-02")},     # obstructive
    ])
    kept = cmd_strict_events(ev, procs)
    assert set(kept[kept.grp == "cond_CMD_INOCA"].person_id) == {1, 2}   # 3 had PCI, 4 no evidence


def test_compare_label_options_counts_by_split(tmp_path):
    from mcp_adapter.config import StudyConfig
    from pathlib import Path
    cfg = StudyConfig.load(Path(__file__).parents[1] / "config/study.yaml")
    n = 60
    cohort = pd.DataFrame({"person_id": range(n), "index_date": pd.Timestamp(IDX),
                           "split": ["train"] * 40 + ["val"] * 10 + ["test"] * 10})
    rows = []
    for p in range(n):
        rows.append((p, "repro_delivery", "O80", "2024-02-25", IDX))
        rows.append((p, "out_cardiomyopathy", "I42.0", "2024-03-10", IDX))
        if p % 2 == 0:
            rows.append((p, "cond_PPCM", "O90.3", "2024-03-10", IDX))
    cohort.to_pickle(tmp_path / "cohort.pkl"); _ev(rows).to_pickle(tmp_path / "code_events.pkl")
    out = compare_label_options(tmp_path, cfg).set_index("definition")
    cur = out.loc["current: O90.3 only"]; wide = out[out.index.str.startswith("wider")].iloc[0]
    assert wide.test == "<11"   # suppressed, not reportable
    assert wide.test_reportable.startswith("no")
    assert cur.total == "suppressed" and wide.total == "suppressed"   # test hidden, so totals hidden too


def _study(tmp_path, cfg):
    """Six women: 0 O90.3; 1 peripartum I42 only; 2 CMD code with a function test; 3 CMD code only."""
    co = pd.DataFrame({"person_id": range(6), "index_date": pd.Timestamp(IDX),
                       "split": ["train", "train", "val", "test", "train", "val"]})
    ev = _ev([(0, "cond_PPCM", "O90.3", "2024-03-10", IDX), (0, "repro_delivery", "O80", "2024-02-25", IDX),
              (1, "repro_delivery", "O80", "2024-02-25", IDX), (1, "out_cardiomyopathy", "I42.0", "2024-03-10", IDX),
              (2, "cond_CMD_INOCA", "I20.81", "2024-03-10", IDX), (3, "cond_CMD_INOCA", "I20.81", "2024-03-10", IDX)])
    for p in (2, 3):     # two dates so the two-codes rule is met
        ev = pd.concat([ev, _ev([(p, "cond_CMD_INOCA", "I20.81", "2024-03-20", IDX)])], ignore_index=True)
    from mcp_adapter.labels import build_labels
    labels = build_labels(ev, co.assign(death_date=pd.NaT, cause_concept_id=None, outcome_observable=True,
                                         stratum="E_x", age=40, year_of_birth=1984), cfg)
    co.to_pickle(tmp_path / "cohort.pkl"); ev.to_pickle(tmp_path / "code_events.pkl")
    labels.to_pickle(tmp_path / "labels.pkl")
    pd.DataFrame([{"person_id": 2, "grp": "proc_coronary_function", "event_date": pd.Timestamp("2024-03-01")}]
                 ).to_pickle(tmp_path / "procedures.pkl")
    return labels


def test_relabel_changes_only_ppcm_and_cmd(tmp_path):
    from pathlib import Path
    from mcp_adapter.config import StudyConfig
    from mcp_adapter.label_options import new_positive_sample, relabel_study
    cfg = StudyConfig.load(Path(__file__).parents[1] / "config/study.yaml")
    assert cfg.label_definitions == {"ppcm_definition": "wide", "cmd_inoca_definition": "strict"}
    old = _study(tmp_path, cfg)
    assert old.set_index("person_id").y_PPCM.tolist()[:2] == [1.0, 0.0]
    import pytest
    with pytest.raises(ValueError, match="audit"):
        relabel_study(tmp_path, cfg)
    new, rep = relabel_study(tmp_path, cfg, allow_without_audit=True)
    n = new.set_index("person_id")
    assert n.y_PPCM.tolist()[:2] == [1.0, 1.0]                  # peripartum I42 now counts
    assert n.loc[2, "y_CMD_INOCA"] == 1.0 and n.loc[3, "y_CMD_INOCA"] == 0.0   # code alone no longer counts
    other = [c for c in old.columns if c not in ("y_PPCM", "y_CMD_INOCA")]
    pd.testing.assert_frame_equal(old[other], new[other])        # nothing else moved
    assert (tmp_path / "labels_before_relabel.pkl").exists()
    assert set(rep.label) == {"y_PPCM", "y_CMD_INOCA"} and (rep.total == "suppressed").all()
    s = new_positive_sample(old, new, "PPCM", n=22)
    assert s.person_id.tolist() == [1] and s.algo_label.tolist() == [1]
