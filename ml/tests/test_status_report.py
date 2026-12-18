"""Status report: built from aggregate reports only, one self-contained HTML page."""
import json

import pandas as pd

from hcman import status_report


def _run(d, auroc, with_leak=True, mods=None):
    d.mkdir()
    rows = [{"task": "SCAD", "n_pos": 211, "auroc": auroc, "auroc_acute": 0.9, "sensitivity": 0.95,
             "meets_target": True, "held_back": False},
            {"task": "PPCM", "n_pos": "<11", "auroc": "suppressed (<11 positives)", "sensitivity": None,
             "meets_target": None, "held_back": False},
            {"task": "CMD_INOCA", "n_pos": 17, "auroc": 0.86, "sensitivity": 0.7, "meets_target": None,
             "held_back": True},
            {"task": "postpartum", "n_pos": 14, "auroc": 0.74, "sensitivity": 0.5, "balanced_accuracy": 0.68,
             "meets_target": False, "held_back": False}]
    df = pd.DataFrame(rows)
    if with_leak:
        df["auroc_presentation_baseline"] = [0.88, None, 0.87, 0.46]
        df["auroc_gain_over_baseline"] = [0.1, None, -0.01, 0.28]
        df["flag_not_beating_baseline"] = [False, None, True, False]
    df.to_csv(d / "10_test_metrics.csv", index=False)
    pd.DataFrame([{"group": "Black", "n": 467, "ppcm_pos": "<11", "ppcm_fnr": "suppressed", "mace_auroc": 0.80},
                  {"group": "non-Black", "n": 8671, "ppcm_pos": "<11", "ppcm_fnr": "suppressed", "mace_auroc": 0.88}]
                 ).to_csv(d / "11_fairness.csv", index=False)
    (d / "12_training_summary.json").write_text(json.dumps(
        {"history": [{"epoch": i, "val_macro_auroc": 0.9 + i / 100} for i in range(4)],
         **({"modalities": mods} if mods else {})}))
    return d


def test_report_compares_runs_and_flags(tmp_path):
    a = _run(tmp_path / "a", 0.958, with_leak=False)
    b = _run(tmp_path / "b", 0.980, mods=["ehr", "labs", "repro", "ecg"])
    notes = tmp_path / "n.md"; notes.write_text("## Summary\n\nECG **helps**.\n\n- item one\n- item two\n")
    out = tmp_path / "r.html"
    status_report.main(["--run", f"No ECG={a}", "--run", f"With ECG={b}", "--notes", str(notes), "--out", str(out)])
    page = out.read_text()
    assert page.startswith("<!DOCTYPE html>") and "<b>helps</b>" in page and "<li>item one</li>" in page
    assert "0.958" in page and "0.980" in page                     # both runs side by side
    assert "Yes (held back)" in page                               # CMD flagged, marked held back
    assert "Balanced accuracy ≥ 0.85" in page and "0.680" in page  # postpartum judged on balanced accuracy
    assert "Too few cases (&lt;11)" in page or "Too few cases (<11)" in page
    assert "0.080" in page                                         # fairness gap 0.88 - 0.80
    assert ">nan<" not in page
    assert "ehr, labs, repro, ecg" in page


def test_fairness_rows_show_ci_and_gap(tmp_path):
    f = pd.DataFrame([{"group": "Black", "n": 467, "ppcm_pos": "<11", "ppcm_fnr": "suppressed",
                       "mace_auroc": 0.80, "mace_auroc_lo": 0.74, "mace_auroc_hi": 0.86},
                      {"group": "non-Black", "n": 8671, "ppcm_pos": "<11", "ppcm_fnr": "suppressed",
                       "mace_auroc": 0.88, "mace_auroc_lo": 0.87, "mace_auroc_hi": 0.89},
                      {"group": "gap (non-Black minus Black)", "n": "", "ppcm_pos": "", "ppcm_fnr": "",
                       "mace_auroc": 0.08, "mace_auroc_lo": 0.02, "mace_auroc_hi": 0.14}])
    page = status_report.fairness_table({"Fair run": f})
    assert "0.800 (0.740–0.860)" in page and "Fair run: 0.080 (0.020–0.140)" in page
    assert page.count("<tr>") == 3      # header + 2 groups; the gap goes in the note, not the table
