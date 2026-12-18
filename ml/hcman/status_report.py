"""Status report: one self-contained HTML page built from the aggregate reports of one or more runs.

Run inside the workspace, e.g.

    python -m hcman.status_report \
        --run "No ECG (17 Dec)=$WB/reports_ablation_v3" --run "With ECG (18 Dec)=$WB/reports_ecg" \
        --notes docs/status_2026-12-18.md --out "$WB/status_report_2026-12-18.html"

It reads only reports 10, 11 and 12, which are already aggregate and small-cell suppressed, so the page
holds no row-level data. Open it in the browser and print to PDF if a PDF is needed. The last run given
is treated as the current one for the leakage and fairness sections.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from .evaluate import TARGETS

LABELS = {"SCAD": "SCAD", "PPCM": "PPCM", "PREECLAMPSIA_CVD": "Preeclampsia CVD", "TAKOTSUBO": "Takotsubo",
          "CMD_INOCA": "CMD/INOCA", "FMD": "FMD", "mace": "MACE (12 months)", "postpartum": "Postpartum CVD",
          "atypical": "Atypical presentation", "fmd_trigger": "FMD screening trigger", "risk_tier": "Risk tier"}
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;
color:#1b2333;line-height:1.5}h1{font-size:26px;margin-bottom:4px}h2{font-size:19px;margin-top:32px;
border-bottom:2px solid #dfe4ec;padding-bottom:4px}h3{font-size:16px}.sub{color:#5a6577;margin-top:0}
table{border-collapse:collapse;margin:10px 0 6px;font-size:14px}th,td{border:1px solid #dfe4ec;padding:5px 9px;
text-align:left}th{background:#14213d;color:#fff;font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.met{background:#e3edf9}.miss{background:#fbe3d6}.flag{background:#fbe3d6;font-weight:600}.note{color:#5a6577;font-size:13px}
img{max-width:100%}@media print{body{margin:0}h2{page-break-after:avoid}table{page-break-inside:avoid}}
"""


def _num(x, nd=3):
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return html.escape(str(x)) if pd.notna(x) else "—"


def _md(text: str) -> str:
    """Small Markdown subset: #/##/### headings, - bullets, **bold**, `code`, paragraphs."""
    out, para, items = [], [], []

    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", s)

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>"); para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>"); items.clear()

    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif m := re.match(r"(#{1,3}) (.*)", s):
            flush(); n = len(m[1]) + 1; out.append(f"<h{n}>{inline(m[2])}</h{n}>")
        elif s.startswith(("- ", "* ")):
            if para:
                flush()
            items.append(s[2:])
        elif items and line.startswith("  "):
            items[-1] += " " + s
        else:
            if items:
                flush()
            para.append(s)
    flush()
    return "\n".join(out)


def _table(df: pd.DataFrame, classes: dict | None = None) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    rows = []
    for i, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]; cls = (classes or {}).get((i, c), "")
            is_num = isinstance(v, float) or (isinstance(v, str) and re.fullmatch(r"-?\d+\.\d+", v or ""))
            cls = (cls + " num").strip() if is_num else cls
            cells.append(f'<td class="{cls}">{v if isinstance(v, str) else _num(v)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def _target_text(task):
    if task not in TARGETS:
        return "—"
    metric, t = TARGETS[task]
    return f"{'Balanced accuracy' if metric == 'accuracy' else metric.capitalize() if metric != 'auroc' else 'AUROC'} ≥ {t:.2f}"


def _status(r) -> tuple[str, str]:
    if str(r.get("held_back", "")).lower() == "true":
        return "Held back", ""
    n = str(r.get("n_pos", ""))
    if n.startswith("<"):
        return f"Too few cases ({n})", ""
    m = str(r.get("meets_target", "")).lower()
    return {"true": ("Met", "met"), "false": ("Not met", "miss")}.get(m, ("No target", ""))


def results_table(runs: dict[str, pd.DataFrame]) -> str:
    names = list(runs)
    cur = runs[names[-1]]
    rows, cls = [], {}
    for i, task in enumerate(cur.task):
        row = {"Outcome": LABELS.get(task, task), "Target": _target_text(task)}
        for n in names:
            r = runs[n].set_index("task").loc[task] if task in set(runs[n].task) else None
            row[f"AUROC · {n}"] = _num(r["auroc"]) if r is not None else "—"
        r = cur.set_index("task").loc[task]
        if "auroc_acute" in cur and pd.notna(r.get("auroc_acute")):
            row["AUROC, acute presenters"] = _num(r["auroc_acute"])
        else:
            row["AUROC, acute presenters"] = "—"
        metric = TARGETS.get(task, (None,))[0]
        col = "balanced_accuracy" if metric == "accuracy" else metric
        row["Value vs target"] = _num(r.get(col)) if col in cur.columns and metric != "auroc" else (
            _num(r["auroc"]) if metric == "auroc" else "—")
        row["Status"], c = _status(r)
        if c:
            cls[(i, "Status")] = c
        rows.append(row)
    return _table(pd.DataFrame(rows), cls)


def leakage_table(cur: pd.DataFrame) -> str:
    need = ["auroc_presentation_baseline", "auroc_gain_over_baseline", "flag_not_beating_baseline"]
    if not set(need) <= set(cur.columns):
        return '<p class="note">This run predates the leakage columns.</p>'
    rows, cls = [], {}
    for i, r in cur.reset_index(drop=True).iterrows():
        flag = str(r.flag_not_beating_baseline).lower() == "true"
        rows.append({"Outcome": LABELS.get(r.task, r.task), "Presentation group alone": _num(r[need[0]]),
                     "Model gain": _num(r[need[1]]), "Flagged": ("Yes (held back)" if str(r.get("held_back", "")).lower() == "true" else "Yes") if flag else ("No" if str(
                         r[need[2]]).lower() == "false" else _num(r[need[2]]))})
        if flag:
            cls[(i, "Flagged")] = "flag"
    return _table(pd.DataFrame(rows), cls)


def fairness_table(runs: dict[str, pd.DataFrame]) -> str:
    def auc(r):
        v = _num(r.get("mace_auroc"))
        lo, hi = r.get("mace_auroc_lo"), r.get("mace_auroc_hi")
        if v != "—" and pd.notna(lo) and pd.notna(hi) and _num(lo) != "—" and "suppressed" not in str(lo):
            v += f" ({_num(lo)}–{_num(hi)})"
        return v
    rows, gaps = [], []
    for n, f in runs.items():
        for _, r in f.iterrows():
            if str(r["group"]).startswith("gap"):
                gaps.append(f"{n}: {auc(r)}")
                continue
            rows.append({"Run": n, "Group": r["group"], "Women (test)": str(r["n"]),
                         "MACE AUROC (95% CI)": auc(r), "PPCM miss rate": _num(r["ppcm_fnr"])})
        if not any(str(g).startswith("gap") for g in f["group"]):
            g = f.set_index("group")["mace_auroc"]
            try:
                gaps.append(f"{n}: {float(g['non-Black']) - float(g['Black']):.3f}")
            except (KeyError, ValueError):
                pass
    out = _table(pd.DataFrame(rows))
    if gaps:
        out += ('<p class="note">MACE AUROC gap, non-Black minus Black women (proposed limit 0.05; a CI that '
                f'includes 0 means the gap is not distinguishable from noise): {"; ".join(gaps)}.</p>')
    return out


def curve(summaries: dict[str, dict]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return '<p class="note">matplotlib not installed: training curve omitted.</p>'
    fig, ax = plt.subplots(figsize=(8.5, 3.2), dpi=110)
    notes = []
    for n, s in summaries.items():
        h = s.get("history", [])
        if not h:
            continue
        ep = [x["epoch"] for x in h]; v = [x["val_macro_auroc"] for x in h]
        ax.plot(ep, v, marker="o", ms=3, lw=1.5, label=n)
        b = max(range(len(v)), key=lambda i: v[i])
        ax.scatter([ep[b]], [v[b]], s=60, zorder=3, edgecolor="black")
        notes.append(f"{n}: best epoch {ep[b]} (validation {v[b]:.3f}), {len(h)} epochs run")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-AUROC"); ax.grid(alpha=.3); ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()
    return (f'<img alt="Validation macro-AUROC per epoch" src="data:image/png;base64,{img}">'
            f'<p class="note">{"; ".join(notes)}. Training stops after 15 epochs without a new best; '
            "the best epoch is the model that is scored on test.</p>")


def build(runs: dict[str, Path], notes: str = "", title: str = "HCMAN status report") -> str:
    m = {n: pd.read_csv(d / "10_test_metrics.csv") for n, d in runs.items()}
    f = {n: pd.read_csv(d / "11_fairness.csv") for n, d in runs.items() if (d / "11_fairness.csv").exists()}
    s = {n: json.loads((d / "12_training_summary.json").read_text()) for n, d in runs.items()
         if (d / "12_training_summary.json").exists()}
    cur = list(runs)[-1]
    streams = "; ".join(f"{n}: {', '.join(x.get('modalities', ['ehr, labs, repro (not recorded)']))}"
                        for n, x in s.items())
    parts = [f"<h1>{html.escape(title)}</h1>",
             f'<p class="sub">Cardio AI · Women\'s CVD study · generated {date.today():%d %B %Y}</p>',
             _md(notes) if notes else "",
             "<h2>Test results by run</h2>", results_table(m),
             f'<p class="note">Held-out test set, scored once per run; cut-offs set on validation. '
             f"Acute presenters = strata C, D and G. Inputs used: {html.escape(streams)}.</p>",
             f"<h2>Leakage check ({html.escape(cur)})</h2>",
             "<p>Each outcome against the AUROC a woman's presentation group alone reaches. A flagged outcome "
             "is not reported as a result.</p>", leakage_table(m[cur])]
    if f:
        parts += ["<h2>Fairness</h2>", fairness_table(f)]
    if s:
        parts += ["<h2>Training</h2>", curve(s)]
    parts.append('<p class="note">Aggregate results only; counts below 11 are suppressed in the source '
                 "reports. No row-level data is included.</p>")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>" \
           f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="NAME=REPORT_DIR",
                    help="a run's report folder; repeat in order, the last is the current run")
    ap.add_argument("--notes", help="Markdown file with the narrative (problems solved, status, next steps)")
    ap.add_argument("--title", default="HCMAN status report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = {}
    for r in a.run:
        name, _, d = r.partition("=")
        if not d:
            ap.error(f"--run needs NAME=REPORT_DIR, got {r!r}")
        if not (Path(d) / "10_test_metrics.csv").exists():
            ap.error(f"no 10_test_metrics.csv in {d}")
        runs[name] = Path(d)
    notes = Path(a.notes).read_text() if a.notes else ""
    Path(a.out).write_text(build(runs, notes, a.title))
    print(f"wrote {a.out}")
    return a.out


if __name__ == "__main__":
    main()
