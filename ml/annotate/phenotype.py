"""Chart review of the automatic condition labels (phenotype validation).

The six condition labels are produced automatically from ICD-10-CM codes (mcp_adapter.labels).
Before training on them, a cardiologist reviews a sample of records to measure how often the
automatic label is right: PPV on sampled positives, NPV on sampled negatives. This is also where
problems like iatrogenic coronary dissections coded as I25.42 (not SCAD) show up.

  1. sample   — per condition, n positives and n negatives (half of the negatives are "near
                misses": a code of that condition that did not meet the labelling rule).
  2. context  — pulls each sampled woman's diagnoses, procedures, key labs and, when the platform
                exposes the OMOP NOTE table, clinical notes, from 30 days before index to the end
                of the label window. Stays inside the workbench.
  3. review   — reviewers work through the queue in the Jupyter tool (annotate.review_ui), blinded
                to the automatic label.
  4. report   — PPV and NPV with 95% Wilson intervals per condition, small cells suppressed.

    from annotate.phenotype import sample_for_review, fetch_context, validation_report
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from mcp_adapter import concepts as C
from mcp_adapter.backend import Backend, days_between
from mcp_adapter.config import StudyConfig

from .store import AnnotationStore

REVIEW_VIEW = "hcman_review_people"
VERDICTS = ["yes", "no", "unsure"]

QUESTION = {
    "SCAD": "Spontaneous coronary artery dissection (not iatrogenic or traumatic)?",
    "PPCM": "Peripartum cardiomyopathy (new LV dysfunction late pregnancy to 5 months postpartum, no other cause)?",
    "PREECLAMPSIA_CVD": "Preeclampsia, eclampsia or HELLP in this pregnancy?",
    "TAKOTSUBO": "Takotsubo (stress) cardiomyopathy?",
    "CMD_INOCA": "Coronary microvascular dysfunction / INOCA (ischaemia without obstructive CAD)?",
    "FMD": "Fibromuscular dysplasia?",
    # outcome labels (same review flow; sampled only among women whose outcome is observable)
    "mace": "MI, stroke, heart failure needing admission or ED care, or death, from day 8 to 12 months after index?",
    "postpartum_cvd": ("MI, stroke, heart failure, cardiomyopathy, SCAD, Takotsubo or PPCM from day 8 after "
                       "index to 12 months after delivery?"),
    "atypical": "ACS at index presenting WITHOUT chest pain (e.g. fatigue, nausea, dyspnoea, jaw/back/epigastric pain)?",
}

# Outcome labels that can be chart-reviewed like the conditions: label column y_<name>, mask
# m_<name> (only women with the outcome observable are sampled), and the code groups whose
# presence without a positive label makes a "near miss" negative.
OUTCOMES_REVIEW = {
    "mace": ["out_mi", "out_stroke", "out_heart_failure"],
    "postpartum_cvd": ["out_mi", "out_stroke", "out_heart_failure", "out_cardiomyopathy",
                       "cond_SCAD", "cond_TAKOTSUBO", "cond_PPCM"],
    "atypical": ["sym_atypical"],
}
REVIEWABLE = list(C.CONDITION_ORDER) + list(OUTCOMES_REVIEW)


def task_name(condition: str) -> str:
    return f"phenotype:{condition}"


def sample_for_review(labels: pd.DataFrame, code_events: pd.DataFrame, conditions=None,
                      n_pos: int = 50, n_neg: int = 50, seed: int = 0) -> pd.DataFrame:
    """-> person_id, condition, algo_label, stratum ('positive', 'near-miss negative', 'negative').

    `conditions` may also name outcome labels (OUTCOMES_REVIEW: mace, postpartum_cvd, atypical);
    pass REVIEWABLE to review all nine. Outcomes are sampled only where their mask is 1."""
    rng = np.random.default_rng(seed)
    conditions = conditions or C.CONDITION_ORDER
    rows = []
    for c in conditions:
        lab = labels.set_index("person_id")
        y = lab[f"y_{c}"]
        if f"m_{c}" in lab:                                  # outcome not observable -> not reviewable
            y = y[lab[f"m_{c}"] > 0]
        pos = y[y == 1].index.to_numpy()
        groups = OUTCOMES_REVIEW.get(c, [f"cond_{c}"])
        coded = set(code_events.loc[code_events.grp.isin(groups), "person_id"])
        neg = y[y == 0].index
        near = np.array([p for p in neg if p in coded])
        far = np.array([p for p in neg if p not in coded])
        take = lambda arr, k: rng.choice(arr, min(k, len(arr)), replace=False) if len(arr) else []
        k_near = min(n_neg // 2, len(near))
        for p in take(pos, n_pos):
            rows.append((int(p), c, 1, "positive"))
        for p in take(near, k_near):
            rows.append((int(p), c, 0, "near-miss negative"))
        for p in take(far, n_neg - k_near):
            rows.append((int(p), c, 0, "negative"))
    s = pd.DataFrame(rows, columns=["person_id", "condition", "algo_label", "stratum"])
    # random order so reviewers cannot infer the label from position in the queue
    return s.sample(frac=1, random_state=seed).reset_index(drop=True)


def fetch_context(be: Backend, cfg: StudyConfig, cohort: pd.DataFrame, person_ids,
                  before_days: int = 30) -> dict[str, pd.DataFrame]:
    """Diagnoses, procedures, labs and (if available) notes for the sampled women, relative days."""
    who = cohort[cohort.person_id.isin(set(person_ids))][["person_id", "index_date"]]
    be.register(who, REVIEW_VIEW)
    cdm, voc = cfg.cdm_schema, cfg.vocab_schema
    lo, hi = -before_days, max(cfg.label_window_days, cfg.outcome_window_days)
    d = lambda col: days_between(cfg.dialect, col, "w.index_date")

    dx = be.sql(f"""
SELECT x.person_id, {d('x.condition_start_date')} AS rel_day, c.concept_code AS code,
       c.concept_name AS name, v.visit_concept_id
FROM {cdm}.condition_occurrence x JOIN {REVIEW_VIEW} w ON w.person_id = x.person_id
JOIN {voc}.concept c ON c.concept_id = x.condition_source_concept_id
LEFT JOIN {cdm}.visit_occurrence v ON v.visit_occurrence_id = x.visit_occurrence_id
WHERE {d('x.condition_start_date')} BETWEEN {lo} AND {hi}""")
    px = be.sql(f"""
SELECT x.person_id, {d('x.procedure_date')} AS rel_day, c.vocabulary_id AS vocab,
       c.concept_code AS code, c.concept_name AS name
FROM {cdm}.procedure_occurrence x JOIN {REVIEW_VIEW} w ON w.person_id = x.person_id
JOIN {voc}.concept c ON c.concept_id = x.procedure_concept_id
WHERE {d('x.procedure_date')} BETWEEN {lo} AND {hi}""")
    labs = be.sql(f"""
SELECT DISTINCT x.person_id, {d('x.measurement_date')} AS rel_day, c.concept_name AS name,
       x.value_as_number AS value, x.unit_source_value AS unit
FROM {cdm}.measurement x JOIN {REVIEW_VIEW} w ON w.person_id = x.person_id
JOIN {voc}.concept c ON c.concept_id = x.measurement_concept_id
WHERE x.value_as_number IS NOT NULL AND c.vocabulary_id = 'LOINC'
  AND c.concept_code IN ({", ".join("'" + x + "'" for x in C.CARDIAC_EVAL_LOINC + ["2160-0", "718-7"])})
  AND {d('x.measurement_date')} BETWEEN {lo} AND {hi}""")
    try:
        notes = be.sql(f"""
SELECT x.person_id, {d('x.note_date')} AS rel_day, x.note_title AS title, x.note_text AS text
FROM {cdm}.note x JOIN {REVIEW_VIEW} w ON w.person_id = x.person_id
WHERE {d('x.note_date')} BETWEEN {lo} AND {hi}""")
    except Exception:          # NOTE table not exposed on this platform/schema
        notes = pd.DataFrame(columns=["person_id", "rel_day", "title", "text"])
    parts = [notes] + [(echo_result_notes if src.get("kind") == "echo_results" else report_notes)
                       (be, cfg, name, src, lo, hi) for name, src in cfg.report_sources.items()]
    notes = pd.concat([p for p in parts if len(p)] or [notes], ignore_index=True)
    return {"diagnoses": dx, "procedures": px, "labs": labs, "notes": notes}


def _review_join(cfg: StudyConfig, name: str, src: dict, default: str) -> tuple[str, str]:
    """JOIN clause and person_id expression linking report table `r` to the review women.

    person_key: person_id (OMOP id in the table) | clinic_number (PATIENT_CLINIC_NUMBER, mapped through
    platform.person_map) | patient_dk (PATIENT_DK, through DIM_PATIENT to the clinic number)."""
    key, col = src.get("person_key", default), f"r.{src['person_column']}"
    if key in ("clinic_number", "patient_dk"):                        # Mayo-native patient keys
        from mcp_adapter.imaging_sources import person_join
        if key == "patient_dk":
            dim = cfg.dim_patient
            mc = f"dp.{dim['clinic_number_column']}"
            hop = f"JOIN {dim['table']} dp ON dp.{dim['dk_column']} = {col} "
        else:
            mc, hop = col, ""
        return (f"{hop}{person_join(cfg, 'pm', mc)} JOIN {REVIEW_VIEW} w ON w.person_id = pm.person_id",
                "pm.person_id")
    if key == "person_id":
        return f"JOIN {REVIEW_VIEW} w ON w.person_id = {col}", col
    raise ValueError(f"reports.{name}.person_key must be person_id, clinic_number or patient_dk, not {key!r}")


def report_notes(be: Backend, cfg: StudyConfig, name: str, src: dict, lo: int, hi: int) -> pd.DataFrame:
    """Free-text reports from a Mayo-native table (e.g. echo notes, radiology reports, signed ECG
    reports) configured under `reports:` in study.yaml. Skipped, not failed, until all four columns
    are configured.

    person_key: person_id (OMOP id in the table) | clinic_number (PATIENT_CLINIC_NUMBER, mapped through
    platform.person_map) | patient_dk (PATIENT_DK, through DIM_PATIENT to the clinic number).
    extra_text_column: appended to the text (e.g. the cardiologist's ECG comments). `title`: what the
    reviewer sees (default: the source name). Rows repeated per snippet (FACT_ECG) are collapsed."""
    empty = pd.DataFrame(columns=["person_id", "rel_day", "title", "text"])
    need = ("table", "person_column", "date_column", "text_column")
    if not all(src.get(k) for k in need):
        return empty
    d = days_between(cfg.dialect, f"r.{src['date_column']}", "w.index_date")
    try:
        join, pid = _review_join(cfg, name, src, "person_id")
        text = f"CAST(r.{src['text_column']} AS STRING)"
        if src.get("extra_text_column"):
            text = (f"CONCAT(COALESCE({text}, ''), ' ', "
                    f"COALESCE(CAST(r.{src['extra_text_column']} AS STRING), ''))")
        title = str(src.get("title") or name).replace("'", "''")
        out = be.sql(f"""
SELECT DISTINCT {pid} AS person_id, {d} AS rel_day, '{title}' AS title, {text} AS text
FROM {src['table']} r {join}
WHERE {d} BETWEEN {lo} AND {hi}""")
        out["text"] = out.text.astype(str).str.strip()
        return out[out.text.ne("") & out.text.ne("None")].reset_index(drop=True)
    except ValueError:
        raise
    except Exception as e:
        import logging
        logging.getLogger("annotate.phenotype").warning("report source %s skipped: %s", name, e)
        return empty


def echo_result_notes(be: Backend, cfg: StudyConfig, name: str, src: dict, lo: int, hi: int) -> pd.DataFrame:
    """Structured echo LVEF as note rows ("LVEF 35%") so the automatic audit and reviewers see it
    beside the free text. MCP (28 Oct 2026): pick the LVEF result types in DIM_ECHO_TEST_RESULT_TYPE
    by ECHO_TEST_RESULT_NAME / ECHO_TEST_RESULT_DESCRIPTION; the value is FACT_ECHO_RESULTS.
    ECHO_RESULT_VALUE. person_key as in report_notes (default clinic_number; FACT_ECHO_RESULTS on
the platform is keyed by PATIENT_DK). A study can carry several LVEFs (biplane, visual, 3-D): each is kept with
    its result name in the title. Skipped, not failed, until every column is configured."""
    from mcp_adapter.backend import regex_match
    empty = pd.DataFrame(columns=["person_id", "rel_day", "title", "text"])
    need = ("results_table", "result_type_table", "result_type_key", "name_column", "value_column",
            "person_column", "date_column", "match_pattern")
    if not all(src.get(k) for k in need):
        return empty
    d = days_between(cfg.dialect, f"r.{src['date_column']}", "w.index_date")
    label = f"UPPER(CONCAT(COALESCE(CAST(t.{src['name_column']} AS STRING), ''), ' ', " \
            f"COALESCE(CAST(t.{src.get('description_column') or src['name_column']} AS STRING), '')))"
    cond = [regex_match(cfg.dialect, label, src["match_pattern"])]
    if src.get("exclude_pattern"):
        cond.append(f"NOT {regex_match(cfg.dialect, label, src['exclude_pattern'])}")
    try:
        join, pid = _review_join(cfg, name, src, "clinic_number")   # FACT_ECHO_RESULTS: patient_dk
        key = src["result_type_key"]
        return be.sql(f"""
SELECT DISTINCT {pid} AS person_id, {d} AS rel_day,
       CONCAT('{name}: ', CAST(t.{src['name_column']} AS STRING)) AS title,
       CONCAT('LVEF ', CAST(r.{src['value_column']} AS STRING), '%') AS text
FROM {src['results_table']} r
JOIN {src['result_type_table']} t ON t.{key} = r.{key}
{join}
WHERE r.{src['value_column']} IS NOT NULL AND {' AND '.join(cond)} AND {d} BETWEEN {lo} AND {hi}""")
    except ValueError:
        raise
    except Exception as e:
        import logging
        logging.getLogger("annotate.phenotype").warning("report source %s skipped: %s", name, e)
        return empty


def save_context(ctx: dict[str, pd.DataFrame], path: str | Path) -> None:
    pd.to_pickle(ctx, path)


def load_context(path: str | Path) -> dict[str, pd.DataFrame]:
    return pd.read_pickle(path)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 3), round(c + h, 3))


def spot_checks_needed(target: float, z: float = 1.96, cap: int = 100_000) -> int:
    """Fewest spot-checks for which perfect agreement reaches `target` as the Wilson lower bound
    (n / (n + z^2)). Fewer than this and the spot-check cannot pass, whatever the labels' quality:
    0.95 needs 73, 0.90 needs 35, 0.85 needs 22, 0.80 needs 16."""
    if not 0 < target < 1:
        return 0 if target <= 0 else cap
    n = max(1, math.floor(z * z * target / (1 - target)))
    while n < cap and wilson(n, n, z)[0] < target:
        n += 1
    return n


def validation_report(sample: pd.DataFrame, store: AnnotationStore, min_cell: int = 11) -> pd.DataFrame:
    """PPV (reviewer agrees on algorithm positives) and NPV (on negatives), 'unsure' excluded."""
    rows = []
    for c, g in sample.groupby("condition"):
        lat = store.latest(task_name(c)).set_index("item_id").value
        g = g.assign(verdict=g.person_id.astype(str).map(lat))
        for lab, name in ((1, "PPV"), (0, "NPV")):
            gg = g[(g.algo_label == lab) & g.verdict.isin(["yes", "no"])]
            agree = int((gg.verdict == ("yes" if lab == 1 else "no")).sum())
            n = len(gg)
            lo, hi = wilson(agree, n)
            rows.append({"condition": c, "metric": name, "n_reviewed": n, "n_agree": agree,
                         "value": round(agree / n, 3) if n else None, "ci_low": lo, "ci_high": hi,
                         "n_unsure": int(((g.algo_label == lab) & (g.verdict == "unsure")).sum()),
                         "n_pending": int(((g.algo_label == lab) & g.verdict.isna()).sum())})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.astype(object)
    small = pd.to_numeric(out.n_reviewed) < min_cell
    out.loc[small, ["value", "ci_low", "ci_high"]] = "suppressed"
    for col in ("n_reviewed", "n_agree", "n_unsure", "n_pending"):
        v = pd.to_numeric(out[col])
        out.loc[(v > 0) & (v < min_cell), col] = f"<{min_cell}"
    return out
