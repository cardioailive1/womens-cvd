"""Fixes first made in the MCP workspace (N. Rajani, Dec 2026): site from visits, echo results by
PATIENT_DK, SNOMED pulse rate."""
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from annotate.phenotype import REVIEW_VIEW, echo_result_notes
from mcp_adapter import queries as Q
from mcp_adapter.backend import DuckDBBackend
from mcp_adapter.config import StudyConfig
from tests.synthetic_omop import load_into_duckdb

ROOT = Path(__file__).resolve().parents[1]


def _setup(tmp_path):
    con = duckdb.connect(); load_into_duckdb(con)
    cfg = StudyConfig.load(ROOT / "config/study.yaml", dialect="duckdb", cdm_schema="omop_cdm",
                           vocab_schema="omop_cdm", report_dir=str(tmp_path / "rep"))
    return con, DuckDBBackend(con), cfg


def test_site_comes_from_most_visited_care_site_when_person_has_none(tmp_path):
    con, be, cfg = _setup(tmp_path)
    pid = int(con.execute("SELECT MIN(person_id) FROM omop_cdm.person WHERE gender_concept_id = 8532").fetchone()[0])
    before = Q.persons(be, cfg).set_index("person_id")
    assert before.care_site_id.notna().all()                                  # person.care_site_id still wins
    con.execute(f"UPDATE omop_cdm.person SET care_site_id = NULL WHERE person_id = {pid}")
    con.execute(f"DELETE FROM omop_cdm.visit_occurrence WHERE person_id = {pid}")
    con.execute(f"""INSERT INTO omop_cdm.visit_occurrence VALUES
        (900001, {pid}, 9202, DATE '2020-01-01', 3), (900002, {pid}, 9202, DATE '2020-02-01', 3),
        (900003, {pid}, 9202, DATE '2020-03-01', 2), (900004, {pid}, 9202, DATE '2020-04-01', NULL)""")
    got = Q.persons(be, cfg).set_index("person_id").loc[pid]
    assert got.care_site_id == 3 and got.care_site_name == "Florida"
    con.execute(f"INSERT INTO omop_cdm.visit_occurrence VALUES (900005, {pid}, 9202, DATE '2020-05-01', 2)")
    assert Q.persons(be, cfg).set_index("person_id").loc[pid].care_site_id == 2   # tie -> lower id


def _echo_tables(con, p):
    con.register("dims", pd.DataFrame({"PATIENT_DK": [7001, 7002], "PATIENT_CLINIC_NUMBER": p.person_source_value}))
    con.execute("CREATE SCHEMA IF NOT EXISTS mcp; CREATE TABLE mcp.dim_patient AS SELECT * FROM dims")
    con.register("rt", pd.DataFrame({"TYPE_DK": [1, 2], "ECHO_TEST_RESULT_NAME": ["LVEF biplane", "LA volume"],
                                     "ECHO_TEST_RESULT_DESCRIPTION": ["Ejection fraction", "Left atrium"]}))
    con.register("res", pd.DataFrame({"PATIENT_DK": [7001, 7001, 7002], "TYPE_DK": [1, 2, 1],
                                      "ECHO_RESULT_VALUE": [35.0, 60.0, 55.0],
                                      "RESULT_DTM": pd.to_datetime(["2020-01-03", "2020-01-03", "2020-01-10"])}))
    con.execute("CREATE TABLE mcp.rtype AS SELECT * FROM rt; CREATE TABLE mcp.res AS SELECT * FROM res")


def test_echo_results_keyed_by_patient_dk(tmp_path):
    con, be, cfg = _setup(tmp_path)
    p = con.execute("SELECT person_id, person_source_value FROM omop_cdm.person ORDER BY person_id LIMIT 2").df()
    _echo_tables(con, p)
    cfg.dim_patient.update(table="mcp.dim_patient")
    be.register(pd.DataFrame({"person_id": p.person_id, "index_date": pd.to_datetime(["2020-01-01"] * 2)}), REVIEW_VIEW)
    src = {"kind": "echo_results", "results_table": "mcp.res", "result_type_table": "mcp.rtype",
           "result_type_key": "TYPE_DK", "name_column": "ECHO_TEST_RESULT_NAME",
           "description_column": "ECHO_TEST_RESULT_DESCRIPTION", "value_column": "ECHO_RESULT_VALUE",
           "person_column": "PATIENT_DK", "date_column": "RESULT_DTM", "match_pattern": "EJECTION|LVEF",
           "person_key": "patient_dk"}
    out = echo_result_notes(be, cfg, "echo_lvef", src, -30, 365).sort_values("person_id")
    assert list(out.person_id) == list(p.person_id) and list(out.text) == ["LVEF 35.0%", "LVEF 55.0%"]
    with pytest.raises(ValueError, match="person_key"):
        echo_result_notes(be, cfg, "echo_lvef", dict(src, person_key="mrn"), -30, 365)


def test_pulse_rate_snomed_code_resolves(tmp_path):
    con, be, cfg = _setup(tmp_path)
    con.execute("INSERT INTO omop_cdm.concept VALUES (99078564, 'Pulse rate', 'SNOMED', 'Observable Entity', '78564009')")
    got = Q.resolve_loinc(be, cfg)
    assert "heart_rate" in set(got[got.concept_code == "78564009"].item)
