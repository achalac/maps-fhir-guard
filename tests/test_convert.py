"""Conversion script with a fake LLM: parallel order, resume after interruption, and repair."""
import importlib
import json
import random
import sys
import time

import pytest

from fhirguard import common, llm, mapper

step4 = importlib.import_module("scripts.04_convert")
pytestmark = pytest.mark.skipif(not (common.PROCESSED / "sample.jsonl.gz").exists(), reason="run step 3 first")


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["04_convert.py", *args])
    step4.main()


def test_parallel_resume_and_repair(monkeypatch, tmp_path):
    monkeypatch.setattr(step4, "RESULTS", tmp_path)
    monkeypatch.setitem(common.CONFIG["conversion"], "workers", 8)
    monkeypatch.setattr(step4, "validate", lambda outputs: [[] if o else ["not JSON"] for o in outputs])

    def fake_chat(model, messages, temperature=0.0, seed=0):
        time.sleep(random.random() / 50)                           # answers come back out of order
        prompt = next(m["content"] for m in messages if "Source record:" in m["content"])
        output = mapper.convert(json.loads(prompt.split("Source record:\n")[-1]))
        if len(messages) == 2:                                     # first attempt: wrong patient
            (output.get("subject") or output["patient"])["reference"] = "Patient/999"
        return {"text": "```json\n" + json.dumps(output) + "\n```", "seconds": 0.1, "tokens_in": 1, "tokens_out": 1}
    monkeypatch.setattr(llm, "chat", fake_chat)

    args = ["--dataset", "synthea", "--limit", "30"]
    run(monkeypatch, "--setup", "B4", *args)
    path = tmp_path / "runs/synthea_known_B4_pilot.jsonl"
    rows = common.read_jsonl(path)
    records = {r["id"]: r for r in step4.load_records("synthea", "known", 30)[0]}
    assert [r["id"] for r in rows] == list(records)

    common.write_jsonl(path, rows[:7])                             # simulate a crash, then resume
    run(monkeypatch, "--setup", "B4", *args)
    assert [r["id"] for r in common.read_jsonl(path)] == list(records)

    run(monkeypatch, "--setup", "GUARD", *args)
    for r in common.read_jsonl(tmp_path / "runs/synthea_known_GUARD_pilot.jsonl"):
        assert r["retries"] == 1
        assert r["output"] == mapper.convert(records[r["id"]]["source"])


def test_column_map_baseline_is_exact_when_the_map_is_right():
    """With a correct column map, MAP converts every drifted layout without errors."""
    from fhirguard import drift, schema_map, scoring
    from fhirguard.fields import extract
    for dataset in ("synthea", "mimic"):
        for condition in ("known", "drifted", "split", "merged"):
            for record in step4.load_records(dataset, condition, 30)[0]:
                cells = schema_map.flatten(record)
                targets = schema_map.TARGETS[dataset, record["type"]][1]
                columns = {t: t if t in cells else drift.RENAME[t] if drift.RENAME[t] in cells else None for t in targets}
                flat = extract(schema_map.generate(record, columns)["output"], record["type"])
                assert scoring.compare(record["ref"], flat, record["type"]) == [], (condition, record["id"])


def test_uncoded_source_has_no_code_and_keeps_the_original_code_as_correct():
    from fhirguard import drift
    for record in step4.load_records("mimic", "uncoded", 20)[0]:
        assert not set(next(iter(record["source"].values()))) & set(drift.CODE_COLS)
        assert record["ref"]["code"] in [c for _, c in record["ref"]["equivalent"]]


def test_map_is_exact_on_full_tables_and_without_column_names():
    """Same columns, same order: position i in the named layout is c<i> in the headerless one."""
    from importlib import import_module
    from fhirguard import schema_map, scoring
    from fhirguard.fields import extract
    layouts = import_module("scripts.04c_map_layouts")
    for dataset in ("synthea", "mimic"):
        for record in step4.load_records(dataset, "known", 20)[0]:
            named = list(schema_map.flatten(layouts.layout(record, "original names", 3)))
            blank = layouts.layout(record, "no names", 3)
            columns = {t: f"c{named.index(t) + 1}" for t in schema_map.TARGETS[dataset, record["type"]][1]}
            flat = extract(schema_map.generate(blank, columns)["output"], record["type"])
            assert scoring.compare(record["ref"], flat, record["type"]) == [], record["id"]


def test_hybrid_repairs_only_the_flagged_records(monkeypatch, tmp_path):
    from fhirguard import convert
    records, train = step4.load_records("synthea", "known", 12)
    first = {r["id"]: {"id": r["id"], "output": mapper.convert(r["source"]), "raw": "", "seconds": 0, "tokens_in": 0, "tokens_out": 0}
             for r in records}
    broken = records[0]["id"]
    good = first[broken]["output"]
    bad = json.loads(json.dumps(good))
    (bad.get("subject") or bad["patient"])["reference"] = "Patient/999"
    first[broken]["output"] = bad
    asked = []

    def fake_retry(record, setup, model, train, previous, problems):
        asked.append((record["id"], setup))
        assert "Patient/999" in previous["raw"] and problems
        return {"output": good, "raw": "fixed", "seconds": 1, "tokens_in": 1, "tokens_out": 1}
    monkeypatch.setattr(convert, "retry", fake_retry)
    monkeypatch.setattr(step4, "validate", lambda outputs: [[] for _ in outputs])
    done = step4.repair_records(records, train, first, "pilot")
    assert asked == [(broken, "B4")] and done[broken]["output"] == good


def test_table_level_check_finds_and_repairs_a_wrong_column_map(monkeypatch):
    """A map that loses the encounter gives valid FHIR. The table check sees it, and the corrected map is kept."""
    from fhirguard import llm, schema_map
    records, train = step4.load_records("mimic", "known", 20)
    labs = [r for r in records if r["type"] == "lab"]
    right = {t: t for t in schema_map.TARGETS["mimic", "lab"][1]}
    assert schema_map.check(labs, right, train)[0] <= 0.1 * len(labs)
    bad, findings = schema_map.check(labs, {**right, "hadm_id": None}, train)
    assert bad > 0.5 * len(labs) and any(f.startswith("encounter: missing in this whole table") for f in findings)

    def fake_chat(model, messages, **options):
        assert "encounter: missing" in messages[-1]["content"]
        return {"text": json.dumps(right), "seconds": 1, "tokens_in": 1, "tokens_out": 1}
    monkeypatch.setattr(llm, "chat", fake_chat)
    best, _, rounds = schema_map.repair("pilot", labs[:5], labs, {**right, "hadm_id": None}, train)
    assert best == right and rounds >= 1


def test_missing_encounter_is_left_out():
    for dataset, column in (("mimic", "hadm_id"), ("synthea", "ENCOUNTER")):
        for record in step4.load_records(dataset, "known", 12)[0]:
            table, row = next(iter(record["source"].items()))
            assert "encounter" not in mapper.convert({table: {**row, column: ""}} if column in row else record["source"])


def test_search_repairs_swapped_and_lost_columns_without_an_llm():
    from fhirguard import schema_map
    records, train = step4.load_records("mimic", "known", 20)
    labs = [r for r in records if r["type"] == "lab"]
    right = {t: t for t in schema_map.TARGETS["mimic", "lab"][1]}
    for wrong in ({"subject_id": "hadm_id", "hadm_id": "subject_id"}, {"hadm_id": None}, {"hadm_id": "itemid"}):
        assert schema_map.search(labs, {**right, **wrong}, train)[0] == right


def test_wrong_name_with_right_code_is_scored_and_flagged():
    from fhirguard import scoring
    from fhirguard.fields import extract
    from fhirguard.layers import run_layers
    for dataset in ("synthea", "mimic"):
        for record in step4.load_records(dataset, "known", 30)[0]:
            output = mapper.convert(record["source"])
            assert scoring.compare(record["ref"], extract(output, record["type"]), record["type"]) == []
            assert not [p for p in run_layers(record, output, [])["problems"] if p.startswith("name")]
        record = next(r for r in step4.load_records(dataset, "known")[0] if r["type"] == "medication" and len(r["ref"]["text"]) > 8)
        output = mapper.convert(record["source"])
        output["medicationCodeableConcept"]["text"] = "XQZ100T"
        assert [e["rule"] for e in scoring.compare(record["ref"], extract(output, "medication"), "medication")] == ["wrong_name"]
        assert any(p.startswith("name") for p in run_layers(record, output, [])["problems"])
