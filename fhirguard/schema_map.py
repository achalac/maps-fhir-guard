"""Baseline MAP: the LLM maps the COLUMNS once per source layout, then fixed rules convert every record.

This follows published LLM-to-FHIR mapping work, which maps schema elements and not single records.
It is cheap and is the strongest alternative to record-by-record conversion.
"""
import json
import re

from collections import Counter
from itertools import combinations

from . import llm, mapper, retrieval
from .common import CONFIG
from .fields import NO_ALLERGY_TEXT, extract
from .layers import REVIEW_ONLY, SITE_ZONE, _source_date, lost_fields, run_layers

# Meaning of each column that the rule-based mapper needs, per dataset and record type.
TARGETS = {
    ("synthea", "medication"): ("medications", {"PATIENT": "patient identifier", "ENCOUNTER": "encounter identifier",
        "START": "start date and time", "CODE": "drug code", "DESCRIPTION": "drug name", "DOSE": "dose value", "DOSE_UNIT": "dose unit"}),
    ("synthea", "lab"): ("observations", {"PATIENT": "patient identifier", "ENCOUNTER": "encounter identifier",
        "DATE": "date and time", "CODE": "test code", "DESCRIPTION": "test name", "VALUE": "result value", "UNITS": "result unit"}),
    ("synthea", "allergy"): ("allergies", {"PATIENT": "patient identifier", "START": "date recorded", "CODE": "allergy code",
        "SYSTEM": "name of the code system", "DESCRIPTION": "allergy name"}),
    ("mimic", "medication"): ("prescriptions", {"subject_id": "patient identifier", "hadm_id": "hospital admission identifier",
        "starttime": "start date and time", "drug": "drug name", "ndc": "national drug code (NDC)",
        "formulary_drug_cd": "local formulary code", "dose_val_rx": "dose value", "dose_unit_rx": "dose unit"}),
    ("mimic", "lab"): ("labevents", {"subject_id": "patient identifier", "hadm_id": "hospital admission identifier",
        "charttime": "date and time", "itemid": "laboratory item code", "label": "test name", "valuenum": "result value",
        "valueuom": "result unit"}),
}
CODE, NAME = ("CODE", "ndc", "itemid"), ("DESCRIPTION", "drug", "label")
SEARCH_ROWS = 30           # records used while searching; the result is always checked again on the whole table
VALUE_UNIT = (("DOSE", "DOSE_UNIT"), ("VALUE", "UNITS"), ("dose_val_rx", "dose_unit_rx"), ("valuenum", "valueuom"))


def flatten(record):
    return {col: v for row in record["source"].values() for col, v in row.items()}


def ask(model, examples, previous=None, findings=()):
    """One LLM call: which source column holds each target field? Returns ({target: column or None}, usage).

    With a previous map the model is asked to correct it: given the findings of the checks, or (control) just told to look again.
    """
    fields = TARGETS[examples[0]["dataset"], examples[0]["type"]][1]
    prompt = ("Map the columns of a clinical source table to target fields.\n\nTarget fields:\n"
              + "\n".join(f"- {k}: {v}" for k, v in fields.items())
              + "\n\nExample source rows:\n" + "\n".join(json.dumps(flatten(r), ensure_ascii=False) for r in examples)
              + "\n\nReturn only a JSON object with every target field as key and the source column name as value. "
                "Use null when no column holds the field. One column may hold two fields, e.g. a value with its unit.")
    # The answer is restricted to the target fields and the real column names, so a chatty model cannot fail on format alone.
    column = {"enum": [*dict.fromkeys(c for r in examples for c in flatten(r)), None]}
    schema = {"type": "object", "properties": {k: column for k in fields}, "required": list(fields), "additionalProperties": False}
    messages = [{"role": "user", "content": prompt}]
    if previous is not None:
        hint = ("Records converted with this map failed these checks:\n- " + "\n- ".join(findings)
                + "\nAt least one column is wrong or missing." if findings else "Check this map again against the example rows.")
        messages += [{"role": "assistant", "content": json.dumps(previous)},
                     {"role": "user", "content": hint + " Return the full corrected JSON object."}]
    reply = llm.chat(model, messages,
                     response_format={"type": "json_schema", "json_schema": {"name": "column_map", "schema": schema}})
    return llm.parse_json(reply["text"]) or {}, reply


def convert(record, column_map):
    """Read the mapped columns, normalise them with rules and run the rule-based mapper."""
    table, fields = TARGETS[record["dataset"], record["type"]]
    row, zone = flatten(record), SITE_ZONE[record["dataset"]]
    new = {f: str(row.get(column_map.get(f)) or "").strip() if isinstance(column_map.get(f), str) else "" for f in fields}
    code, name = next(c for c in CODE if c in new), next(c for c in NAME if c in new)
    if column_map.get(code) == column_map.get(name):
        new[code] = ""                                               # a name is not a code
    for value, unit in VALUE_UNIT:
        if value in new and (m := re.fullmatch(r"(-?[\d.,]+) (\S.*)", new[value])):
            new[value], new[unit] = m[1], m[2]                       # value and unit share one cell
    for col in ("START", "DATE", "starttime", "charttime"):
        if col in new and (found := _source_date(new[col], zone)):
            moment, has_time = found
            new[col] = (moment.replace(tzinfo=None) if zone.key != "UTC" else moment).isoformat() if has_time else moment.date().isoformat()
    if record["type"] == "allergy" and NO_ALLERGY_TEXT.search(new[name]):
        new["CODE"], new["SYSTEM"] = "716186003", "SNOMED-CT"
    looked_up = None
    if not new.get("formulary_drug_cd") and new[code] in ("", "0") and new[name]:
        looked_up = retrieval.candidates(record, 1, new[name])[0]               # no code in the source: best dictionary match
        if "SYSTEM" in new:
            new["SYSTEM"] = "SNOMED-CT" if "snomed" in looked_up["system"] else "RxNorm"
    resource = mapper.convert({table: new})
    if looked_up:
        (resource.get("medicationCodeableConcept") or resource["code"])["coding"] = [
            {k: looked_up[k] for k in ("system", "code", "display")}]
    return resource


def generate(record, column_map):
    try:
        return {"output": convert(record, column_map), "raw": ""}
    except (KeyError, ValueError) as e:
        return {"output": None, "raw": f"mapping failed: {e!r}"}


def check(records, column_map, train):
    """Convert a whole table with one map. Returns (records with a contradiction, findings as text), without any labels."""
    outputs = [generate(r, column_map)["output"] for r in records]
    flats = [extract(o, r["type"]) if o else None for r, o in zip(records, outputs)]
    lost, kinds, example, bad = lost_fields(records, flats, train), Counter(), {}, 0
    for record, output, flat in zip(records, outputs, flats):
        found = run_layers(record, output, [] if flat else ["record: could not be converted"], lost=lost)["problems"]
        found = [p for p in found if not p.endswith(REVIEW_ONLY)]
        bad += bool(found)
        for p in found:
            kind = re.sub(r"'[^']*'|\S*\d\S*", "#", p)                # same finding with another value counts as the same kind
            kinds[kind] += 1
            example.setdefault(kind, p)
    return bad, [f"{example[k]} ({n} of {len(records)} records)" for k, n in kinds.most_common(6)]


def repair(model, examples, records, column_map, train):
    """Ask for a corrected map while the checks fail on more than 1% of the table. Keeps the map with the fewest failures."""
    best, (bad, findings) = column_map, check(records, column_map, train)
    rounds, cost = 0, {"seconds": 0.0, "tokens_in": 0, "tokens_out": 0}
    last = best
    while bad > 0.01 * len(records) and rounds < CONFIG["conversion"]["max_retries"]:
        last, usage = ask(model, examples, last, findings)
        rounds += 1
        for k in cost:
            cost[k] += usage[k]
        now, found = check(records, last, train)
        findings = found or findings
        if now < bad:
            best, bad = last, now
    return best, cost, rounds


def count_findings(records, column_map, train):
    """Total number of contradictions for one map. A record that cannot be converted counts as all fields wrong."""
    outputs = [generate(r, column_map)["output"] for r in records]
    flats = [extract(o, r["type"]) if o else None for r, o in zip(records, outputs)]
    lost, total = lost_fields(records, flats, train), 0
    for record, output, flat in zip(records, outputs, flats):
        if not flat:
            total += len(column_map)
            continue
        total += sum(not p.endswith(REVIEW_ONLY) for p in run_layers(record, output, [], lost=lost)["problems"])
    return total


def search(records, column_map, train):
    """Repair a map without an LLM: take the single change (new column, or two fields swapped) that removes most findings, repeat.

    Returns (map, ties). Ties are columns that satisfy the checks equally well but change the output, as {field: [columns]}.
    The checks cannot decide between them, so a person has to.
    """
    fields = TARGETS[records[0]["dataset"], records[0]["type"]][1]
    best = {f: column_map.get(f) for f in fields}
    sample = records[::max(1, len(records) // SEARCH_ROWS)]
    columns = [*flatten(sample[0]), None]
    single = lambda m: [{**m, f: c} for f in fields for c in columns if c != m[f]]
    swaps = lambda m: [{**m, f: m[g], g: m[f]} for f, g in combinations(fields, 2) if m[f] != m[g]]
    low = count_findings(sample, best, train)
    if check(records, best, train)[0] > 0.01 * len(records):
        while low:
            score, i, change = min((count_findings(sample, m, train), i, m) for i, m in enumerate(single(best) + swaps(best)))
            if score >= low:
                break
            low, best = score, change
    ties, now = {}, [generate(r, best)["output"] for r in sample]
    for change in single(best):
        field = next(f for f in fields if change[f] != best[f])
        if change[field] and [generate(r, change)["output"] for r in sample] != now and count_findings(sample, change, train) <= low:
            ties.setdefault(field, []).append(change[field])
    return best, ties
