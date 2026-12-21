"""Verification layers 2 to 4. They never see the reference, only the source and the output."""
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from .common import PROCESSED, cached, read_jsonl
from .fields import NO_ALLERGY_CODES, NO_ALLERGY_TEXT, extract
from .retrieval import same_concept, terminology, words
from .scoring import _ratio, is_known_unit, norm_code, parse_number, parse_unit

SITE_ZONE = {"synthea": ZoneInfo("UTC"), "mimic": ZoneInfo("America/New_York")}
DATE_FORMATS = ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y")
_ranges = _codes = _patients = _encounters = None
# Plausibility warnings mean "look at this", not "this contradicts the source", so they never trigger a rewrite.
REVIEW_ONLY = ("is outside the plausible range", "is unusual for this code")


def _load():
    """Plausible range and usual unit dimension per code, learned from TRAINING source rows only."""
    global _ranges, _codes, _patients, _encounters
    if _ranges is None:
        table = pd.read_csv(PROCESSED / "plausible_ranges.csv", dtype={"code": str})
        _ranges = {}
        for r in table.itertuples():
            _ranges.setdefault(norm_code(r.code), []).append((r.dimension, r.low, r.high))
        _codes, _patients = {}, {c["patient"] for c in read_jsonl(PROCESSED / "patients.jsonl.gz")}
        _encounters = {e["encounter"]: e["patient"] for e in read_jsonl(PROCESSED / "encounters.jsonl.gz")}
        for rtype, rows in terminology().items():
            for system, code, display, display_words in rows:
                _codes.setdefault(norm_code(code), []).append((system, display, display_words, rtype))


# ---------- Layer 2: terminology and plausibility ----------
def layer2(record, flat):
    _load()
    problems = []
    source_words = words(" ".join(str(v) for t in record["source"].values() for v in t.values()))
    if flat["code"] is None:
        problems.append("code: no coded value")
    # A hospital knows its own patients and admissions. The "perturbed" condition uses invented identifiers on purpose.
    if record.get("condition") != "perturbed":
        patient, encounter = flat["patient"], flat.get("encounter")
        if patient is not None and patient not in _patients:
            problems.append(f"patient: {patient} is not in the patient index")
        if encounter is not None and encounter not in _encounters:
            problems.append(f"encounter: {encounter} is not in the encounter index")
        elif encounter is not None and patient in _patients and _encounters[encounter] != patient:
            problems.append(f"encounter: {encounter} belongs to another patient")
    no_allergy_stated = any(NO_ALLERGY_TEXT.search(str(v)) for t in record["source"].values() for v in t.values())
    for system, code in flat["codings"]:
        if record["type"] == "allergy" and code in NO_ALLERGY_CODES and no_allergy_stated:
            continue                                                      # "NKA" shares no word with the code's name
        known = _codes.get(norm_code(code))
        if known is None:
            problems.append(f"code: {code} is not in the terminology")
        elif system not in [k[0] for k in known]:
            problems.append(f"code: {code} does not belong to system {system}")
        elif all(k[2] and not k[2] & source_words for k in known):      # very short names cannot be compared
            problems.append(f"code: {code} means '{known[0][1]}', which does not match the source text")
        elif flat["text"] and not same_concept(flat["text"], [k[1] for k in known]):
            problems.append(f"name: '{flat['text']}' is not the name of code {code}")
    if record["type"] == "allergy":
        return problems
    for unit in {flat["unit"], flat["unit_text"]} - {None, ""}:
        if not is_known_unit(unit):
            problems.append(f"unit: '{unit}' is not a recognised unit")
    value, unit = parse_number(flat["value"]), parse_unit(flat["unit"])
    ranges = _ranges.get(norm_code(flat["code"]), [])
    if value is not None and unit and ranges:
        same = [r for r in ranges if r[0] == unit[0]]
        if not same:
            problems.append(f"unit: '{flat['unit']}' is unusual for this code")
        elif not any(low <= value * unit[1] <= high for _, low, high in same):
            problems.append(f"value: {flat['value']} {flat['unit']} is outside the plausible range for this code")
    return problems


# ---------- Layer 3: rule-based round trip to the source values ----------
@cached
def _source_date(text, zone):
    text = str(text).strip()
    naive = text.removesuffix(" UTC")
    try:
        d = datetime.fromisoformat(naive)
    except ValueError:
        for fmt in DATE_FORMATS:
            try:
                d = datetime.strptime(naive, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    has_time = len(naive) > 11
    return (d if d.tzinfo else d.replace(tzinfo=zone)), has_time


def source_atoms(record, stated_units=()):
    """Schema-independent view of the source: ids/codes, dates, and numbers with their units.

    A cell counts as a unit if the unit table knows it or the output states exactly the same text.
    """
    is_unit = lambda text: is_known_unit(text) or text in stated_units
    zone = SITE_ZONE[record["dataset"]]
    atoms = {"cells": set(), "dates": [], "numbers": [], "units": []}
    for table in record["source"].values():
        for cell in table.values():
            cell = str(cell).strip()
            if not cell:
                continue
            atoms["cells"].add(cell)
            date = _source_date(cell, zone) if re.search(r"\d{4}", cell) and "-" in cell and len(cell) < 30 else None
            if date:
                atoms["dates"].append(date)
            elif is_unit(cell):
                atoms["units"].append(cell)
            elif m := re.fullmatch(r"([\d.,]+) (\S.*)", cell):
                if is_unit(m[2]):
                    atoms["numbers"].append(parse_number(m[1]))
                    atoms["units"].append(m[2])
            elif parse_number(cell) is not None:
                atoms["numbers"].append(parse_number(cell))
    atoms["codes"] = {norm_code(c) for c in atoms["cells"]}
    return atoms


def layer3(record, flat):
    _load()
    atoms, problems = source_atoms(record, {flat.get("unit"), flat.get("unit_text")}), []
    # If the source row carries a known code of this type, the output must carry the same one.
    source_codes = {c for c in atoms["codes"] if record["type"] in [k[3] for k in _codes.get(c, [])]}
    if source_codes and not {norm_code(c) for _, c in flat["codings"]} <= source_codes:
        problems.append("code: differs from the code in the source")
    for field in ("patient", "encounter"):
        if flat.get(field) is not None and flat[field] not in atoms["cells"]:
            problems.append(f"{field}: {flat[field]} is not in the source")
    if flat["patient"] is None:
        problems.append("patient: missing")
    elif flat["patient"] == flat.get("encounter"):
        problems.append("patient: same identifier as the encounter")

    if not flat["dates"] and atoms["dates"]:
        problems.append("date: missing, but the source has a date")
    for stated in flat["dates"]:
        made = _source_date(str(stated).replace("Z", "+00:00"), SITE_ZONE[record["dataset"]])
        if not made or not any(made[0] == d if made[1] and has_time else made[0].date() == d.date()
                               for d, has_time in atoms["dates"]):
            problems.append(f"date: {stated} does not match the source date and time")

    if record["type"] == "allergy":
        denied = bool(atoms["cells"] & NO_ALLERGY_CODES) or any(map(NO_ALLERGY_TEXT.search, atoms["cells"]))
        if denied != flat["negated"]:
            problems.append("negation: presence or absence of the allergy differs from the source")
        return problems

    value, unit = parse_number(flat["value"]), parse_unit(flat["unit"])
    if value is None:
        problems.append("value: missing or not numeric")
    elif not atoms["units"]:
        if unit:
            problems.append(f"unit: '{flat['unit']}' is not in the source")
        if not any(_ratio(value, n) <= 1.001 for n in atoms["numbers"]):
            problems.append(f"value: {flat['value']} is not in the source")
    elif not unit:
        problems.append("unit: missing, but the source has a unit")
    else:
        for shown in {u for u in (flat["unit"], flat["unit_text"]) if parse_unit(u)}:      # layer 2 already flags a blank unit
            dim, factor = parse_unit(shown)
            same = [parse_unit(u) for u in atoms["units"] if parse_unit(u)[0] == dim]
            if not same:
                problems.append(f"unit: '{shown}' does not match the source unit")
            elif not any(_ratio(value * factor, n * f) <= 1.001 for n in atoms["numbers"] for _, f in same):
                problems.append(f"value: {flat['value']} {shown} does not match the source value and unit")
    if flat.get("frequency") is not None and parse_number(flat["frequency"]) not in atoms["numbers"]:
        problems.append("frequency: not in the source")
    return problems


# ---------- Layer 4: agreement between repeated conversions ----------
COMPARED = {"patient": str, "encounter": str, "code": norm_code, "value": parse_number, "unit": parse_unit,
            "date": lambda d: _source_date(str(d).replace("Z", "+00:00"), None), "negated": bool}


def layer4(flat, others):
    """Share of fields that differ from the other samples, averaged over samples."""
    if not others:
        return 0.0
    shares = []
    for other in others:
        if other is None:
            shares.append(1.0)
            continue
        keys = [k for k in COMPARED if k in flat]
        shares.append(sum(COMPARED[k](flat[k]) != COMPARED[k](other.get(k)) for k in keys) / len(keys))
    return sum(shares) / len(shares)


def lost_fields(records, flats, train):
    """Table-level check without labels: (type, field) pairs that earlier data usually has and this whole batch lacks."""
    lost = set()
    for rtype in {r["type"] for r in records}:
        before = [t["ref"] for t in train if t["type"] == rtype]
        now = [f for r, f in zip(records, flats) if r["type"] == rtype and f]
        for field in ("patient", "encounter", "date", "unit", "value"):
            if not now or not before or field not in before[0]:
                continue
            usual = sum(b[field] is not None for b in before) / len(before)
            if usual >= 0.5 and sum(f.get(field) is not None for f in now) / len(now) < usual / 2:
                lost.add((rtype, field))
    return lost


def run_layers(record, output, validator_errors, sample_outputs=(), lost=()):
    """All layer signals for one converted record."""
    flat = extract(output, record["type"])
    if flat is None or validator_errors:
        return {"blocked": True, "l1": 1, "l2": [], "l3": [], "l4": 0.0,
                "problems": validator_errors or ["Wrong or missing resource type"]}
    l2, l3 = layer2(record, flat), layer3(record, flat)
    l3 += [f"{f}: missing in this whole table, but normally present" for t, f in sorted(lost)
           if t == record["type"] and flat.get(f) is None]
    l4 = layer4(flat, [extract(o, record["type"]) for o in sample_outputs])
    return {"blocked": False, "l1": 0, "l2": l2, "l3": l3, "l4": l4, "problems": l3 + l2}
