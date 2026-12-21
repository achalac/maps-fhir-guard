"""Controlled fault injection: correct FHIR with one known silent error planted.

Used to test the layers and the controller without an LLM. These are simulated
errors and must never be reported as LLM error rates.
"""
import copy
import random
from datetime import datetime, timedelta

from . import mapper, retrieval
from .common import CONFIG

ERROR_RATE = 0.15
WRONG_UNIT = {"mg": "g", "mcg": "mg", "ug": "mg", "g": "mg", "mL": "L", "mg/dL": "g/dL", "g/dL": "mg/dL",
              "mmol/L": "umol/L", "unit": "mL", "UNIT": "mL", "ng/mL": "ug/mL"}


def _quantity(r):
    if r["resourceType"] == "MedicationRequest":
        return r["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"]
    return r.get("valueQuantity")


def wrong_unit(r, rng, rec):
    q = _quantity(r)
    if not q or q.get("unit") not in WRONG_UNIT:
        return False
    q["unit"] = q["code"] = WRONG_UNIT[q["unit"]]


def wrong_value(r, rng, rec):
    q = _quantity(r)
    if not q or not q["value"]:
        return False
    q["value"] = q["value"] * rng.choice([0.1, 0.5, 2, 10])


def wrong_code(r, rng, rec):
    concept = r.get("medicationCodeableConcept") or r["code"]
    system, code, *_ = rng.choice(retrieval.terminology()[rec["type"]])
    if code in [c for _, c in rec["ref"]["equivalent"]]:         # same drug or test, not an error
        return False
    concept["coding"][0].update(system=system, code=code)


def shifted_date(r, rng, rec):
    key = next(k for k in ("authoredOn", "effectiveDateTime", "recordedDate") if k in r)
    r[key] = (datetime.fromisoformat(r[key]) - timedelta(days=1)).isoformat()[:len(r[key])]


def wrong_patient(r, rng, rec):
    ref = r.get("subject") or r["patient"]
    ref["reference"] = ref["reference"][:-1] + ("0" if ref["reference"][-1] != "0" else "1")


def dropped_unit(r, rng, rec):
    q = _quantity(r)
    if not q or "unit" not in q:
        return False
    for k in ("unit", "code", "system"):
        q.pop(k, None)


def flipped_negation(r, rng, rec):
    if r["resourceType"] != "AllergyIntolerance":
        return False
    if rec["ref"]["negated"]:
        r["code"] = {"text": "Allergy"}
    else:
        r["verificationStatus"] = {"coding": [{"code": "refuted", "system":
            "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification"}]}
        r.pop("clinicalStatus", None)


FAULTS = [wrong_unit, wrong_value, wrong_code, shifted_date, wrong_patient, dropped_unit, flipped_negation]


def generate(record):
    """Correct conversion of the known-schema source, with a fault in ERROR_RATE of records."""
    rng = random.Random(f"{CONFIG['seed']}:inject:{record['id']}")
    resource, planted = mapper.convert(record["source"]), None
    if rng.random() < ERROR_RATE:
        for fault in rng.sample(FAULTS, len(FAULTS)):
            attempt = copy.deepcopy(resource)
            if fault(attempt, rng, record) is not False:
                resource, planted = attempt, fault.__name__
                break
    return {"output": resource, "raw": "", "planted": planted, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0}
