"""Baseline B1: hand-written mapper for the KNOWN source schemas.

It reads fixed column names, so it fails on drifted schemas by design.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

from .pairs_mimic import NDC
from .pairs_synthea import RXNORM, SNOMED, UCUM

LOINC = "http://loinc.org"
ALLERGY_SYSTEM = {"SNOMED-CT": SNOMED, "RxNorm": RXNORM}
MIMIC_LAB = "http://mimic.mit.edu/fhir/mimic/CodeSystem/mimic-d-labitems"
EASTERN = ZoneInfo("America/New_York")     # MIMIC times are local to Boston


def _local(t):
    return datetime.fromisoformat(t).replace(tzinfo=EASTERN).isoformat()


def _number(x):
    return float(str(x).replace(",", ""))


def _quantity(value, unit):
    q = {"value": _number(value)}
    return {**q, "unit": unit, "system": UCUM, "code": unit} if unit.strip() else q


def _concept(system, code, text):
    return {"coding": [{"system": system, "code": code, "display": text}], "text": text}


def _drop_empty(resource):
    return {k: v for k, v in resource.items() if v is not None}


def _encounter(i):
    return {"reference": f"Encounter/{i}"} if i else None


def convert(source):
    """source = {table name: row}. Raises KeyError when the schema is not known."""
    if "medications" in source:
        r = source["medications"]
        return _drop_empty({"resourceType": "MedicationRequest", "status": "active", "intent": "order",
                "subject": {"reference": f"Patient/{r['PATIENT']}"}, "encounter": _encounter(r["ENCOUNTER"]),
                "medicationCodeableConcept": _concept(RXNORM, r["CODE"], r["DESCRIPTION"]), "authoredOn": r["START"],
                "dosageInstruction": [{"doseAndRate": [{"doseQuantity": _quantity(r["DOSE"], r["DOSE_UNIT"])}]}]})
    if "observations" in source:
        r = source["observations"]
        return _drop_empty({"resourceType": "Observation", "status": "final",
                "subject": {"reference": f"Patient/{r['PATIENT']}"}, "encounter": _encounter(r["ENCOUNTER"]),
                "code": _concept(LOINC, r["CODE"], r["DESCRIPTION"]), "effectiveDateTime": r["DATE"],
                "valueQuantity": _quantity(r["VALUE"], r["UNITS"])})
    if "allergies" in source:
        r = source["allergies"]
        return {"resourceType": "AllergyIntolerance", "patient": {"reference": f"Patient/{r['PATIENT']}"},
                "clinicalStatus": {"coding": [{"code": "active", "system":
                    "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical"}]},
                "code": _concept(ALLERGY_SYSTEM[r["SYSTEM"]], r["CODE"], r["DESCRIPTION"]), "recordedDate": r["START"]}
    if "prescriptions" in source:
        r = source["prescriptions"]
        has_ndc = r["ndc"] not in ("", "0")
        concept = _concept(NDC, r["ndc"], r["drug"]) if has_ndc else _concept(
            "http://mimic.mit.edu/fhir/mimic/CodeSystem/mimic-medication-formulary-drug-cd",
            r["formulary_drug_cd"], r["drug"])
        return _drop_empty({"resourceType": "MedicationRequest", "status": "active", "intent": "order",
                "subject": {"reference": f"Patient/{r['subject_id']}"}, "encounter": _encounter(r["hadm_id"]),
                "medicationCodeableConcept": concept, "authoredOn": _local(r["starttime"]),
                "dosageInstruction": [{"doseAndRate": [{"doseQuantity": _quantity(r["dose_val_rx"], r["dose_unit_rx"])}]}]})
    r = source["labevents"]
    return _drop_empty({"resourceType": "Observation", "status": "final",
            "subject": {"reference": f"Patient/{r['subject_id']}"}, "encounter": _encounter(r["hadm_id"]),
            "code": _concept(MIMIC_LAB, r["itemid"], r["label"]), "effectiveDateTime": _local(r["charttime"]),
            "valueQuantity": _quantity(r["valuenum"], r["valueuom"])})
