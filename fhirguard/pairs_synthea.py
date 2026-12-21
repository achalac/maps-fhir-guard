"""Build source-row / reference-FHIR pairs from one Synthea export folder."""
import csv
import json
import re
from collections import Counter

from .fields import extract

RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
SNOMED = "http://snomed.info/sct"
UCUM = "http://unitsofmeasure.org"
DIABETES_CODES = {"44054006"}          # SNOMED CT: type 2 diabetes mellitus

# A single plain strength such as "Lisinopril 10 MG Oral Tablet" (not "5 MG/ML", not combinations).
STRENGTH = re.compile(r"(\d+(?:\.\d+)?) (MG|MCG|UNT|MEQ)\b(?!/)")


def _csv(folder, name):
    with open(folder / "csv" / f"{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _ndjson(folder, name):
    path = folder / "fhir" / f"{name}.ndjson"
    return [json.loads(x) for x in open(path, encoding="utf-8")] if path.exists() else []


def parse_strength(text):
    """Dose per unit from an RxNorm name. Below 1 mg it is written in mcg, as prescribers do."""
    found = STRENGTH.findall(text)
    if len(found) != 1 or " / " in text:
        return None
    value, unit = float(found[0][0]), found[0][1].lower()
    if unit == "mg" and value < 1:
        value, unit = value * 1000, "mcg"
    return f"{value:.6g}", {"unt": "unit", "meq": "mEq"}.get(unit, unit)


def at_source_precision(exact, shown):
    """Reference lab value as printed in the CSV, which rounds to one decimal.

    Returns None when the CSV is not a rounding of the FHIR value or rounds it away to zero.
    """
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    value = float(shown)
    agrees = abs(value - float(exact)) <= 0.5 * 10 ** -decimals + 1e-9
    return value if agrees and (value != 0 or float(exact) == 0) else None


def _unique(rows, key):
    """Index rows by key and drop keys that occur more than once."""
    counts = Counter(map(key, rows))
    return {key(r): r for r in rows if counts[key(r)] == 1}


def build(folder, cohort):
    """Return (pairs, patient context, match report)."""
    pairs, report = [], {}

    def add(rtype, key, table, source, resource):
        ref = extract(resource, rtype)
        ref["equivalent"] = ref.pop("codings")
        if rtype == "medication":
            ref["frequency"] = None    # not present in the CSV, so a model cannot know it
        pairs.append({"id": f"synthea-{cohort}-{rtype}-{resource['id']}", "dataset": "synthea",
                      "cohort": cohort, "type": rtype, "patient": ref["patient"],
                      "source": {table: source}, "ref": ref, "ref_fhir": resource})

    # --- medications: join on patient, encounter, code and start time
    meds = {m["id"]: m["code"] for m in _ndjson(folder, "Medication")}
    resources = _ndjson(folder, "MedicationRequest")
    for r in resources:
        if "medicationReference" in r:
            ref_id = r.pop("medicationReference")["reference"].split("/")[-1].split(":")[-1]
            r["medicationCodeableConcept"] = meds.get(ref_id, {})
    rows = _csv(folder, "medications")
    time = lambda t: str(t)[:19]
    by_key = _unique(resources, lambda r: (
        r["subject"]["reference"].split("/")[-1], r["encounter"]["reference"].split("/")[-1],
        (r["medicationCodeableConcept"].get("coding") or [{}])[0].get("code"), time(r["authoredOn"])))
    row_key = lambda r: (r["PATIENT"], r["ENCOUNTER"], r["CODE"], time(r["START"]))
    matched = with_dose = 0
    for key, row in _unique(rows, row_key).items():
        resource = by_key.get(key)
        if resource is None:
            continue
        matched += 1
        strength = parse_strength(row["DESCRIPTION"])
        if strength is None:
            continue
        with_dose += 1
        value, unit = strength
        ucum = {"mcg": "ug", "unit": "[IU]", "mEq": "meq"}.get(unit, unit)
        # Synthea has no dose column. The strength in the RxNorm name is made explicit on both sides.
        resource["dosageInstruction"] = [{"doseAndRate": [{"doseQuantity": {
            "value": float(value), "unit": unit, "system": UCUM, "code": ucum}}]}]
        source = {k: row[k] for k in ("PATIENT", "ENCOUNTER", "START", "CODE", "DESCRIPTION")}
        add("medication", key, "medications", {**source, "DOSE": value, "DOSE_UNIT": unit}, resource)
    report["medication"] = {"source_rows": len(rows), "matched": matched, "kept_with_dose": with_dose}

    # --- numeric laboratory observations
    resources = [r for r in _ndjson(folder, "Observation")
                 if r["category"][0]["coding"][0]["code"] == "laboratory" and "valueQuantity" in r]
    by_key = _unique(resources, lambda r: (
        r["subject"]["reference"].split("/")[-1], r["encounter"]["reference"].split("/")[-1],
        r["code"]["coding"][0]["code"], time(r["effectiveDateTime"])))
    rows = [r for r in _csv(folder, "observations") if r["CATEGORY"] == "laboratory" and r["TYPE"] == "numeric"]
    row_key = lambda r: (r["PATIENT"], r["ENCOUNTER"], r["CODE"], time(r["DATE"]))
    matched = kept = 0
    for key, row in _unique(rows, row_key).items():
        if key in by_key:
            matched += 1
            quantity = by_key[key]["valueQuantity"]
            value = at_source_precision(quantity["value"], row["VALUE"])
            if value is None:
                continue
            kept += 1
            quantity["value"] = value
            source = {k: row[k] for k in ("PATIENT", "ENCOUNTER", "DATE", "CODE", "DESCRIPTION", "VALUE", "UNITS")}
            add("lab", key, "observations", source, by_key[key])
    report["lab"] = {"source_rows": len(rows), "matched": matched, "kept_at_csv_precision": kept}

    # --- allergies, plus an explicit "No known allergy" row for patients without any
    resources = _ndjson(folder, "AllergyIntolerance")
    by_key = _unique(resources, lambda r: (r["patient"]["reference"].split("/")[-1], r["code"]["coding"][0]["code"]))
    rows = _csv(folder, "allergies")
    matched = 0
    for key, row in _unique(rows, lambda r: (r["PATIENT"], r["CODE"])).items():
        if key in by_key:
            matched += 1
            by_key[key]["recordedDate"] = by_key[key]["recordedDate"][:10]     # the CSV has the date only
            add("allergy", key, "allergies",
                {k: row[k] for k in ("PATIENT", "START", "CODE", "SYSTEM", "DESCRIPTION", "CATEGORY")}, by_key[key])
    allergic = {r["PATIENT"] for r in rows}
    first_visit = {}
    for e in _csv(folder, "encounters"):
        first_visit[e["PATIENT"]] = min(first_visit.get(e["PATIENT"], "9999"), e["START"])
    patients = _csv(folder, "patients")
    none_known = 0
    for p in patients:
        if p["Id"] in allergic or p["Id"] not in first_visit:
            continue
        none_known += 1
        day = first_visit[p["Id"]][:10]
        base = "http://terminology.hl7.org/CodeSystem/allergyintolerance-"
        resource = {"resourceType": "AllergyIntolerance", "id": f"nka-{p['Id']}",
                    "clinicalStatus": {"coding": [{"system": base + "clinical", "code": "active"}]},
                    "verificationStatus": {"coding": [{"system": base + "verification", "code": "confirmed"}]},
                    "code": {"coding": [{"system": SNOMED, "code": "716186003", "display": "No known allergy"}],
                             "text": "No known allergy"},
                    "patient": {"reference": f"Patient/{p['Id']}"}, "recordedDate": day}
        add("allergy", p["Id"], "allergies", {"PATIENT": p["Id"], "START": day, "CODE": "716186003", "SYSTEM": "SNOMED-CT",
                                              "DESCRIPTION": "No known allergy", "CATEGORY": ""}, resource)
    report["allergy"] = {"source_rows": len(rows), "matched": matched, "no_known_allergy_added": none_known}

    # --- patient context used by the decision checks and the complexity analysis
    context = {p["Id"]: {"patient": p["Id"], "dataset": "synthea", "cohort": cohort, "medications": [],
                         "allergies": [], "diabetes": False, "n_conditions": 0, "n_encounters": 0}
               for p in patients}
    for r in _csv(folder, "medications"):
        context[r["PATIENT"]]["medications"].append(r["DESCRIPTION"])
    for r in _csv(folder, "allergies"):
        context[r["PATIENT"]]["allergies"].append(r["DESCRIPTION"])
    for r in _csv(folder, "conditions"):
        context[r["PATIENT"]]["n_conditions"] += 1
        context[r["PATIENT"]]["diabetes"] |= r["CODE"] in DIABETES_CODES
    for r in _csv(folder, "encounters"):
        context[r["PATIENT"]]["n_encounters"] += 1
    for c in context.values():
        c["n_medications"] = len(c["medications"])
        c["medications"] = sorted(set(c["medications"]))
    return pairs, list(context.values()), report
