"""Build source-row / reference-FHIR pairs from MIMIC-IV demo and MIMIC-IV demo on FHIR.

Joins use the official identifiers: labevent_id and pharmacy_id.
"""
import pandas as pd

from .common import ROOT, read_jsonl
from .fields import extract

SRC = ROOT / "data/raw/mimic_demo/hosp"
FHIR = ROOT / "data/raw/mimic_fhir_demo/fhir"
NDC = "http://hl7.org/fhir/sid/ndc"
LOINC = "http://loinc.org"


def _csv(name):
    return pd.read_csv(SRC / f"{name}.csv.gz", dtype=str, keep_default_na=False)


def raw_rows():
    """Complete original rows with every column: {"medication": {pharmacy_id: row}, "lab": {labevent_id: row}}."""
    labs = _csv("labevents").merge(_csv("d_labitems"), on="itemid", how="left")
    return {"medication": {r["pharmacy_id"]: r for r in _csv("prescriptions").to_dict("records")},
            "lab": {r["labevent_id"]: r for r in labs.to_dict("records")}}


def add_all_columns(sample):
    """Attach the full original row to MIMIC records, for the "wide" and "headerless" conditions."""
    raw = raw_rows()
    for r in sample:
        if r["dataset"] == "mimic":
            r["all_columns"] = raw[r["type"]][r["id"].split("-")[-1]]


def _identifier(resource, suffix):
    for i in resource.get("identifier", []):
        if i["system"].endswith(suffix):
            return i["value"]


def build():
    """Return (pairs, patient context, match report)."""
    patient_id = {r["id"]: _identifier(r, "identifier/patient") for r in read_jsonl(FHIR / "MimicPatient.ndjson.gz")}
    encounter_id = {r["id"]: _identifier(r, "encounter-hosp") for r in read_jsonl(FHIR / "MimicEncounter.ndjson.gz")}
    medication = {r["id"]: r for r in read_jsonl(FHIR / "MimicMedication.ndjson.gz")}
    pairs, report = [], {}

    def add(rtype, key, table, source, resource, equivalent):
        ref = extract(resource, rtype)
        ref["patient"] = patient_id[ref["patient"]]
        ref["encounter"] = encounter_id.get(ref["encounter"])
        ref["equivalent"] = ref.pop("codings") + equivalent
        if rtype == "medication":
            ref["frequency"] = None
        pairs.append({"id": f"mimic-{rtype}-{key}", "dataset": "mimic", "cohort": "demo", "type": rtype,
                      "patient": ref["patient"], "source": {table: source}, "ref": ref, "ref_fhir": resource})

    # --- prescriptions with exactly one row per pharmacy_id (drug mixtures are excluded)
    rx = _csv("prescriptions")
    single = rx[~rx.duplicated("pharmacy_id", keep=False)]
    by_id = {_identifier(r, "medication-request-phid"): r
             for r in read_jsonl(FHIR / "MimicMedicationRequest.ndjson.gz")}
    cols = ["subject_id", "hadm_id", "starttime", "drug", "ndc", "formulary_drug_cd", "prod_strength",
            "dose_val_rx", "dose_unit_rx", "route"]
    matched = kept = 0
    dropped = {"no_single_source_dose_or_start": 0, "no_source_code": 0, "reference_lacks_start_or_dose": 0}
    for row in single.to_dict("records"):
        resource = by_id.get(row["pharmacy_id"])
        med = medication.get(resource.get("medicationReference", {}).get("reference", "/").split("/")[-1]) if resource else None
        if med is None:
            continue
        matched += 1
        # Dose ranges ("1-2") and rows without a dose or start time have no single reference value.
        if not row["starttime"] or pd.isna(pd.to_numeric(row["dose_val_rx"].replace(",", ""), errors="coerce")):
            dropped["no_single_source_dose_or_start"] += 1
            continue
        if row["ndc"] in ("", "0") and not row["formulary_drug_cd"]:
            dropped["no_source_code"] += 1
            continue
        # Without a validity period the reference holds only the order-entry time, not the start time.
        ref = extract(resource, "medication")
        if "start" not in resource.get("dispenseRequest", {}).get("validityPeriod", {}) or ref["value"] is None:
            dropped["reference_lacks_start_or_dose"] += 1
            continue
        kept += 1
        resource = {k: v for k, v in resource.items() if k != "medicationReference"}
        resource["medicationCodeableConcept"] = {**med["code"], "text": row["drug"]}
        ids = [[i["system"], i["value"]] for i in med["identifier"]]
        ids += [[NDC, i["value"]] for i in med["identifier"] if i["system"].endswith("medication-ndc")]
        add("medication", row["pharmacy_id"], "prescriptions", {c: row[c] for c in cols}, resource, ids)
    report["medication"] = {"source_rows": len(rx), "single_drug_orders": len(single),
                            "matched": matched, "kept": kept, **dropped}

    # --- numeric laboratory events
    labs = _csv("labevents").merge(_csv("d_labitems")[["itemid", "label", "fluid"]], on="itemid", how="left")
    loinc = pd.read_csv(ROOT / "data/raw/mimic_loinc_map/d_labitems_to_loinc.csv", dtype=str, keep_default_na=False)
    loinc_col = "omop_concept_code"
    loinc = {r.iloc[0]: r[loinc_col] for _, r in loinc.iterrows() if r[loinc_col]}
    by_id = {_identifier(r, "observation-labevents"): r
             for r in read_jsonl(FHIR / "MimicObservationLabevents.ndjson.gz")}
    cols = ["subject_id", "hadm_id", "charttime", "itemid", "label", "fluid", "valuenum", "valueuom",
            "ref_range_lower", "ref_range_upper"]
    numeric = labs[labs.valuenum != ""]
    matched = kept = 0
    for row in numeric.to_dict("records"):
        resource = by_id.get(row["labevent_id"])
        if resource is None:
            continue
        matched += 1
        if "value" not in resource.get("valueQuantity", {}) or "comparator" in resource["valueQuantity"]:
            continue
        kept += 1
        code = loinc.get(row["itemid"])
        add("lab", row["labevent_id"], "labevents", {c: row[c] for c in cols}, resource,
            [[LOINC, code]] if code else [])
    report["lab"] = {"source_rows": len(labs), "numeric": len(numeric), "matched": matched, "kept": kept}

    # --- patient context
    dx, adm = _csv("diagnoses_icd"), _csv("admissions")
    context = []
    for pid in patient_id.values():
        mine, codes = rx[rx.subject_id == pid], dx[dx.subject_id == pid].icd_code
        context.append({"patient": pid, "dataset": "mimic", "cohort": "demo",
                        "medications": sorted(set(mine.drug)), "allergies": [],
                        "diabetes": bool(codes.str.match(r"250|E11").any()), "n_conditions": len(codes),
                        "n_encounters": int((adm.subject_id == pid).sum()), "n_medications": len(mine)})
    return pairs, context, report
