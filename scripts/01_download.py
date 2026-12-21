"""Step 1. Download the MIMIC-IV demo tables, the MIMIC-IV FHIR demo and the Java tools.

Only files used by the study are fetched. Every PhysioNet file is checked
against the SHA-256 list published with the dataset.
"""
import hashlib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PHYSIONET = "https://physionet.org/files"

DATASETS = {
    "mimic_demo": (f"{PHYSIONET}/mimic-iv-demo/2.2", [
        "hosp/patients.csv.gz", "hosp/admissions.csv.gz", "hosp/prescriptions.csv.gz",
        "hosp/pharmacy.csv.gz", "hosp/poe.csv.gz", "hosp/labevents.csv.gz",
        "hosp/d_labitems.csv.gz", "hosp/diagnoses_icd.csv.gz", "hosp/d_icd_diagnoses.csv.gz",
    ]),
    "mimic_fhir_demo": (f"{PHYSIONET}/mimic-iv-fhir-demo/2.1.0", [
        "fhir/MimicPatient.ndjson.gz", "fhir/MimicEncounter.ndjson.gz",
        "fhir/MimicCondition.ndjson.gz", "fhir/MimicMedication.ndjson.gz",
        "fhir/MimicMedicationMix.ndjson.gz", "fhir/MimicMedicationRequest.ndjson.gz",
        "fhir/MimicObservationLabevents.ndjson.gz",
    ]),
    "mimic_omop": (f"{PHYSIONET}/mimic-iv-demo-omop/0.9", [      # external source table, step 4g
        "1_omop_data_csv/person.csv", "1_omop_data_csv/visit_occurrence.csv", "1_omop_data_csv/measurement.csv",
    ]),
}

TOOLS = {
    "tools/synthea/synthea-with-dependencies.jar":
        "https://github.com/synthetichealth/synthea/releases/download/v4.0.0/synthea-with-dependencies.jar",
    "tools/validator/validator_cli.jar":
        "https://github.com/hapifhir/org.hl7.fhir.core/releases/download/7.0.10/validator_cli.jar",
}


def download(url, path, attempts=8):
    """Download to a .part file, resuming after a dropped connection."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):
        done = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                if r.status_code == 416:      # nothing left to fetch
                    break
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            break
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError):
            if attempt == attempts - 1:
                raise
    part.replace(path)


# Published lab code map (MIT-LCP mimic-code), used for code equivalence.
LOINC_MAP = ("data/raw/mimic_loinc_map/d_labitems_to_loinc.csv",
             "https://raw.githubusercontent.com/MIT-LCP/mimic-code/main/mimic-iv/mapping/d_labitems_to_loinc.csv")


def main():
    for name, (base, files) in DATASETS.items():
        folder = ROOT / "data/raw" / name
        download(f"{base}/SHA256SUMS.txt", folder / "SHA256SUMS.txt")
        lines = (folder / "SHA256SUMS.txt").read_text().splitlines()
        expected = {line.split()[1]: line.split()[0] for line in lines if line.strip()}
        for rel in files:
            download(f"{base}/{rel}", folder / rel)
            actual = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
            if actual != expected[rel]:
                raise SystemExit(f"Checksum mismatch: {name}/{rel}")
            print(f"ok  {name}/{rel}")
    for rel, url in [LOINC_MAP, *TOOLS.items()]:
        download(url, ROOT / rel)
        print(f"ok  {rel}")


if __name__ == "__main__":
    main()
