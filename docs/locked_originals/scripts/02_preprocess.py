"""Step 2. Generate Synthea cohorts and build source-to-FHIR pairs for both datasets.

Output (data/processed):
  pairs_<dataset>_<cohort>.jsonl.gz   one record = source row + reference FHIR + flat reference
  patients.jsonl.gz                   patient context for decision checks
  encounters.jsonl.gz                 which patient each encounter belongs to, as an admission system would know it
  match_report.json                   how many source rows were matched and kept
"""
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import pairs_mimic, pairs_synthea
from fhirguard.common import CONFIG, PROCESSED, ROOT, patient_split, read_jsonl, run_java, write_jsonl

LABS_PER_PATIENT = 12       # keeps files small; every HbA1c is always kept
HBA1C = "4548-4"


def run_synthea(folder, patients, seed, state):
    cfg = CONFIG["synthea"]
    run_java([
        "-Duser.timezone=UTC",      # FHIR times follow the JVM zone, CSV is always UTC
        "-jar", str(ROOT / "tools/synthea/synthea-with-dependencies.jar"),
        "-s", str(seed), "-cs", str(seed), "-p", str(patients), "-r", cfg["end_date"], "-e", cfg["end_date"],
        f"--exporter.baseDirectory={folder.as_posix()}/",
        f"--exporter.years_of_history={cfg['years_of_history']}",
        "--exporter.csv.export=true", "--exporter.fhir.bulk_data=true",
        "--exporter.hospital.fhir.export=false", "--exporter.practitioner.fhir.export=false",
        "--exporter.csv.included_files=patients.csv,encounters.csv,medications.csv,observations.csv,allergies.csv,conditions.csv",
        "--exporter.fhir.included_resources=Patient,MedicationRequest,Medication,Observation,AllergyIntolerance",
        state,
    ], check=True, stdout=subprocess.DEVNULL)


def thin_labs(pairs):
    rng, by_patient, keep = random.Random(CONFIG["seed"]), defaultdict(list), []
    for p in pairs:
        if p["type"] == "lab" and p["ref"]["code"] != HBA1C:
            by_patient[p["patient"]].append(p)
        else:
            keep.append(p)
    for labs in by_patient.values():
        keep += rng.sample(labs, min(LABS_PER_PATIENT, len(labs)))
    return keep


def save(name, pairs):
    for p in pairs:
        p["split"] = patient_split(p["patient"])
    write_jsonl(PROCESSED / f"pairs_{name}.jsonl.gz", pairs)


def encounter_index():
    """{encounter: patient} from source tables only: MIMIC admissions, and the Synthea source rows (their raw tables are deleted)."""
    index = dict(pairs_mimic._csv("admissions")[["hadm_id", "subject_id"]].itertuples(index=False))
    for f in sorted(PROCESSED.glob("pairs_synthea_*.jsonl.gz")):
        for p in read_jsonl(f):
            row = next(iter(p["source"].values()))
            if row.get("ENCOUNTER"):
                index[row["ENCOUNTER"]] = row["PATIENT"]
    return [{"encounter": e, "patient": p} for e, p in index.items()]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    report_path = PROCESSED / "match_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    if "mimic" not in report:
        pairs, context, report["mimic"] = pairs_mimic.build()
        save("mimic", pairs)
        write_jsonl(PROCESSED / "context_mimic.jsonl.gz", context)
        report_path.write_text(json.dumps(report, indent=2))
        print("mimic", report["mimic"], flush=True)

    size = CONFIG["synthea"]["batch_size"]
    for cohort, cfg in CONFIG["synthea"]["cohorts"].items():
        for b in range(-(-cfg["patients"] // size)):
            name = f"synthea_{cohort}{b}"
            if name in report:
                continue
            folder = ROOT / "data/raw/synthea" / name
            shutil.rmtree(folder, ignore_errors=True)
            run_synthea(folder, min(size, cfg["patients"] - b * size), cfg["seed"] * 100 + b, cfg["state"])
            pairs, context, report[name] = pairs_synthea.build(folder, cohort)
            save(name, thin_labs(pairs))
            write_jsonl(PROCESSED / f"context_{name}.jsonl.gz", context)
            shutil.rmtree(folder)
            report_path.write_text(json.dumps(report, indent=2))
            print(name, report[name], flush=True)

    contexts = [c for f in sorted(PROCESSED.glob("context_*.jsonl.gz")) for c in read_jsonl(f)]
    write_jsonl(PROCESSED / "patients.jsonl.gz", contexts)
    write_jsonl(PROCESSED / "encounters.jsonl.gz", encounter_index())


if __name__ == "__main__":
    main()
