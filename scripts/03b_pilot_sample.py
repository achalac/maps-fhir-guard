"""Step 3b. Draw a separate PILOT sample for development runs: python scripts/03b_pilot_sample.py

Only patients from the study's TRAIN split are used and no study record is reused, so nothing is
learned about the calibration or test patients. These patients get their own train/calibration/test split.
Use it with the environment variable FG_SAMPLE=pilot. Results then go to results/pilot.
"""
import hashlib
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import pairs_mimic
from fhirguard.common import CONFIG, PROCESSED, read_jsonl, write_jsonl

step3 = import_module("scripts.03_validate_data")


def main():
    pairs = [p for f in sorted(PROCESSED.glob("pairs_*.jsonl.gz")) for p in read_jsonl(f)]
    print("dictionary codes:", step3.build_terminology(pairs))
    used = {r["id"] for r in read_jsonl(PROCESSED / "sample.jsonl.gz")}
    pool = [p for p in pairs if p["split"] == "train" and p["id"] not in used]
    sample = step3.draw_sample(pool, CONFIG["pilot_sampling"])
    for dataset in ("synthea", "mimic"):              # exact patient shares, because MIMIC has few patients
        patients = sorted({r["patient"] for r in sample if r["dataset"] == dataset},
                          key=lambda p: hashlib.sha256(f"pilot:{p}".encode()).hexdigest())
        a, b = round(0.2 * len(patients)), round(0.6 * len(patients))
        split = {p: "train" if i < a else "calibration" if i < b else "test" for i, p in enumerate(patients)}
        for r in sample:
            if r["dataset"] == dataset:
                r["split"] = split[r["patient"]]
        print(dataset, {s: (sum(r["split"] == s and r["dataset"] == dataset for r in sample),
                            sum(v == s for v in split.values())) for s in ("train", "calibration", "test")}, "(records, patients)")
    pairs_mimic.add_all_columns(sample)
    write_jsonl(PROCESSED / "pilot.jsonl.gz", sample)


if __name__ == "__main__":
    main()
