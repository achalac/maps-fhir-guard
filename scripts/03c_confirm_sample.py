"""Step 3c. The sample of the confirmation study: python scripts/03c_confirm_sample.py

Same training patients as the study. The test patients are the study's CALIBRATION patients. No column map was ever
tested on them: they only served the risk control of GUARD. Use it with FG_SAMPLE=confirm, results go to results/confirm.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard.common import PROCESSED, read_jsonl, write_jsonl

new = {"train": "train", "calibration": "test"}
rows = [{**r, "split": new[r["split"]]} for r in read_jsonl(PROCESSED / "sample.jsonl.gz") if r["split"] in new]
write_jsonl(PROCESSED / "confirm.jsonl.gz", rows)
print(Counter((r["dataset"], r["type"], r["split"]) for r in rows))
print({d: len({r["patient"] for r in rows if r["dataset"] == d and r["split"] == "test"}) for d in ("mimic", "synthea")}, "test patients")
