"""Self-check of the evaluation code on every study record. Run after step 3 and after any rule change.

A. A CORRECT conversion must score zero errors and zero flips in every condition. False alarms of
   Layers 2 and 3 are reported as rates: they cost review time but do not affect the measured errors.
B. Every planted fault must be found by the scorer with the expected error type.
C. Detection by Layers 2 and 3 is reported per fault (information, not a pass/fail check).
"""
import copy
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import decisions, drift, inject, mapper, scoring
from fhirguard.common import PROCESSED, read_jsonl
from fhirguard.fields import extract
from fhirguard.layers import layer2, layer3

EXPECTED = {"wrong_unit": {"unit"}, "wrong_value": {"value"}, "wrong_code": {"code", "negation"}, "shifted_date": {"date_time"},
            "wrong_patient": {"reference"}, "dropped_unit": {"omission"}, "flipped_negation": {"negation"}}


def main():
    records = read_jsonl(PROCESSED / "sample.jsonl.gz")
    contexts = {c["patient"]: c for c in read_jsonl(PROCESSED / "patients.jsonl.gz")}
    failures, examples = Counter(), {}

    def fail(name, detail):
        failures[name] += 1
        examples.setdefault(name, detail)

    print("A. Correct conversions")
    for condition in drift.CONDITIONS:
        l2_alarms = l3_alarms = 0
        for original in records:
            record = drift.apply(original, condition)
            source = record["source"] if condition in ("perturbed", "missing_unit") else original["source"]
            flat = extract(mapper.convert(source), record["type"])
            errors, l3 = scoring.compare(record["ref"], flat, record["type"]), layer3(record, flat)
            changed = decisions.flips(record, flat, contexts[record["patient"]])
            if errors:
                fail(f"{condition}: scorer", (record["id"], errors))
            l3_alarms += bool(l3)
            if changed:
                fail(f"{condition}: flips", (record["id"], changed, flat, record["ref"]))
            l2_alarms += bool(layer2(record, flat))
        print(f"  {condition:16s} {len(records)} records, false alarms: layer 2 {l2_alarms / len(records):.2%}, "
              f"layer 3 {l3_alarms / len(records):.2%}")

    print("B and C. Planted faults")
    seen, caught = Counter(), defaultdict(Counter)
    for record in records:
        for fault in inject.FAULTS:
            resource = copy.deepcopy(mapper.convert(record["source"]))
            if fault(resource, random.Random(record["id"]), record) is False:
                continue
            name, flat = fault.__name__, extract(resource, record["type"])
            seen[name] += 1
            types = {e["type"] for e in scoring.compare(record["ref"], flat, record["type"])}
            if not types & EXPECTED[name]:
                fail(f"fault {name} not scored", (record["id"], types, flat, record["ref"]))
            l2, l3 = bool(layer2(record, flat)), bool(layer3(record, flat))
            caught[name].update(l2=l2, l3=l3, either=l2 or l3)
    for name, n in seen.items():
        c = caught[name]
        print(f"  {name:17s} n={n:5d}  layer 2 {c['l2'] / n:6.1%}  layer 3 {c['l3'] / n:6.1%}  either {c['either'] / n:6.1%}")

    print("RESULT:", "all checks passed" if not failures else dict(failures))
    for name, detail in examples.items():
        print(" ", name, str(detail)[:700])
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
