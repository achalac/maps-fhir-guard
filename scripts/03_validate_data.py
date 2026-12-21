"""Step 3. Build the site dictionary and the study sample, then check the data.

Output (data/processed): terminology.csv, plausible_ranges.csv, sample.jsonl.gz, data_report.md
and results/hand_check.csv (50 random pairs for the weekly manual check).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import mapper, scoring, pairs_mimic
from fhirguard.common import CONFIG, PROCESSED, RESULTS, read_jsonl, write_jsonl
from fhirguard.fields import extract
from fhirguard.pairs_mimic import NDC, SRC
from fhirguard.validator import validate

VALIDATOR_SAMPLE = 300


def build_terminology(pairs):
    """Codes available at the site. Stands in for full LOINC / RxNorm / SNOMED CT releases."""
    rows = {(p["type"], s, c, p["ref"]["text"]) for p in pairs for s, c in p["ref"]["equivalent"]
            if c and c != "0" and not s.endswith("medication-name")}
    items = pd.read_csv(SRC / "d_labitems.csv.gz", dtype=str, keep_default_na=False)
    rows |= {("lab", mapper.MIMIC_LAB, r.itemid, r.label) for r in items.itertuples()}
    drugs = pd.read_csv(SRC / "prescriptions.csv.gz", dtype=str, keep_default_na=False)
    rows |= {("medication", NDC, r.ndc, r.drug) for r in drugs.itertuples() if r.ndc not in ("", "0")}
    table = pd.DataFrame(sorted(rows), columns=["type", "system", "code", "display"])
    # A LOINC code used by both sites keeps the Synthea name, which is the full LOINC name.
    full_names = {p["ref"]["text"] for p in pairs if p["dataset"] == "synthea"}
    table = table.sort_values("display", key=lambda d: ~d.isin(full_names), kind="stable")
    table = table.drop_duplicates(["type", "system", "code"]).sort_values(["type", "system", "code"])
    specimen = {r.itemid: f"{r.fluid}, {r.category}" for r in items.itertuples()}
    table["detail"] = [specimen[r.code] if r.system == mapper.MIMIC_LAB else "" for r in table.itertuples()]
    table.to_csv(PROCESSED / "terminology.csv", index=False)
    return len(table)


def build_ranges(pairs):
    """Wide plausible range per code, from training-split SOURCE values."""
    columns = {"medications": ("DOSE", "DOSE_UNIT", "CODE"), "observations": ("VALUE", "UNITS", "CODE"),
               "prescriptions": ("dose_val_rx", "dose_unit_rx", "ndc"), "labevents": ("valuenum", "valueuom", "itemid")}
    values = defaultdict(list)
    for p in pairs:
        table, row = next(iter(p["source"].items()))
        if p["split"] != "train" or table not in columns:
            continue
        value, unit, code = (row[c] for c in columns[table])
        number, parsed = scoring.parse_number(value), scoring.parse_unit(unit)
        if number is not None and parsed and code not in ("", "0"):
            values[(code, parsed[0])].append(number * parsed[1])
    rows = []
    for (code, dimension), v in sorted(values.items()):
        low, high = pd.Series(v).quantile([0.01, 0.99])
        rows.append((code, dimension, low / 3 if low > 0 else low * 3, high * 3 if high > 0 else 0, len(v)))
    pd.DataFrame(rows, columns=["code", "dimension", "low", "high", "n"]).to_csv(
        PROCESSED / "plausible_ranges.csv", index=False)
    return len(rows)


def draw_sample(pairs, sizes_by_dataset=None):
    """Round-robin over patients, so that no patient dominates the sample."""
    rng, sample = random.Random(CONFIG["seed"]), []
    for dataset, sizes in (sizes_by_dataset or {d: CONFIG["sampling"][d] for d in ("synthea", "mimic")}).items():
        for rtype, size in sizes.items():
            by_patient = defaultdict(list)
            for p in pairs:
                if p["dataset"] == dataset and p["type"] == rtype:
                    by_patient[p["patient"]].append(p)
            ranked = []
            for records in by_patient.values():
                rng.shuffle(records)
                ranked += [(i, rng.random(), r) for i, r in enumerate(records)]
            ranked.sort(key=lambda x: x[:2])
            sample += [r for _, _, r in ranked[:size]]
    for p in sample:
        row = p["source"].get("labevents")
        if row:
            p["range"] = [scoring.parse_number(row["ref_range_lower"]), scoring.parse_number(row["ref_range_upper"]),
                          row["valueuom"]]
    return sample


def main():
    report_match = json.loads((PROCESSED / "match_report.json").read_text())
    pairs = [p for f in sorted(PROCESSED.glob("pairs_*.jsonl.gz")) for p in read_jsonl(f)]
    lines = ["# Data validation report", "", "## Source rows matched to reference FHIR", "",
             "| Batch | Type | Counts |", "|---|---|---|"]
    for batch, types in report_match.items():
        lines += [f"| {batch} | {t} | " + ", ".join(f"{k} {v:,}" for k, v in c.items()) + " |" for t, c in types.items()]

    # 1. Integrity
    ids = Counter(p["id"] for p in pairs)
    splits = defaultdict(set)
    for p in pairs:
        splits[p["patient"]].add(p["split"])
    duplicates, leaks = sum(v > 1 for v in ids.values()), sum(len(s) > 1 for s in splits.values())
    lines += ["", "## Integrity", "", f"- Pairs: {len(pairs):,}, patients: {len(splits):,}",
              f"- Duplicate pair ids: {duplicates}", f"- Patients in more than one split: {leaks}"]

    # 2. Dictionary, ranges, sample
    lines += [f"- Dictionary codes: {build_terminology(pairs):,}", f"- Codes with a plausible range: {build_ranges(pairs):,}"]
    sample = draw_sample(pairs)
    pairs_mimic.add_all_columns(sample)
    write_jsonl(PROCESSED / "sample.jsonl.gz", sample)

    # 3. The rule-based mapper must reproduce the reference. Disagreement = pairing bug or reference quirk.
    lines += ["", "## Rule-based mapper vs reference (all pairs)", "", "| Dataset | Type | n | Exact match | Mismatches |", "|---|---|---|---|---|"]
    groups, examples = defaultdict(list), {}
    for p in pairs:
        errors = scoring.compare(p["ref"], extract(mapper.convert(p["source"]), p["type"]), p["type"])
        groups[p["dataset"], p["type"]].append(errors)
        for e in errors:
            examples.setdefault((p["dataset"], p["type"], e["field"], e["rule"]), (p["id"], e["ref"], e["gen"]))
    for (dataset, rtype), errs in sorted(groups.items()):
        kinds = Counter(f"{e['field']}:{e['rule']}" for errors in errs for e in errors)
        lines.append(f"| {dataset} | {rtype} | {len(errs):,} | {sum(not e for e in errs) / len(errs):.2%} | "
                     + (", ".join(f"{k} {v}" for k, v in kinds.most_common()) or "none") + " |")
    lines += ["", "Example mismatches:", ""]
    lines += [f"- {k}: {v}" for k, v in examples.items()] or ["- none"]

    # 4. Official validator
    lines += ["", "## HL7 validator pass rate (errors only, offline terminology)", "", "| Dataset | Resource | n | Pass |", "|---|---|---|---|"]
    rng = random.Random(CONFIG["seed"])
    for dataset in ("synthea", "mimic"):
        sub = rng.sample([p for p in sample if p["dataset"] == dataset], VALIDATOR_SAMPLE)
        results = validate([mapper.convert(p["source"]) for p in sub])
        lines.append(f"| {dataset} | rule-based mapper output | {len(sub)} | {sum(not r for r in results) / len(sub):.1%} |")
        lines += [f"|  | - {m[:140].replace('|', '/')} | {c} |  |" for m, c in Counter(m for r in results for m in r).most_common(4)]

    # 5. Sample sizes
    lines += ["", "## Study sample", "", "| Dataset | Type | Split | Records | Patients |", "|---|---|---|---|---|"]
    table = pd.DataFrame([{k: p[k] for k in ("dataset", "type", "split", "patient")} for p in sample])
    for key, g in table.groupby(["dataset", "type", "split"]):
        lines.append(f"| {' | '.join(key)} | {len(g)} | {g.patient.nunique()} |")
    (PROCESSED / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    check = rng.sample(sample, 50)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame([{"id": p["id"], "source": json.dumps(p["source"], ensure_ascii=False),
                   "reference": json.dumps({k: v for k, v in p["ref"].items() if k != "equivalent"}, ensure_ascii=False),
                   "reference_correct_yes_no": "", "checked_by": ""} for p in check]).to_csv(
        RESULTS / "hand_check.csv", index=False, encoding="utf-8-sig")
    print("\n".join(lines))
    if duplicates or leaks:
        raise SystemExit("Integrity check failed")


if __name__ == "__main__":
    main()
