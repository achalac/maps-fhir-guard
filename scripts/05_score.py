"""Step 5. Validate and score every run: silent errors, severity and decision flips (RQ1, RQ2).

Output: results/scored/<run>.jsonl, and for the test patients results/table_gap.csv, results/table_errors.csv
"""
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import decisions, scoring
from fhirguard.common import PROCESSED, RESULTS, read_jsonl, write_jsonl
from fhirguard.fields import extract
from fhirguard.stats import bootstrap_ci
from fhirguard.validator import validate

load_records = import_module("scripts.04_convert").load_records


def score_run(path, contexts):
    """One scored row per record. A silent error is a wrong record that passes the validator."""
    runs = read_jsonl(path)
    records, _ = load_records(runs[0]["id"].split("-")[0], runs[0]["condition"])
    records = {r["id"]: r for r in records}
    rows = []
    for run, errors in zip(runs, validate([r["output"] for r in runs])):
        record = records[run["id"]]
        flat = extract(run["output"], record["type"])
        valid = not errors and flat is not None
        wrong = scoring.compare(record["ref"], flat, record["type"]) if valid else []
        rows.append({
            "id": run["id"], "run": run["run"], "setup": run["setup"], "condition": run["condition"], "model": run["model"],
            "dataset": record["dataset"], "type": record["type"], "patient": record["patient"], "split": record["split"],
            "valid": valid, "validator_errors": errors, "errors": wrong, "severity": scoring.worst_severity(wrong),
            "loss": scoring.loss(wrong), "silent_error": bool(wrong), "correct": valid and not wrong,
            "flips": decisions.flips(record, flat, contexts[record["patient"]]) if valid else [],
            "seconds": run["seconds"], "tokens_in": run["tokens_in"], "tokens_out": run["tokens_out"],
            "retries": run.get("retries", 0), "planted": run.get("planted")})
    return rows


def ci(values, patients):
    m, lo, hi = bootstrap_ci(values, patients)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def summarise(df):
    ok = df[df.valid]
    flipped = df.assign(f=df.flips.map(bool)).groupby("patient").f.any()
    return {"n": len(df), "patients": df.patient.nunique(), "valid": ci(df.valid, df.patient),
            "correct": ci(df.correct, df.patient), "gap": ci(df.silent_error, df.patient),
            "silent_per_1000_valid": round(1000 * ok.silent_error.mean(), 1) if len(ok) else None,
            "severe_per_1000_valid": round(1000 * (ok.severity == "severe").mean(), 1) if len(ok) else None,
            "patients_with_flip": ci(flipped, flipped.index), "seconds_per_record": round(df.seconds.mean(), 2),
            "tokens_out": round(df.tokens_out.mean())}


def main():
    contexts = {c["patient"]: c for c in read_jsonl(PROCESSED / "patients.jsonl.gz")}
    gap, errors = [], []
    for path in sorted((RESULTS / "runs").glob("*.jsonl")):
        scored = RESULTS / "scored" / path.name
        if not scored.exists() or scored.stat().st_mtime < path.stat().st_mtime:
            write_jsonl(scored, score_run(path, contexts))
        df = pd.DataFrame(read_jsonl(scored))
        df = df[df.split == "test"]                    # the other splits only serve the risk control
        gap.append({"run": path.stem, **summarise(df)})
        counts = Counter((r.type, e["type"], e["field"], e["severity"]) for r in df.itertuples() for e in r.errors)
        errors += [{"run": path.stem, "resource": k[0], "error": k[1], "field": k[2], "severity": k[3], "count": v}
                   for k, v in counts.most_common()]
    pd.DataFrame(gap).to_csv(RESULTS / "table_gap.csv", index=False)
    pd.DataFrame(errors).to_csv(RESULTS / "table_errors.csv", index=False)
    print(pd.DataFrame(gap).to_string(index=False))


if __name__ == "__main__":
    main()
