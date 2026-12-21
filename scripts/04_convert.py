"""Step 4. Run one conversion setup on one dataset and one schema condition.

Examples
  python scripts/04_convert.py --setup B1 --dataset synthea --condition known
  python scripts/04_convert.py --setup B4 --dataset mimic --condition drifted --model pilot --limit 60
  python scripts/04_convert.py --setup INJECT --dataset synthea        (simulated errors, no LLM)

Results are appended to results/runs/<run>.jsonl, so an interrupted run continues where it stopped.
B5 and GUARD start from the saved B4 run, B3R from the saved B3 run. B3R and B5 retry records that fail the
HL7 validator; GUARD (FHIR-Guard repair) also retries records that fail layers 2 and 3.
MAP asks the LLM for a column map once, then converts with rules.
MAPR checks that map on the whole table and repairs the map. HYBRID then lets the LLM repair the records that still fail.
MAPS repairs the MAP column map by a search that the checks guide, without another LLM call.
MAGNETO takes the map of the Magneto matcher instead of the LLM's, MAPS-MAGNETO repairs that map with the same search.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import convert, drift, inject, schema_map
from fhirguard.common import CONFIG, PROCESSED, RESULTS, SAMPLE, append_jsonl, read_jsonl, write_jsonl
from fhirguard.fields import extract
from fhirguard.layers import REVIEW_ONLY, lost_fields, run_layers
from fhirguard.validator import validate

FIRST_RUN = {"B3R": "B3", "B5": "B4", "GUARD": "B4", "HYBRID": "MAPR", "MAPS": "MAP"}      # setup whose output the feedback loop repairs
NO_LLM = ("B1", "INJECT", "MAGNETO", "MAPS-MAGNETO")
MAP_EXAMPLES = 5


def load_records(dataset, condition, limit=None, split=None):
    """Study records for one dataset in one condition, balanced over record types when limited."""
    records = [r for r in read_jsonl(PROCESSED / f"{SAMPLE}.jsonl.gz") if r["dataset"] == dataset]
    train = [r for r in records if r["split"] == "train"]
    if split:
        records = [r for r in records if r["split"] == split]
    if limit:
        test = [r for r in records if r["split"] == "test"]
        types = sorted({r["type"] for r in test})
        records = [r for t in types for r in [x for x in test if x["type"] == t][:limit // len(types)]]
    return [drift.apply(r, condition) for r in records], train


def parallel(function, items, label):
    """Apply a function with several requests in flight, yielding results in order as they finish."""
    with ThreadPoolExecutor(CONFIG["conversion"]["workers"]) as pool:
        yield from tqdm(pool.map(function, items), total=len(items), desc=label)


def run_name(dataset, condition, setup, model):
    return "_".join([dataset, condition, setup] + ([model] if setup not in NO_LLM else []))


def problems_found(setup, records, outputs):
    """Failed checks per record: HL7 validator for B3R and B5, validator plus layers 2 and 3 for GUARD."""
    errors = validate(outputs)
    if setup != "GUARD":
        return errors
    return [run_layers(r, o, e)["problems"] for r, o, e in zip(records, outputs, errors)]


def feedback_loop(setup, records, train, first, model):
    """Retry only the records with failed checks, up to max_retries rounds. No reference is used."""
    current = {r["id"]: {**first[r["id"]], "retries": 0} for r in records}
    todo = records
    for _ in range(CONFIG["conversion"]["max_retries"]):
        problems = problems_found(setup, todo, [current[r["id"]]["output"] for r in todo])
        failed = [(r, p) for r, p in zip(todo, problems) if p]
        retry = lambda job: convert.retry(job[0], FIRST_RUN[setup], model, train, current[job[0]["id"]], job[1])
        replies = list(parallel(retry, failed, f"{setup} retry"))
        for (record, _), new in zip(failed, replies):
            old = current[record["id"]]
            for k in ("seconds", "tokens_in", "tokens_out"):
                new[k] += old[k]
            current[record["id"]] = {**old, **new, "retries": old["retries"] + 1}
        todo = [r for r, _ in failed]
        if not todo:
            break
    return current


def repair_records(records, train, first, model):
    """HYBRID: the LLM rewrites only records that contradict their source, and a rewrite is kept only if it fails fewer checks."""
    flats = [extract(first[r["id"]]["output"], r["type"]) if first[r["id"]]["output"] else None for r in records]
    lost = lost_fields(records, flats, train)

    def problems(batch, outputs):
        found = [run_layers(r, o, e, lost=lost)["problems"] for r, o, e in zip(batch, outputs, validate(outputs))]
        return [[p for p in f if not p.endswith(REVIEW_ONLY)] for f in found]
    current = {r["id"]: {**first[r["id"]], "retries": 0, "raw": json.dumps(first[r["id"]]["output"], ensure_ascii=False)} for r in records}
    jobs = [(r, p) for r, p in zip(records, problems(records, [current[r["id"]]["output"] for r in records])) if p]
    for _ in range(CONFIG["conversion"]["max_retries"]):
        if not jobs:
            break
        replies = list(parallel(lambda j: convert.retry(j[0], "B4", model, train, current[j[0]["id"]], j[1]), jobs, "HYBRID repair"))
        after, left = problems([r for r, _ in jobs], [x["output"] for x in replies]), []
        for (record, before), new, now in zip(jobs, replies, after):
            old = current[record["id"]]
            cost = {k: old[k] + new[k] for k in ("seconds", "tokens_in", "tokens_out")}
            better = len(now) < len(before)
            current[record["id"]] = {**old, **(new if better else {}), **cost, "retries": old["retries"] + 1}
            if now if better else before:
                left.append((record, now if better else before))
        jobs = left
    return current


def map_once(records, train, condition, model, repair=False):
    """MAP baseline: one column map per record type, from training rows in the same layout.

    MAPR also checks the map on the whole table (no labels) and asks for a corrected map when the checks fail.
    """
    results = {}
    for rtype in sorted({r["type"] for r in records}):
        group = [r for r in records if r["type"] == rtype]
        shown = [drift.apply(r, condition) for r in train if r["type"] == rtype][:MAP_EXAMPLES]
        columns, usage = schema_map.ask(model, shown)
        rounds = 0
        if repair:
            columns, extra, rounds = schema_map.repair(model, shown, group, columns, train)
            usage = {k: usage[k] + extra[k] for k in extra}
        print(rtype, rounds, columns)
        share = {k: usage[k] / len(group) for k in ("seconds", "tokens_in", "tokens_out")}
        results.update({r["id"]: {**schema_map.generate(r, columns), **share, "column_map": columns, "map_rounds": rounds} for r in group})
    return [{"id": r["id"], **results[r["id"]]} for r in records]


def map_searched(records, train, first):
    """MAPS: the saved MAP column map, repaired by check-guided search. No further LLM call."""
    results = {}
    for rtype in sorted({r["type"] for r in records}):
        group = [r for r in records if r["type"] == rtype]
        columns, ties = schema_map.search(group, first[group[0]["id"]]["column_map"], train)
        print(rtype, columns, "undecided:", ties)
        results.update({r["id"]: {**first[r["id"]], **schema_map.generate(r, columns), "column_map": columns, "ties": ties} for r in group})
    return results


def map_matched(records, train, dataset, condition, repair):
    """The column map of the Magneto matcher (04d_matchers.py --records), as it is or repaired by our search. No LLM."""
    maps = {m["type"]: m["column_map"] for m in read_jsonl(RESULTS / "matchers/records.jsonl") if (m["dataset"], m["condition"]) == (dataset, condition)}
    results = {}
    for rtype in sorted({r["type"] for r in records}):
        group, columns, ties, start = [r for r in records if r["type"] == rtype], maps[rtype], {}, time.time()
        if repair:
            columns, ties = schema_map.search(group, columns, train)
        made = {r["id"]: schema_map.generate(r, columns) for r in group}
        share = {"seconds": (time.time() - start) / len(group), "tokens_in": 0, "tokens_out": 0}
        results.update({i: {"id": i, **m, **share, "column_map": columns, "ties": ties} for i, m in made.items()})
    return [results[r["id"]] for r in records]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", required=True, choices=["B1", "MAP", "MAPR", "MAPS", "B2", "B3", "B3R", "B4", "B5", "GUARD", "HYBRID", "INJECT", *NO_LLM[2:]])
    p.add_argument("--dataset", required=True, choices=["synthea", "mimic"])
    p.add_argument("--condition", default="known", choices=list(drift.CONDITIONS))
    p.add_argument("--model", default="pilot", choices=list(CONFIG["models"]))
    p.add_argument("--split", choices=["train", "calibration", "test"], help="baselines only need the test split")
    p.add_argument("--limit", type=int, help="use only this many test records")
    p.add_argument("--samples", type=int, default=0, help="extra samples per record for Layer 4")
    args = p.parse_args()

    records, train = load_records(args.dataset, args.condition, args.limit, args.split)
    name = run_name(args.dataset, args.condition, args.setup, args.model)
    path = RESULTS / "runs" / f"{name}.jsonl"
    info = {"run": name, "setup": args.setup, "condition": args.condition,
            "model": CONFIG["models"][args.model]["name"] if args.setup not in NO_LLM else "none"}

    if args.setup in ("MAP", "MAPR"):
        write_jsonl(path, [{**r, **info} for r in map_once(records, train, args.condition, args.model, args.setup == "MAPR")])
        return

    if args.setup in NO_LLM[2:]:
        write_jsonl(path, [{**r, **info} for r in map_matched(records, train, args.dataset, args.condition, args.setup == "MAPS-MAGNETO")])
        return

    if args.setup in FIRST_RUN:
        first = {r["id"]: r for r in read_jsonl(RESULTS / "runs" / f"{name.replace(f'_{args.setup}_', f'_{FIRST_RUN[args.setup]}_')}.jsonl")}
        records = [r for r in records if r["id"] in first]
        done = (repair_records(records, train, first, args.model) if args.setup == "HYBRID"
                else map_searched(records, train, first) if args.setup == "MAPS"
                else feedback_loop(args.setup, records, train, first, args.model))
        write_jsonl(path, [{**v, **info} for v in done.values()])
        return

    finished = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    if args.setup == "INJECT" and args.condition != "known":
        raise SystemExit("INJECT uses the rule-based mapper, which only supports the known schema")

    def one(record):
        if args.setup == "INJECT":
            return inject.generate(record)
        result = convert.generate(record, args.setup, args.model, train)
        result["samples"] = [convert.generate(record, args.setup, args.model, train,
                                              CONFIG["conversion"]["sample_temperature"], seed=s + 1)["output"]
                             for s in range(args.samples)]
        return result

    todo = [r for r in records if r["id"] not in finished]
    for record, result in zip(todo, parallel(one, todo, name)):
        append_jsonl(path, {"id": record["id"], **info, **result,
                            "time": datetime.now(timezone.utc).isoformat(timespec="seconds")})


if __name__ == "__main__":
    main()
