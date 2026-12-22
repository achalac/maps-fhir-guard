"""Step 4f. Does MAPS need a dictionary that holds the codes of the test patients?

The study dictionary was built from all records. Here the repair is run again, from the same saved LLM maps, with two smaller ones:

  training patients   codes seen in any record of a training patient, plus the hospital's own laboratory item table
  training sample     only codes seen in the training records of the study sample, for laboratory items too

Scoring always uses the full dictionary, so the yardstick does not change. No LLM is needed.

  python scripts/04f_dictionary.py            writes results/dictionary.jsonl (one line per map, can be stopped and continued)
  python scripts/04f_dictionary.py --score    writes results/table_dictionary.csv
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import layers, mapper, retrieval, schema_map, scoring
from fhirguard.common import PROCESSED, RESULTS, append_jsonl, read_jsonl, write_jsonl
from fhirguard.fields import extract
from fhirguard.pairs_mimic import NDC, SRC

step4, step4c = import_module("scripts.04_convert"), import_module("scripts.04c_map_layouts")
PATH, SMALL, WORKERS = RESULTS / "dictionary.jsonl", PROCESSED / "small_dictionaries.jsonl.gz", 4
CASES = [("mimic", c) for c in ("known", "drifted", "legacy", "wide", "headerless")] + [("synthea", c) for c in ("known", "drifted", "legacy", "headerless")]
_full, _small, _data = None, {}, {}


def small_dictionaries():
    """{name: set of (record type, system, code)}. Built once from the raw data, then read from data/processed."""
    if SMALL.exists():
        return {r["name"]: {tuple(c) for c in r["codes"]} for r in read_jsonl(SMALL)}
    pairs = [p for f in sorted(PROCESSED.glob("pairs_*.jsonl.gz")) for p in read_jsonl(f)]
    sample = read_jsonl(PROCESSED / "sample.jsonl.gz")
    seen = lambda records: {(r["type"], s, c) for r in records if r["split"] == "train" for s, c in r["ref"]["equivalent"]}
    patients = {p["patient"] for p in pairs if p["split"] == "train"}
    drugs = pd.read_csv(SRC / "prescriptions.csv.gz", dtype=str, keep_default_na=False)
    items = {("lab", mapper.MIMIC_LAB, c) for c in pd.read_csv(SRC / "d_labitems.csv.gz", dtype=str).itemid}
    own = {("medication", NDC, c) for c in drugs[drugs.subject_id.isin(patients)].ndc}
    small = {"training patients": seen(pairs) | items | own, "training sample": seen(sample)}
    write_jsonl(SMALL, [{"name": n, "codes": sorted(c)} for n, c in small.items()])
    return small


def use(entries):
    retrieval._terms, layers._codes = entries
    layers._ranges = layers._ranges or {}


def start(small):
    """Every worker loads the data once. The references are built while the full dictionary is in use."""
    global _full
    layers._load()
    _full = (retrieval._terms, layers._codes)
    for name, allowed in small.items():
        terms = {t: [r for r in rows if (t, r[0], r[1]) in allowed] for t, rows in _full[0].items()}
        codes = {c: kept for c, known in _full[1].items() if (kept := [k for k in known if any(
            (k[3], k[0], raw) in allowed for raw in raw_codes().get((k[3], k[0], c), ()))])}
        _small[name] = (terms, codes)


def raw_codes():
    """Codes as written, per (type, system, normalised code)."""
    if "raw" not in _data:
        table = {}
        for t, rows in _full[0].items():
            for system, code, *_ in rows:
                table.setdefault((t, system, scoring.norm_code(code)), set()).add(code)
        _data["raw"] = table
    return _data["raw"]


def records_of(dataset, condition):
    if (dataset, condition) not in _data:
        _data[dataset, condition] = step4.load_records(dataset, condition, split="test")
    return _data[dataset, condition]


def one(job):
    """Repair one saved map with a small dictionary, then score it with the full one."""
    use(_full)
    records, train = records_of(job["dataset"], job["condition"] or "known")
    table = [r for r in records if r["type"] == job["type"]]
    if job["style"]:
        table = [step4c.layout(r, job["style"], job["draw"]) for r in table]
    use(_small[job["dictionary"]])
    columns, ties = schema_map.search(table, job["column_map"], train)
    flagged = schema_map.check(table, columns, train)[0]
    outputs = {"plain": [schema_map.generate(r, job["column_map"])["output"] for r in table],
               "repaired": [schema_map.generate(r, columns)["output"] for r in table]}
    use(_full)
    wrong, fields = {}, Counter()
    for name, made in outputs.items():
        found = [scoring.compare(r["ref"], flat, r["type"]) if (flat := extract(o, r["type"]) if o else None) else [{"field": "conversion"}]
                 for r, o in zip(table, made)]
        wrong[name] = sum(map(bool, found))
        fields = Counter(f for errors in found for f in {e["field"] for e in errors})          # ends with the repaired map
    fields = [f for f, n in fields.items() if n > step4c.WRONG_MAP * len(table)] or list(fields)
    asked = all(set(ties) & set(step4c.TARGETS_OF.get(f, ())) for f in fields)
    return {**job, "column_map": columns, "ties": ties, "n": len(table), "flagged": flagged, "wrong_before": wrong["plain"],
            "wrong_after": wrong["repaired"], "asked_about_every_wrong_field": asked}


def jobs():
    out, types = [], {r["id"]: r["type"] for r in read_jsonl(PROCESSED / "sample.jsonl.gz")}
    for dictionary in ("training patients", "training sample"):
        for f in ("qwen7b", "llama8b", "qwen32b"):
            for m in read_jsonl(RESULTS / f"layouts/{f}.jsonl"):
                if m["setup"] == "MAP":
                    out.append({"dictionary": dictionary, "condition": "", **{k: m[k] for k in ("model", "dataset", "type", "style", "draw", "column_map")}})
        for dataset, condition in CASES:
            for model in ("qwen7b", "llama8b"):
                maps = {}
                for r in read_jsonl(RESULTS / f"runs/{dataset}_{condition}_MAP_{model}.jsonl"):
                    maps.setdefault(types[r["id"]], r["column_map"])
                out += [{"dictionary": dictionary, "condition": condition, "model": model, "dataset": dataset, "type": t, "style": "", "draw": 0,
                         "column_map": m} for t, m in maps.items()]
    return out


KEY = ("dictionary", "condition", "model", "dataset", "type", "style", "draw")


def run():
    done = {tuple(r[k] for k in KEY) for r in read_jsonl(PATH)} if PATH.exists() else set()
    todo = [j for j in jobs() if tuple(j[k] for k in KEY) not in done]
    todo.sort(key=lambda j: (j["dictionary"], j["draw"]))
    print(len(todo), "maps to repair")
    with ProcessPoolExecutor(WORKERS, initializer=start, initargs=(small_dictionaries(),)) as pool:
        for f in as_completed([pool.submit(one, j) for j in todo]):
            append_jsonl(PATH, f.result())


def score():
    t = pd.DataFrame(read_jsonl(PATH))
    limit = step4c.WRONG_MAP * t.n
    t["bad_before"], t["bad_after"] = t.wrong_before > limit, t.wrong_after > limit
    t["unannounced"] = t.bad_after & ~(t.flagged > limit) & ~t.asked_about_every_wrong_field
    t["asked"], t["broken"] = t.ties.map(bool), t.bad_after & ~t.bad_before
    layouts = t[t.condition == ""]
    out = layouts.groupby(["dictionary", "model"]).agg(layouts=("n", "size"), wrong_before=("bad_before", "sum"), wrong_after=("bad_after", "sum"),
                                                      broken=("broken", "sum"), unannounced=("unannounced", "sum"), asked=("asked", "sum")).reset_index()
    out.to_csv(RESULTS / "table_dictionary.csv", index=False)
    print(out.to_string(index=False))
    cases = t[t.condition != ""].groupby(["dictionary", "dataset", "condition", "model"])[["wrong_before", "wrong_after", "n"]].sum()
    cases = 100 - 100 * cases[["wrong_before", "wrong_after"]].div(cases.n, axis=0)
    cases.columns = ["correct_before", "correct_after"]
    cases.round(2).to_csv(RESULTS / "table_dictionary_records.csv")
    print(cases.groupby("dictionary").mean().round(2).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--score", action="store_true")
    score() if p.parse_args().score else run()
