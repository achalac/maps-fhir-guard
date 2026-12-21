"""Step 4c. How often does the one-time column map go wrong, and do the checks notice?

One wrong map corrupts a whole table, so the unit of analysis here is the LAYOUT, not the record.
Each draw shuffles the columns and shows the model five other training rows.

  python scripts/04c_map_layouts.py --model qwen7b     asks the model, writes results/layouts/<model>.jsonl
  python scripts/04c_map_layouts.py --search           no LLM needed, repairs the saved maps by search (results/layouts/search.jsonl)
  python scripts/04c_map_layouts.py --score            no LLM needed, writes results/table_layouts.csv
"""
import argparse
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import drift, layers, schema_map, scoring
from fhirguard.common import CONFIG, RESULTS, SAMPLE, append_jsonl, read_jsonl, write_jsonl
from fhirguard.fields import extract
from fhirguard.stats import holm, mcnemar

step4 = import_module("scripts.04_convert")
load_records, parallel = step4.load_records, step4.parallel
DRAWS = range(10) if SAMPLE == "pilot" else range(100, 120)      # the final run uses column orders never seen in development
WRONG_MAP = 0.05                                                # a map is wrong when more than 5% of its records are wrong
TARGETS_OF = {"patient": ("PATIENT", "subject_id"), "encounter": ("ENCOUNTER", "hadm_id"), "date": ("START", "DATE", "starttime", "charttime"),
              "value": ("VALUE", "DOSE", "valuenum", "dose_val_rx"), "unit": ("UNITS", "DOSE_UNIT", "valueuom", "dose_unit_rx"),
              "code": ("CODE", "itemid", "ndc", "formulary_drug_cd", "DESCRIPTION", "label", "drug"), "name": ("DESCRIPTION", "label", "drug")}
SEARCH_ONLY_STARTS = 5
STYLES = {"original names": [], "renamed": [drift.rename_columns], "vendor names": [drift.vendor_names],
          "no names": [drift.headerless]}
CONFIRM = SAMPLE == "confirm"
if CONFIRM:                                                     # confirmation study: new patients, new names, new column orders (docs/confirmation_plan.md)
    DRAWS = range(200, 206)
    STYLES = {**{name: [partial(drift.public_names, model=name)] for name in drift.PUBLIC["names"]},
              "shortened": [drift.shortened], "no names": [drift.headerless]}
WORKERS = 4
DATA_STEPS = [drift.all_columns, drift.unit_spelling, drift.negation_phrase, drift.date_format]


def layout(record, style, draw):
    """The record in one layout: all columns, in an order that depends only on the draw."""
    record = drift.apply(record, "known")
    for change in DATA_STEPS:
        change(record)
    table, row = next(iter(record["source"].items()))
    columns = sorted(row)
    order = f"{style}:{draw}" if CONFIRM else draw                # the confirmation study also has another order per naming style
    random.Random(f"{CONFIG['seed']}:{order}").shuffle(columns)
    record["source"] = {table: {c: row[c] for c in columns}}
    for change in STYLES[style]:
        change(record)
    return record


def ask_all(model):
    def one(job):
        """All LLM arms for one layout."""
        dataset, rtype, style, draw, pool, records, train = job
        shown = random.Random(f"{CONFIG['seed']}:{rtype}:{draw}").sample(pool, 5)
        shown = [layout(r, style, draw) for r in shown]
        table = [layout(r, style, draw) for r in records]
        columns, usage = schema_map.ask(model, shown)
        fixed, _, rounds = schema_map.repair(model, shown, table, columns, train)
        again = columns                                   # control: as many extra tries, but without our findings
        for _ in range(CONFIG["conversion"]["max_retries"]):
            again, _ = schema_map.ask(model, shown, again)
        info = {"model": model, "dataset": dataset, "type": rtype, "style": style, "draw": draw}
        return [{**info, "setup": "MAP", "column_map": columns, "rounds": 0},
                {**info, "setup": "MAP + look again", "column_map": again, "rounds": CONFIG["conversion"]["max_retries"]},
                {**info, "setup": "MAPR", "column_map": fixed, "rounds": rounds}]
    jobs = []
    for dataset in ("mimic", "synthea"):
        records, train = load_records(dataset, "known")
        for rtype in sorted({r["type"] for r in train}):
            pool = [r for r in train if r["type"] == rtype]
            table = [r for r in records if r["type"] == rtype and r["split"] == "test"]
            jobs += [(dataset, rtype, style, draw, pool, table, train) for style in STYLES for draw in DRAWS]
    layers._load()                                        # once, before several threads need it
    rows = [row for rows in parallel(one, jobs, f"layouts {model}") for row in rows]
    write_jsonl(RESULTS / "layouts" / f"{model}.jsonl", rows)


def search_all():
    """MAP + search starts from the LLM's map. The control "search only" starts from random maps and keeps the one with fewest findings,
    so it shows what the LLM adds. Search never reads column names, so this control runs on one naming style."""
    path = RESULTS / "layouts" / "search.jsonl"
    done = {(m["model"], m["dataset"], m["type"], m["style"], m["draw"]) for m in read_jsonl(path)} if path.exists() else set()
    saved = [m for f in sorted((RESULTS / "layouts").glob("*.jsonl")) if f != path for m in read_jsonl(f) if m["setup"] == "MAP"]
    first_model = saved[0]["model"]
    jobs = [{**m, "setup": "MAP + search"} for m in saved]
    jobs += [{**m, "model": "none", "setup": "search only", "column_map": {}} for m in saved
             if m["model"] == first_model and (m["style"] == "no names" or CONFIRM)]
    jobs = [m for m in jobs if (m["model"], m["dataset"], m["type"], m["style"], m["draw"]) not in done]
    with ProcessPoolExecutor(WORKERS) as pool:
        for row in pool.map(search_one, jobs):
            append_jsonl(path, row)


@lru_cache(None)
def study_data(dataset):
    """(test records, training records) of one dataset, in the known layout."""
    return load_records(dataset, "known", split="test")


def search_one(m):
    records, train = study_data(m["dataset"])
    table = [layout(r, m["style"], m["draw"]) for r in records if r["type"] == m["type"]]
    start, starts = time.time(), [m["column_map"]]
    if m["setup"] == "search only":
        seed = f"{CONFIG['seed']}:start:{m['style']}:{m['draw']}" if CONFIRM else f"{CONFIG['seed']}:start:{m['draw']}"
        rng, names = random.Random(seed), list(schema_map.flatten(table[0]))
        fields = schema_map.TARGETS[m["dataset"], m["type"]][1]
        starts = [dict(zip(fields, rng.choices(names, k=len(fields)))) for _ in range(SEARCH_ONLY_STARTS)]
    found = [schema_map.search(table, s, train) for s in starts]
    columns, ties = min(found, key=lambda f: schema_map.count_findings(table, f[0], train))
    return {**m, "column_map": columns, "ties": ties, "seconds": round(time.time() - start, 1)}


def wrong_records(table, column_map):
    """(number of wrong records, wrong fields that matter, severe records) for one map, against the reference."""
    fields, wrong, severe = Counter(), 0, 0
    for record in table:
        output = schema_map.generate(record, column_map)["output"]
        flat = extract(output, record["type"]) if output else None
        errors = scoring.compare(record["ref"], flat, record["type"]) if flat else []
        wrong, severe = wrong + bool(errors or flat is None), severe + (scoring.worst_severity(errors) == "severe")
        fields.update({e["field"] for e in errors} if flat else {"conversion"})
    return wrong, sorted(f for f, n in fields.items() if n > WRONG_MAP * len(table)), severe


def answer_ties(table, m, wrong):
    """SIMULATION of a person who answers every question correctly. Uses the reference, so it is an upper bound."""
    best = m["column_map"]
    for field, columns in m["ties"].items():
        for column in columns:
            now = wrong_records(table, {**best, field: column})[0]
            if now < wrong:
                wrong, best = now, {**best, field: column}
    return wrong


def score_one(m):
    records, train = study_data(m["dataset"])
    table = [layout(r, m["style"], m["draw"]) for r in records if r["type"] == m["type"]]
    wrong, fields, severe = wrong_records(table, m["column_map"])
    ties, limit = m.get("ties", {}), WRONG_MAP * len(table)
    return {**{k: m[k] for k in ("model", "setup", "dataset", "type", "style", "draw")}, "n": len(table), "wrong": wrong,
            "severe": severe, "flagged": schema_map.check(table, m["column_map"], train)[0],
            "wrong_fields": " ".join(fields), "questions": len(ties),
            "asked_about_every_wrong_field": all(set(ties) & set(TARGETS_OF.get(f, ())) for f in fields),
            "wrong_after_answers": answer_ties(table, m, wrong) if ties and wrong > limit else wrong}


def score_all():
    maps = [m for path in sorted((RESULTS / "layouts").glob("*.jsonl")) for m in read_jsonl(path)]
    with ProcessPoolExecutor(WORKERS) as pool:
        out = list(pool.map(score_one, maps, chunksize=8))
    table = pd.DataFrame(out)
    limit = WRONG_MAP * table.n
    table["bad_map"], table["caught"] = table.wrong > limit, table.flagged > limit
    table["unannounced"] = table.bad_map & ~table.caught & ~table.asked_about_every_wrong_field
    table["bad_after_answers"] = table.wrong_after_answers > limit
    table.to_csv(RESULTS / "table_layouts.csv", index=False)
    print(table.groupby(["dataset", "style", "setup", "model"])[["bad_map", "caught", "unannounced", "bad_after_answers"]].sum().join(
        table.groupby(["dataset", "style", "setup", "model"]).size().rename("layouts")).to_string())

    # Paired exact McNemar test on layouts: each repair method against the plain LLM map of the same model.
    key, tests = ["dataset", "type", "style", "draw"], []
    for model, g in table.groupby("model"):
        base = g[g.setup == "MAP"].set_index(key).bad_map
        for setup in sorted(set(g.setup) - {"MAP"}):
            ours = g[g.setup == setup].set_index(key).bad_map
            if len(base):
                tests.append({"model": model, "setup": setup, "layouts": len(base), "wrong_map_MAP": int(base.sum()), "wrong_map": int(ours.sum()),
                              "fixed": int((base & ~ours[base.index]).sum()), "broken": int((~base & ours[base.index]).sum()),
                              "p": mcnemar(~ours[base.index], ~base)})
    for row, p in zip(tests, holm([t["p"] for t in tests])):
        row["p_holm"] = p
    pd.DataFrame(tests).to_csv(RESULTS / "table_layout_tests.csv", index=False)
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(CONFIG["models"]))
    p.add_argument("--search", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    score_all() if args.score else search_all() if args.search else ask_all(args.model)
