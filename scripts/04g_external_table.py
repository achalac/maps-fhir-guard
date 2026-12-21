"""Step 4g. A source table that the study did not make, and a stronger model.

External table: the MEASUREMENT table of "MIMIC-IV demo data in the OMOP Common Data Model" (PhysioNet, version 0.9), built by the
OHDSI community. It has other column names, other patient and visit identifiers and other codes next to the local ones. The same
laboratory results exist in the official FHIR version, so the reference is independent of us as well. The table has no test name.

  python scripts/04g_external_table.py --build         data/processed/omop.jsonl.gz from the downloaded tables
  python scripts/04g_external_table.py --ask MODEL     MODEL is qwen7b, llama8b, qwen32b (our server) or claude (command line)
  python scripts/04g_external_table.py --closed        claude on 5 of the 20 column orders of the layout study (100 layouts)
  python scripts/04g_external_table.py --score         repair and score, no LLM needed
"""
import argparse
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import claude_cli, layers, llm, schema_map
from fhirguard.common import CONFIG, PROCESSED, RESULTS, ROOT, read_jsonl, write_jsonl

step4c = import_module("scripts.04c_map_layouts")
OMOP, DATA, FOLDER = ROOT / "data/raw/mimic_omop", PROCESSED / "omop.jsonl.gz", RESULTS / "external"
STYLES, WORKERS, CLOSED_DRAWS = ("OMOP names", "no names"), 4, range(100, 105)


def build():
    """Laboratory records of the study sample found in the OMOP table, with the whole OMOP row as source.

    OMOP gives every result a visit, also the results that have no admission in MIMIC. Those have no common reference and are left out.
    """
    read = lambda name: pd.read_csv(OMOP / f"1_omop_data_csv/{name}.csv", dtype=str, keep_default_na=False)
    person, visit = read("person"), read("visit_occurrence")
    patient = dict(zip(person.person_source_value, person.person_id))
    admission = {v.split("|")[-1]: i for v, i in zip(visit.visit_source_value, visit.visit_occurrence_id) if "-" not in v.split("|")[-1]}
    rows, counts = {}, Counter()
    for r in read("measurement").to_dict("records"):
        rows.setdefault((r["person_id"], r["visit_occurrence_id"], r["measurement_source_value"], r["measurement_datetime"]), []).append(r)
    found = []
    for s in read_jsonl(PROCESSED / "sample.jsonl.gz"):
        if s["dataset"] != "mimic" or s["type"] != "lab":
            continue
        counts[s["split"], "records"] += 1
        if not s["ref"]["encounter"]:
            continue
        counts[s["split"], "with an admission"] += 1
        old = s["source"]["labevents"]
        key = (patient.get(old["subject_id"]), admission.get(old["hadm_id"]), old["itemid"], old["charttime"])
        same = [r for r in rows.get(key, []) if r["value_as_number"] and float(r["value_as_number"]) == float(old["valuenum"])]
        if len(same) == 1:
            counts[s["split"], "found in OMOP"] += 1
            found.append({**s, "condition": "omop", "source": {"measurement": same[0]}, "ref": {**s["ref"], "patient": key[0], "encounter": key[1]}})
    write_jsonl(DATA, [{"patients": sorted(person.person_id), "encounters": dict(zip(visit.visit_occurrence_id, visit.person_id))}, *found])
    for k, n in sorted(counts.items()):
        print(*k, n)


@lru_cache(None)
def omop_records():
    """(records, patient numbers, {visit number: patient number})"""
    site, *records = read_jsonl(DATA)
    return records, set(site["patients"]), site["encounters"]


def omop_layout(record, style, draw):
    row = next(iter(record["source"].values()))
    columns = sorted(row)
    random.Random(f"{CONFIG['seed']}:{draw}").shuffle(columns)
    names = {c: c if style == STYLES[0] else f"c{i}" for i, c in enumerate(columns, 1)}
    return {**record, "source": {"measurement": {names[c]: row[c] for c in columns}}}


def use_omop_site():
    """The site index of this export: its own patient and visit numbers."""
    layers._load()
    _, layers._patients, layers._encounters = omop_records()


def ask(model, jobs, path):
    if model == "claude":
        llm.chat = claude_cli.chat

    def one(job):
        info, shown = job
        return {**info, "model": model, "setup": "MAP", "column_map": schema_map.ask(model, shown)[0]}
    with ThreadPoolExecutor(4 if model == "claude" else CONFIG["conversion"]["workers"]) as pool:
        write_jsonl(path, pool.map(one, jobs))
    print(len(jobs), "maps written to", path.name)


def omop_jobs():
    train = [r for r in omop_records()[0] if r["split"] == "train"]
    return [({"dataset": "mimic", "type": "lab", "style": s, "draw": d},
             [omop_layout(r, s, d) for r in random.Random(f"{CONFIG['seed']}:omop:{d}").sample(train, 5)]) for s in STYLES for d in step4c.DRAWS]


def closed_jobs():
    """Exactly the rows that the open models saw in step 4c."""
    out = []
    for dataset, rtype in schema_map.TARGETS:
        pool = [r for r in step4c.load_records(dataset, "known")[1] if r["type"] == rtype]
        for style in step4c.STYLES:
            for draw in CLOSED_DRAWS:
                shown = random.Random(f"{CONFIG['seed']}:{rtype}:{draw}").sample(pool, 5)
                out.append(({"dataset": dataset, "type": rtype, "style": style, "draw": draw}, [step4c.layout(r, style, draw) for r in shown]))
    return out


# ---------- repair and score ----------
@lru_cache(None)
def study_data(dataset):
    return step4c.load_records(dataset, "known", split="test")


def score_one(job):
    """Wrong records before and after the repair, and what MAPS says about its own result."""
    source, m = job
    if source == "OMOP":
        use_omop_site()
        found = omop_records()[0]
        table = [omop_layout(r, m["style"], m["draw"]) for r in found if r["split"] == "test"]
        train = [r for r in found if r["split"] == "train"]
    else:
        records, train = study_data(m["dataset"])
        table = [step4c.layout(r, m["style"], m["draw"]) for r in records if r["type"] == m["type"]]
    limit = step4c.WRONG_MAP * len(table)
    columns, ties = schema_map.search(table, m["column_map"], train)
    before, fields_before, _ = step4c.wrong_records(table, m["column_map"])
    after, fields, _ = step4c.wrong_records(table, columns)
    caught = schema_map.check(table, columns, train)[0] > limit
    return {"source": source, **{k: m[k] for k in ("model", "dataset", "type", "style", "draw")}, "n": len(table), "wrong_before": before,
            "wrong_after": after, "bad_before": before > limit, "bad_after": after > limit, "flagged": caught, "questions": len(ties),
            "unannounced": after > limit and not caught and not all(set(ties) & set(step4c.TARGETS_OF.get(f, ())) for f in fields),
            "bad_after_answers": step4c.answer_ties(table, {"column_map": columns, "ties": ties}, after) > limit if ties else after > limit,
            "fields_before": " ".join(fields_before), "fields_after": " ".join(fields), "map_before": m["column_map"], "map_after": columns, "ties": ties}


def score():
    jobs = [("OMOP", m) for p in sorted(FOLDER.glob("omop_*.jsonl")) for m in read_jsonl(p)]
    jobs += [("layout study", m) for p in FOLDER.glob("closed.jsonl") for m in read_jsonl(p)]
    jobs.sort(key=lambda j: j[0])                                # OMOP and study jobs use other site indexes, so they never share a worker
    rows = []
    for source in ("OMOP", "layout study"):
        with ProcessPoolExecutor(WORKERS) as pool:
            rows += pool.map(score_one, [j for j in jobs if j[0] == source])
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "table_external.csv", index=False)
    columns = ["bad_before", "bad_after", "unannounced", "flagged", "bad_after_answers"]
    table["asked"] = table.questions > 0
    print(table.groupby(["source", "model", "dataset", "type", "style"])[[*columns, "asked"]].sum().join(
        table.groupby(["source", "model", "dataset", "type", "style"]).n.agg(["size", "first"])).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ask", choices=[*CONFIG["models"], "claude"])
    p.add_argument("--build", action="store_true")
    p.add_argument("--closed", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.build:
        build()
    if args.ask:
        ask(args.ask, omop_jobs(), FOLDER / f"omop_{args.ask}.jsonl")
    if args.closed:
        ask("claude", closed_jobs(), FOLDER / "closed.jsonl")
    if args.score:
        score()
