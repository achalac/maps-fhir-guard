"""Step 4j. Secondary analyses added later, all with the main setting (MAPS with the Magneto start). No LLM is needed.
  python scripts/04j_secondary.py --tables         breakdown by dataset and table type, other cut-offs for a wrong map, records made worse by the search
  python scripts/04j_secondary.py --overlap        baseline: Magneto's map, with patient, encounter and code columns chosen by overlap with the site lists
  FG_SAMPLE=confirm python scripts/04j_secondary.py --overlap      the same baseline on the confirmation layouts
  python scripts/04j_secondary.py --overlap-tests  MAPS against the baseline, after both --overlap runs
  python scripts/04j_secondary.py --questions      question load of the Magneto start (main study and confirmation)
  python scripts/04j_secondary.py --dictionary     Magneto start with 100% down to 80% of the codes of the study data in the dictionary
  tools/magneto_env/.../python scripts/04j_secondary.py --omop     Magneto on the OMOP table, then our search (needs the matcher environment)
All outputs go to results/secondary/.
"""
import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import layers, schema_map
from fhirguard.common import CONFIG, ROOT, SAMPLE, append_jsonl, read_jsonl, write_jsonl

step4c = import_module("scripts.04c_map_layouts")
step4d = import_module("scripts.04d_matchers")
MAIN, OUT = ROOT / "results", ROOT / "results/secondary"
INFO = ("dataset", "type", "style", "draw")
CUTOFFS = (0.0, 0.01, 0.05, 0.10)
COVERAGE = (1.0, 0.99, 0.98, 0.95, 0.90, 0.85, 0.80)
WORKERS = 4
LISTS = {"patient": ("PATIENT", "subject_id"), "encounter": ("ENCOUNTER", "hadm_id"), "code": ("CODE", "itemid", "ndc")}


def layout_tables():
    """One row per map: main study (LLM start, Magneto start, COMA) and confirmation study."""
    main = pd.concat([pd.read_csv(MAIN / "table_layouts.csv"), pd.read_csv(MAIN / "table_matchers.csv")])
    confirm = pd.read_csv(MAIN / "confirm/table_confirm.csv")
    for t, name in ((main, "main study"), (confirm, "confirmation")):
        t["study"], t["model"] = name, t.model.fillna("none")
    return pd.concat([main, confirm], ignore_index=True)


def tables():
    t = layout_tables()
    keep = ["MAP", "MAP + search", "Magneto", "Magneto + search", "COMA", "COMA + search"]
    t = t[t.setup.isin(keep)]
    # 1. by dataset and table type
    by_type = t.groupby(["study", "setup", "model", "dataset", "type"]).agg(layouts=("bad_map", "size"), wrong_maps=("bad_map", "sum")).reset_index()
    by_type.to_csv(OUT / "by_type.csv", index=False)
    # 2. other cut-offs for a wrong map
    rows = []
    for (study, setup, model), g in t.groupby(["study", "setup", "model"]):
        share = g.wrong / g.n
        rows.append({"study": study, "setup": setup, "model": model, "layouts": len(g),
                     **{f"wrong maps, more than {c:.0%} of records": int((share > c).sum()) for c in CUTOFFS}})
    pd.DataFrame(rows).to_csv(OUT / "cutoffs.csv", index=False)
    # 3. records made worse by the search, layout by layout
    rows = []
    for start in ("MAP", "Magneto", "COMA"):
        for (study, model), g in t[t.setup == start].groupby(["study", "model"]):
            a = g.set_index(list(INFO)).wrong
            b = t[(t.study == study) & (t.model == model) & (t.setup == start + " + search")].set_index(list(INFO)).wrong.reindex(a.index)
            rows.append({"study": study, "start": start, "model": model, "layouts": len(a), "wrong records before": int(a.sum()),
                         "wrong records after": int(b.sum()), "layouts with more wrong records after": int((b > a).sum()),
                         "most records added in one layout": int((b - a).clip(lower=0).max())})
    pd.DataFrame(rows).to_csv(OUT / "records_after_search.csv", index=False)
    for f in ("by_type", "cutoffs", "records_after_search"):
        print(pd.read_csv(OUT / f"{f}.csv").to_string(index=False))


# ---------- baseline: column choice by overlap with the site lists ----------
def overlap_map(m):
    layers._load()
    table = step4d.test_table(*(m[k] for k in INFO))
    rows = [schema_map.flatten(r) for r in table]
    tests = {"patient": lambda v: v in layers._patients, "encounter": lambda v: v in layers._encounters,
             "code": lambda v: layers.norm_code(v) in layers._codes}
    columns, chosen = list(rows[0]), dict(m["column_map"])
    for kind, fields in LISTS.items():
        for field in (f for f in fields if f in chosen):
            share = {}
            for c in columns:
                values = [str(r[c]) for r in rows if r.get(c) not in (None, "")]
                share[c] = sum(map(tests[kind], values)) / len(values) if values else 0
            best = max(share, key=share.get)
            if share[best] >= 0.5:
                chosen[field] = best
    return {**m, "setup": "List overlap", "column_map": chosen}


def overlap():
    start = [m for m in read_jsonl(step4d.FOLDER / "maps.jsonl") if m["setup"] == "Magneto"]
    with ProcessPoolExecutor(WORKERS) as pool:
        maps = list(pool.map(overlap_map, start, chunksize=4))
        scored = pd.DataFrame(pool.map(step4c.score_one, maps, chunksize=4))
    scored["bad_map"] = scored.wrong > step4c.WRONG_MAP * scored.n
    scored.to_csv(OUT / f"overlap_{SAMPLE}.csv", index=False)
    print(SAMPLE, "list overlap: wrong maps", int(scored.bad_map.sum()), "of", len(scored))
    print(scored.groupby(["dataset", "type", "style"]).bad_map.sum().to_string())


# ---------- question load of the Magneto start ----------
def questions():
    MISTAKES = (0.0, 0.05, 0.10, 0.20)
    found = [m for m in read_jsonl(step4d.FOLDER / "maps.jsonl") if m["setup"] == "Magneto + search"]
    with ProcessPoolExecutor(WORKERS) as pool:
        main = pd.DataFrame(pool.map(step4c.score_one, found, chunksize=4))
    limit = step4c.WRONG_MAP * main.n
    main["bad_map"], main["caught"], main["bad_after_answers"] = main.wrong > limit, main.flagged > limit, main.wrong_after_answers > limit
    main["study"] = "main study"
    confirm = pd.read_csv(MAIN / "confirm/table_confirm.csv")
    confirm = confirm[confirm.setup == "Magneto + search"].assign(study="confirmation")
    rows = []
    for t in (main, confirm):
        for name, g in [*t.groupby("dataset"), ("all", t)]:
            asked = g.questions > 0
            row = {"study": g.study.iloc[0], "group": name, "layouts": len(g), "asked": int(asked.sum()),
                   "asked_right_map": int((asked & ~g.bad_map).sum()), "asked_wrong_map": int((asked & g.bad_map).sum()),
                   "questions": int(g.questions.sum()), "wrong_unanswered": int(g.bad_map.sum()), "caught_by_checks": int((g.bad_map & g.caught).sum())}
            for e in MISTAKES:
                right = (~g.bad_after_answers) * (1 - e) ** g.questions
                row[f"wrong_answered_{e:.0%}_mistakes"] = round(len(g) - right.sum(), 1)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "questions_magneto.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# ---------- dictionary coverage ----------
def coverage_sets():
    """{name: allowed (type, system, code)}: all codes of the dictionary, minus a random share of the codes found in the study data."""
    step4f = import_module("scripts.04f_dictionary")
    step4f.start({})
    terms = step4f._full[0]
    every = {(t, r[0], r[1]) for t, rows in terms.items() for r in rows}
    seen = sorted({(r["type"], s, c) for r in read_jsonl(ROOT / "data/processed/sample.jsonl.gz") for s, c in r["ref"]["equivalent"]} & every)
    random.Random(CONFIG["seed"]).shuffle(seen)
    return {f"{c:.0%} of the codes": every - set(seen[:round((1 - c) * len(seen))]) for c in COVERAGE}, len(seen)


def dictionary_worker(small):
    step4f = import_module("scripts.04f_dictionary")
    step4f.start(small)


def dictionary_one(job):
    return import_module("scripts.04f_dictionary").one(job)


def dictionary():
    path = OUT / "dictionary_magneto.jsonl"
    small, n = coverage_sets()
    print(n, "codes of the study data are in the dictionary")
    done = {(r["dictionary"], *(r[k] for k in INFO)) for r in read_jsonl(path)} if path.exists() else set()
    start = [m for m in read_jsonl(step4d.FOLDER / "maps.jsonl") if m["setup"] == "Magneto"]
    jobs = [{"dictionary": d, "condition": "", "model": "none", **{k: m[k] for k in (*INFO, "column_map")}} for d in small for m in start]
    jobs = [j for j in jobs if (j["dictionary"], *(j[k] for k in INFO)) not in done]
    print(len(jobs), "maps to repair")
    with ProcessPoolExecutor(WORKERS, initializer=dictionary_worker, initargs=(small,)) as pool:
        for f in as_completed([pool.submit(dictionary_one, j) for j in jobs]):
            append_jsonl(path, f.result())
    t = pd.DataFrame(read_jsonl(path))
    limit = step4c.WRONG_MAP * t.n
    t["bad_before"], t["bad_after"] = t.wrong_before > limit, t.wrong_after > limit
    t["broken"], t["unannounced"] = ~t.bad_before & t.bad_after, t.bad_after & (t.flagged <= limit) & ~t.asked_about_every_wrong_field
    table = t.groupby("dictionary")[["bad_before", "bad_after", "broken", "unannounced"]].sum().join(t.groupby("dictionary").size().rename("layouts"))
    table["codes_of_study_data"] = n
    table.to_csv(OUT / "dictionary_magneto.csv")
    print(table.to_string())


# ---------- OMOP table with the Magneto start ----------
def omop():
    import numpy as np
    import magneto.magneto as package
    step4g = import_module("scripts.04g_external_table")
    best = step4d.choice()["Magneto"]
    found = step4g.omop_records()[0]
    maps = []
    for style in step4g.STYLES:
        for draw in step4c.DRAWS:
            table = [step4g.omop_layout(r, style, draw) for r in found if r["split"] == "test"]
            np.random.seed(CONFIG["seed"])
            source, target, names = step4d.frame_pair(table, "mimic", "lab", best["header"])
            scores = [[s[1], t[1], float(v)] for (s, t), v in package.Magneto().get_matches(source, target).items()]
            maps.append({"model": "magneto", "dataset": "mimic", "type": "lab", "style": style, "draw": draw,
                         "column_map": step4d.column_map({"names": names, "scores": scores}, best["pick"])})
    write_jsonl(OUT / "omop_magneto.jsonl", maps)
    with ProcessPoolExecutor(WORKERS) as pool:
        t = pd.DataFrame(pool.map(step4g.score_one, [("OMOP", m) for m in maps]))
    t.to_csv(OUT / "omop_magneto.csv", index=False)
    print(t.groupby("style")[["bad_before", "bad_after", "flagged", "unannounced", "bad_after_answers"]].sum().join(t.groupby("style").size().rename("layouts")))


def overlap_tests():
    """MAPS (Magneto start) against the list-overlap baseline, same layouts. Main study: exact McNemar; confirmation: sign test on clusters."""
    from scipy.stats import binomtest
    from fhirguard.stats import mcnemar
    rows = []
    for study, ours, other in (("main study", MAIN / "table_matchers.csv", OUT / "overlap_sample.csv"),
                               ("confirmation", MAIN / "confirm/table_confirm.csv", OUT / "overlap_confirm.csv")):
        t = pd.read_csv(ours)
        a = t[t.setup == "Magneto + search"].set_index(list(INFO)).bad_map
        b = pd.read_csv(other).set_index(list(INFO)).bad_map
        a = a[b.index]
        by = [x.groupby(["dataset", "type", "style"]).sum() for x in (a, b)]
        better, worse = int((by[0] < by[1]).sum()), int((by[0] > by[1]).sum())
        rows.append({"study": study, "layouts": len(b), "wrong_MAPS": int(a.sum()), "wrong_list_overlap": int(b.sum()),
                     "only_MAPS_right": int((~a & b).sum()), "only_overlap_right": int((a & ~b).sum()), "p_mcnemar": mcnemar(~a, ~b),
                     "clusters_better": better, "clusters_worse": worse, "p_sign": binomtest(better, better + worse).pvalue if better + worse else 1.0})
    pd.DataFrame(rows).to_csv(OUT / "overlap_tests.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("tables", "overlap", "overlap_tests", "questions", "dictionary", "omop"):
        p.add_argument(f"--{name.replace('_', '-')}", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("tables", "overlap", "overlap_tests", "questions", "dictionary", "omop"):
        if getattr(a, name):
            globals()[name]()
