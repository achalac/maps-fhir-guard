"""Step 4j. Secondary analyses added later, all with the main setting (MAPS with the Magneto start). No LLM is needed.
  python scripts/04j_secondary.py --tables         breakdown by dataset and table type, other cut-offs for a wrong map, records made worse by the search
  python scripts/04j_secondary.py --overlap        baseline: Magneto's map, with patient, encounter and code columns chosen by overlap with the site lists
  FG_SAMPLE=confirm python scripts/04j_secondary.py --overlap      the same baseline on the confirmation layouts
  python scripts/04j_secondary.py --overlap-tests  MAPS against the baseline, after both --overlap runs
  python scripts/04j_secondary.py --questions      question load of the Magneto start (main study and confirmation)
  python scripts/04j_secondary.py --dictionary     Magneto start with 100% down to 80% of the codes of the study data in the dictionary
  python scripts/04j_secondary.py --dictionary-seeds   the same with 20 random draws of the removed codes
  python scripts/04j_secondary.py --assignment     baseline: one-to-one assignment of columns by the same check scores, without the search
  FG_SAMPLE=confirm python scripts/04j_secondary.py --assignment   the same baseline on the confirmation layouts
  FG_SAMPLE=confirm python scripts/04j_secondary.py --closed-all   Claude Opus 5.5 on the other 200 confirmation layouts, then all 300 scored (needs the claude command line)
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
def coverage_sets(seed=None, coverage=COVERAGE, suffix=""):
    """{name: allowed (type, system, code)}: all codes of the dictionary, minus a random share of the codes found in the study data.
    Also returns the number of those codes and, per name, the share of test records whose codes are all still in the dictionary."""
    step4f = import_module("scripts.04f_dictionary")
    step4f.start({})
    terms = step4f._full[0]
    every = {(t, r[0], r[1]) for t, rows in terms.items() for r in rows}
    sample = read_jsonl(ROOT / "data/processed/sample.jsonl.gz")
    seen = sorted({(r["type"], s, c) for r in sample for s, c in r["ref"]["equivalent"]} & every)
    random.Random(CONFIG["seed"] if seed is None else seed).shuffle(seen)
    test = [{(r["type"], s, c) for s, c in r["ref"]["equivalent"]} & every for r in sample if r["split"] == "test"]
    small, kept = {}, {}
    for c in coverage:
        name = f"{c:.0%} of the codes{suffix}"
        small[name] = every - set(seen[:round((1 - c) * len(seen))])
        kept[name] = sum(codes <= small[name] for codes in test) / len(test)
    return small, len(seen), kept


def dictionary_worker(small):
    step4f = import_module("scripts.04f_dictionary")
    step4f.start(small)


def dictionary_one(job):
    return import_module("scripts.04f_dictionary").one(job)


def dictionary():
    path = OUT / "dictionary_magneto.jsonl"
    small, n, _ = coverage_sets()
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


SEEDS, SEED_COVERAGE = 20, (0.99, 0.95, 0.90, 0.80)


def dictionary_seeds():
    """The dictionary test with 20 random draws of the removed codes (the first draw is the one of --dictionary)."""
    path = OUT / "dictionary_seeds.jsonl"
    start = [m for m in read_jsonl(step4d.FOLDER / "maps.jsonl") if m["setup"] == "Magneto"]
    done = {(r["seed"], r["dictionary"], *(r[k] for k in INFO)) for r in read_jsonl(path)} if path.exists() else set()
    coverage = []
    for k in range(SEEDS):
        seed = CONFIG["seed"] + k
        small, n, kept = coverage_sets(seed, SEED_COVERAGE, f", draw {k + 1}")
        coverage += [{"seed": seed, "dictionary": d, "records_with_all_codes": kept[d]} for d in small]
        jobs = [{"dictionary": d, "condition": "", "model": "none", **{x: m[x] for x in (*INFO, "column_map")}} for d in small for m in start]
        jobs = [j for j in jobs if (seed, j["dictionary"], *(j[x] for x in INFO)) not in done]
        print("draw", k + 1, len(jobs), "maps to repair", flush=True)
        if jobs:
            with ProcessPoolExecutor(WORKERS, initializer=dictionary_worker, initargs=(small,)) as pool:
                for f in as_completed([pool.submit(dictionary_one, j) for j in jobs]):
                    r = f.result()
                    r.pop("column_map", None)
                    append_jsonl(path, {"seed": seed, **r})
    t = pd.DataFrame(read_jsonl(path))
    limit = step4c.WRONG_MAP * t.n
    t["bad_before"], t["bad_after"] = t.wrong_before > limit, t.wrong_after > limit
    t["broken"], t["unannounced"] = ~t.bad_before & t.bad_after, t.bad_after & (t.flagged <= limit) & ~t.asked_about_every_wrong_field
    t["coverage"] = t.dictionary.str.extract(r"^(\d+)%")[0].astype(int)
    per = t.groupby(["coverage", "seed"])[["bad_before", "bad_after", "broken", "unannounced"]].sum().reset_index()
    cov = pd.DataFrame(coverage).assign(coverage=lambda d: d.dictionary.str.extract(r"^(\d+)%")[0].astype(int))
    per = per.merge(cov[["coverage", "seed", "records_with_all_codes"]], on=["coverage", "seed"])
    per.to_csv(OUT / "dictionary_seeds.csv", index=False)
    rows = []
    for c, g in per.groupby("coverage", sort=False):
        rows.append({"coverage": f"{c}% of the codes", "draws": len(g), "wrong_after_median": g.bad_after.median(),
                     "wrong_after_min": g.bad_after.min(), "wrong_after_max": g.bad_after.max(),
                     "broken_median": g.broken.median(), "broken_max": g.broken.max(),
                     "draws_without_harm": int((g.broken == 0).sum()), "draws_at_most_5_wrong": int((g.bad_after <= 5).sum()),
                     "records_with_all_codes_min": g.records_with_all_codes.min(), "records_with_all_codes_max": g.records_with_all_codes.max()})
    by_type = t.groupby(["coverage", "dataset", "type"]).agg(draws_with_broken=("broken", lambda b: int(b.groupby(t.seed).sum().gt(0).sum())))
    by_type.to_csv(OUT / "dictionary_seeds_by_type.csv")
    summary = pd.DataFrame(rows).sort_values("coverage", ascending=False)
    summary.to_csv(OUT / "dictionary_seeds_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(by_type.to_string())


# ---------- baseline: one-to-one assignment by the check scores ----------
def assignment_map(m):
    """Score every (field, column) change of the start map on the search rows, then assign columns one-to-one at least cost.
    Uses the same findings and the same rows as the search, but no repeated steps and no questions."""
    from scipy.optimize import linear_sum_assignment
    info = [m[k] for k in INFO]
    table, train = step4d.test_table(*info), step4d.tables(m["dataset"])[1]
    fields = list(schema_map.TARGETS[m["dataset"], m["type"]][1])
    start = {f: m["column_map"].get(f) for f in fields}
    chosen = dict(start)
    if schema_map.check(table, start, train)[0] > 0.01 * len(table):
        sample = table[::max(1, len(table) // schema_map.SEARCH_ROWS)]
        columns = list(schema_map.flatten(sample[0])) + [None] * len(fields)     # one empty choice per field
        cost = [[schema_map.count_findings(sample, {**start, f: c}, train) - 0.5 * (c == start[f]) for c in columns] for f in fields]  # a tie keeps the start
        for i, j in zip(*linear_sum_assignment(cost)):
            chosen[fields[i]] = columns[j]
    return {**{k: m[k] for k in ("model", *INFO)}, "setup": "Assignment", "column_map": chosen}


def assignment():
    start = [m for m in read_jsonl(step4d.FOLDER / "maps.jsonl") if m["setup"] == "Magneto"]
    with ProcessPoolExecutor(WORKERS) as pool:
        maps = list(pool.map(assignment_map, start, chunksize=4))
        scored = pd.DataFrame(pool.map(step4c.score_one, maps, chunksize=4))
    scored["bad_map"] = scored.wrong > step4c.WRONG_MAP * scored.n
    scored.to_csv(OUT / f"assignment_{SAMPLE}.csv", index=False)
    print(SAMPLE, "assignment: wrong maps", int(scored.bad_map.sum()), "of", len(scored))
    print(scored.groupby(["dataset", "type", "style"]).bad_map.sum().to_string())


# ---------- the closed model on all 300 confirmation layouts ----------
MORE_DRAWS = (202, 203, 204, 205)


def closed_all():
    """The confirmation study asked Claude about the first two column orders; this adds the other four, with the same prompt."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.stats import binomtest
    from fhirguard import claude_cli, llm
    assert SAMPLE == "confirm", "run with FG_SAMPLE=confirm"
    path = OUT / "closed_confirm_more.jsonl"
    done = {tuple(r[k] for k in INFO) for r in read_jsonl(path)} if path.exists() else set()
    llm.chat, jobs = claude_cli.chat, []
    for dataset, rtype in schema_map.TARGETS:
        pool = [r for r in step4c.load_records(dataset, "known")[1] if r["type"] == rtype]
        for style in step4c.STYLES:
            for draw in MORE_DRAWS:
                if (dataset, rtype, style, draw) not in done:
                    shown = random.Random(f"{CONFIG['seed']}:{rtype}:{draw}").sample(pool, 5)
                    jobs.append((dict(zip(INFO, (dataset, rtype, style, draw))), [step4c.layout(r, style, draw) for r in shown]))

    def one(job):
        for attempt in range(3):
            try:
                return {**job[0], "model": "claude", "setup": "MAP", "column_map": schema_map.ask("claude", job[1])[0]}
            except Exception as e:                                   # a failed call is asked again, at most three times
                print("retry", job[0], e, flush=True)
        raise RuntimeError(f"no answer for {job[0]}")
    print(len(jobs), "layouts to ask", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for m in pool.map(one, jobs):
            append_jsonl(path, m)
    first = read_jsonl(MAIN / "confirm/external/closed.jsonl") + read_jsonl(path)
    with ProcessPoolExecutor(WORKERS) as pool:
        maps = first + [{**m, "setup": "MAP + search"} for m in pool.map(step4d.search_one, first)]
        t = pd.DataFrame(pool.map(step4c.score_one, maps, chunksize=4))
    t["bad_map"] = t.wrong > step4c.WRONG_MAP * t.n
    t.to_csv(OUT / "closed_all.csv", index=False)
    ours = pd.read_csv(MAIN / "confirm/table_confirm.csv")
    ours = ours[ours.setup == "Magneto + search"].set_index(list(INFO)).bad_map
    rows = []
    for setup, g in t.groupby("setup"):
        b = g.set_index(list(INFO)).bad_map
        a = ours[b.index]
        by = [x.groupby(["dataset", "type", "style"]).sum() for x in (a, b)]
        better, worse = int((by[0] < by[1]).sum()), int((by[0] > by[1]).sum())
        rows.append({"compared_with": setup, "model": "claude", "layouts": len(b), "wrong_MAPS": int(a.sum()), "wrong_other": int(b.sum()),
                     "clusters": len(by[0]), "clusters_better": better, "clusters_worse": worse,
                     "p_sign": binomtest(better, better + worse).pvalue if better + worse else 1.0})
    pd.DataFrame(rows).to_csv(OUT / "closed_all_tests.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(t.groupby(["setup", "dataset", "type"]).bad_map.sum().to_string())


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


def overlap_tests(prefix="overlap", label="list_overlap"):
    """MAPS (Magneto start) against a baseline, same layouts. Main study: exact McNemar; confirmation: sign test on clusters."""
    from scipy.stats import binomtest
    from fhirguard.stats import mcnemar
    rows = []
    for study, ours, other in (("main study", MAIN / "table_matchers.csv", OUT / f"{prefix}_sample.csv"),
                               ("confirmation", MAIN / "confirm/table_confirm.csv", OUT / f"{prefix}_confirm.csv")):
        t = pd.read_csv(ours)
        a = t[t.setup == "Magneto + search"].set_index(list(INFO)).bad_map
        b = pd.read_csv(other).set_index(list(INFO)).bad_map
        a = a[b.index]
        by = [x.groupby(["dataset", "type", "style"]).sum() for x in (a, b)]
        better, worse = int((by[0] < by[1]).sum()), int((by[0] > by[1]).sum())
        rows.append({"study": study, "layouts": len(b), "wrong_MAPS": int(a.sum()), f"wrong_{label}": int(b.sum()),
                     "only_MAPS_right": int((~a & b).sum()), f"only_{prefix}_right": int((a & ~b).sum()), "p_mcnemar": mcnemar(~a, ~b),
                     "clusters_better": better, "clusters_worse": worse, "p_sign": binomtest(better, better + worse).pvalue if better + worse else 1.0})
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}_tests.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def assignment_tests():
    overlap_tests("assignment", "assignment")


def clusters():
    """Sensitivity of the cluster sign tests: leave one table type out (worst p), and the table types as units."""
    from scipy.stats import binomtest
    from fhirguard.stats import holm
    sign = lambda b, w: binomtest(b, b + w).pvalue if b + w else 1.0
    main, matchers, confirm = (pd.read_csv(MAIN / f) for f in ("table_layouts.csv", "table_matchers.csv", "confirm/table_confirm.csv"))
    prior = [("Magneto", "none"), ("COMA", "none"), *[(s, m) for s in ("Magneto + LLM", "MAP") for m in ("qwen7b", "llama8b", "qwen32b")]]
    families = [("main study", main, ("MAP + search", m), [("MAP", m)]) for m in ("qwen7b", "llama8b", "qwen32b")]
    families += [("main study", matchers, ("Magneto + search", "none"), [("Magneto", "none")]),
                 ("confirmation", confirm, ("Magneto + search", "none"), prior)]
    rows = []
    for study, t, ours, others in families:
        arms = {k: g.set_index(list(INFO)).bad_map for k, g in t.groupby(["setup", "model"])}
        part = []
        for other in others:
            b = arms[other]
            a = arms[ours][b.index]
            by = [x.groupby(["dataset", "type", "style"]).sum() for x in (a, b)]
            types = [x.groupby(["dataset", "type"]).sum() for x in (a, b)]
            left_out = []
            for kind in types[0].index:
                keep = [i for i in by[0].index if i[:2] != kind]
                left_out.append(sign(int((by[0][keep] < by[1][keep]).sum()), int((by[0][keep] > by[1][keep]).sum())))
            part.append({"study": study, "ours": " ".join(ours), "compared_with": " ".join(other),
                         "clusters_better": int((by[0] < by[1]).sum()), "clusters_worse": int((by[0] > by[1]).sum()),
                         "p_sign": sign(int((by[0] < by[1]).sum()), int((by[0] > by[1]).sum())), "p_leave_one_type_out_max": max(left_out),
                         "types_better": int((types[0] < types[1]).sum()), "types_worse": int((types[0] > types[1]).sum()),
                         "wrong_by_type": "; ".join(f"{d} {k}: {types[0][(d, k)]}/{types[1][(d, k)]}" for d, k in types[0].index)})
        for k in ("p_sign", "p_leave_one_type_out_max"):
            for row, p in zip(part, holm([r[k] for r in part])):
                row[k + "_holm"] = p
        rows += part
    if len(rows) > 3:                      # the three main-study models form one family, as in Table IV
        for k in ("p_sign", "p_leave_one_type_out_max"):
            for row, p in zip(rows[:3], holm([r[k] for r in rows[:3]])):
                row[k + "_holm"] = p
    pd.DataFrame(rows).to_csv(OUT / "cluster_sensitivity.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="wrong_by_type").to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    NAMES = ("tables", "overlap", "overlap_tests", "questions", "dictionary", "dictionary_seeds", "assignment", "assignment_tests", "closed_all", "omop", "clusters")
    for name in NAMES:
        p.add_argument(f"--{name.replace('_', '-')}", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        if getattr(a, name):
            globals()[name]()
