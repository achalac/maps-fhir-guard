"""Step 4i. Confirmation study and record-level results of MAPS started from the Magneto matcher. Plan: docs/confirmation_plan.md

MAPS = label-free table checks + search, started from a column map. Here the starting map of the main method comes from Magneto.
Run 04c and 04d with FG_SAMPLE=confirm first. Every comparison and test below was fixed before any result.

  FG_SAMPLE=confirm python scripts/04i_confirm.py --ablate       MAPS with one part removed at a time
  FG_SAMPLE=confirm python scripts/04i_confirm.py --closed       maps of Claude Opus 5.5 on 100 of the 300 layouts (needs the claude command line)
  FG_SAMPLE=confirm python scripts/04i_confirm.py --score        table_confirm.csv (one row per map) and table_confirm_tests.csv
  python scripts/04i_confirm.py --records                        table_records_magneto.csv, needs the scored runs of the study
"""
import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import claude_cli, llm, schema_map
from fhirguard.common import CONFIG, RESULTS, read_jsonl, write_jsonl
from fhirguard.stats import holm, mcnemar, paired_bootstrap

step4c, step4d = import_module("scripts.04c_map_layouts"), import_module("scripts.04d_matchers")
INFO, WORKERS = ("dataset", "type", "style", "draw"), 4
MAIN = ("Magneto + search", "none")
CLOSED_DRAWS = (200, 201)
# Which findings each ablation ignores (text in the finding).
DICTIONARY = ("is not in the terminology", "does not belong to system", "which does not match the source text", "is not the name of code",
              "differs from the code in the source")
SITE = ("is not in the patient index", "is not in the encounter index", "belongs to another patient")
TABLE = ("missing in this whole table",)
RUN_LAYERS, COMBINATIONS = schema_map.run_layers, schema_map.combinations
ABLATIONS = {
    "no code dictionary": lambda p: not any(t in p for t in DICTIONARY),
    "no patient and encounter lists": lambda p: not any(t in p for t in SITE),
    "no whole-table check": lambda p: not any(t in p for t in TABLE),
    "no comparison with the source row": lambda p: any(t in p for t in DICTIONARY + SITE + TABLE),
    "no swaps": None}
FAMILIES = {                                                    # Holm correction inside each family
    "prior work": [("Magneto", "none"), ("COMA", "none"), *[(s, m) for s in ("Magneto + LLM", "MAP") for m in ("qwen7b", "llama8b", "qwen32b")]],
    "other LLM arms": [(s, m) for s in ("MAP + look again", "MAPR") for m in ("qwen7b", "llama8b", "qwen32b")],
    "other starting maps": [*[("MAP + search", m) for m in ("qwen7b", "llama8b", "qwen32b")], ("COMA + search", "none"),
                            *[("Magneto + LLM + search", m) for m in ("qwen7b", "llama8b", "qwen32b")], ("search only", "none")],
    "ablations": [(a, "none") for a in ABLATIONS],
    "closed model (100 layouts)": [("MAP", "claude"), ("MAP + search", "claude")]}


def ablate_one(job):
    name, m = job
    keep = ABLATIONS[name]

    def layers(*args, **kw):
        found = RUN_LAYERS(*args, **kw)
        return found if found["blocked"] else {**found, "problems": [p for p in found["problems"] if keep(p)]}
    schema_map.run_layers = layers if keep else RUN_LAYERS
    schema_map.combinations = COMBINATIONS if keep else lambda *_: ()
    try:
        return {**step4d.search_one(m), "setup": name}
    finally:
        schema_map.run_layers, schema_map.combinations = RUN_LAYERS, COMBINATIONS


def ablate():
    start = [m for m in read_jsonl(RESULTS / "matchers/maps.jsonl") if m["setup"] == "Magneto"]
    with ProcessPoolExecutor(WORKERS) as pool:
        write_jsonl(RESULTS / "ablations.jsonl", pool.map(ablate_one, [(a, m) for a in ABLATIONS for m in start], chunksize=2))


def closed():
    """The same question and example rows as the open models, asked to a strong closed model."""
    llm.chat, jobs = claude_cli.chat, []
    for dataset, rtype in schema_map.TARGETS:
        pool = [r for r in step4c.load_records(dataset, "known")[1] if r["type"] == rtype]
        for style in step4c.STYLES:
            for draw in CLOSED_DRAWS:
                shown = random.Random(f"{CONFIG['seed']}:{rtype}:{draw}").sample(pool, 5)
                jobs.append((dict(zip(INFO, (dataset, rtype, style, draw))), [step4c.layout(r, style, draw) for r in shown]))

    def one(job):
        return {**job[0], "model": "claude", "setup": "MAP", "column_map": schema_map.ask("claude", job[1])[0]}
    with ThreadPoolExecutor(4) as pool:
        write_jsonl(RESULTS / "external/closed.jsonl", pool.map(one, jobs))


def score():
    maps = [m for f in ("layouts/*.jsonl", "matchers/maps.jsonl", "ablations.jsonl") for p in sorted(RESULTS.glob(f)) for m in read_jsonl(p)]
    if (RESULTS / "external/closed.jsonl").exists():
        first = read_jsonl(RESULTS / "external/closed.jsonl")
        with ProcessPoolExecutor(WORKERS) as pool:
            maps += first + [{**m, "setup": "MAP + search"} for m in pool.map(step4d.search_one, first)]
    with ProcessPoolExecutor(WORKERS) as pool:
        t = pd.DataFrame(pool.map(step4c.score_one, maps, chunksize=8))
    limit = step4c.WRONG_MAP * t.n
    t["bad_map"], t["caught"] = t.wrong > limit, t.flagged > limit
    t["unannounced"] = t.bad_map & ~t.caught & ~t.asked_about_every_wrong_field
    t["bad_after_answers"] = t.wrong_after_answers > limit
    t.to_csv(RESULTS / "table_confirm.csv", index=False)
    tests()


def tests():
    t = pd.read_csv(RESULTS / "table_confirm.csv")
    arms = {k: g.set_index(list(INFO)).bad_map for k, g in t.groupby(["setup", "model"])}
    ours, rows = arms[MAIN], []
    for family, members in FAMILIES.items():
        part = []
        for arm in members:
            if arm not in arms:
                print("missing:", arm)
                continue
            b = arms[arm]
            a = ours[b.index]                                   # same layouts
            by = [x.groupby(["dataset", "type", "style"]).sum() for x in (a, b)]
            better, worse = int((by[0] < by[1]).sum()), int((by[0] > by[1]).sum())
            part.append({"family": family, "compared_with": arm[0], "model": arm[1], "layouts": len(b), "wrong_ours": int(a.sum()), "wrong_other": int(b.sum()),
                         "clusters": len(by[0]), "clusters_better": better, "clusters_worse": worse,
                         "p_sign": binomtest(better, better + worse).pvalue if better + worse else 1.0, "p_mcnemar": mcnemar(~a, ~b)})
        for k in ("p_sign", "p_mcnemar"):
            for row, p in zip(part, holm([r[k] for r in part])):
                row[k + "_holm"] = p
        rows += part
    pd.DataFrame(rows).to_csv(RESULTS / "table_confirm_tests.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(t.groupby(["setup", "model"])[["bad_map", "caught", "unannounced", "bad_after_answers"]].sum().join(t.groupby(["setup", "model"]).size().rename("layouts")).to_string())


def records():
    """Record-level accuracy of the Magneto map, with and without our search, next to every other method on the same 9 tables."""
    rows = []
    for p in sorted((RESULTS / "scored").glob("*.jsonl")):
        rows += [{k: r[k] for k in ("id", "setup", "model", "dataset", "condition", "patient", "split", "valid", "correct", "silent_error", "severity")} for r in read_jsonl(p)]
    df = pd.DataFrame(rows)
    df = df[(df.split == "test") & ~df.setup.isin(["B1", "INJECT"])]
    df["severe"] = df.severity == "severe"
    case = ["dataset", "condition", "model"]
    mean = df.groupby(["setup", *case])[["valid", "correct", "silent_error", "severe"]].mean().groupby("setup").mean()
    mean.insert(0, "cases", df.groupby(["setup", *case]).size().groupby("setup").size())
    mean.sort_values("correct", ascending=False).to_csv(RESULTS / "table_records_magneto.csv")
    print(mean.sort_values("correct", ascending=False).round(4).to_string())
    rng, out = np.random.default_rng(CONFIG["seed"]), []
    ours = df[df.setup == "MAPS-MAGNETO"].set_index(["dataset", "condition", "id"])
    for (setup, *key), g in df[df.setup != "MAPS-MAGNETO"].groupby(["setup", *case]):
        a = ours.loc[(key[0], key[1])].correct.astype(float)
        g = g.set_index("id").loc[a.index]
        diff, low, high, p = paired_bootstrap(a - g.correct.astype(float), g.patient, rng)
        out.append({"compared_with": setup, **dict(zip(case, key)), "n": len(a), "ours_correct": a.mean(), "other_correct": g.correct.mean(),
                    "difference": diff, "low": low, "high": high, "p": p})
    t = pd.DataFrame(out)
    t["p_holm"] = holm(list(t.p))
    t.to_csv(RESULTS / "table_records_magneto_tests.csv", index=False)
    sure = t.p_holm < 0.05
    print(t.assign(better=sure & (t.difference > 0), worse=sure & (t.difference < 0), unclear=~sure).groupby("compared_with")[["better", "unclear", "worse"]].sum().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("ablate", "closed", "score", "tests", "records"):
        p.add_argument(f"--{name}", action="store_true")
    args = p.parse_args()
    for name in ("ablate", "closed", "score", "tests", "records"):
        if getattr(args, name):
            globals()[name]()
