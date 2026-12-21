"""Step 4d. Published schema matchers on the same layouts as step 4c, as baselines for MAPS.

  Magneto        retriever and bipartite step of the authors' package (PVLDB 2025), no LLM
  Magneto + LLM  the authors' reranking prompt and parser, answered by one of our models
  COMA           classic matcher with names and values (Valentine package)
  ... + search   our check-guided search started from their map instead of the LLM's

The matchers get the whole unlabelled table as source (MAP sees five rows) and the training rows in the known layout as target.
A matcher scores column pairs. Here every target field takes one source column from these scores.
How target columns are named, and how pairs are chosen, is picked on the PILOT layouts only (choice.json) and then used unchanged.

  FG_SAMPLE=pilot python scripts/04d_matchers.py --retrieve       then --rerank qwen7b, --rerank llama8b, --choose
  python scripts/04d_matchers.py --retrieve                       then --rerank <model>, --search, --score
  python scripts/04d_matchers.py --records                        Magneto's maps for the tables of the record-level runs (04_convert --setup MAGNETO)
"""
import argparse
import importlib.util
import json
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import llm, schema_map
from fhirguard.common import CONFIG, ROOT, SAMPLE, RESULTS, read_jsonl, write_jsonl
from fhirguard.stats import holm, mcnemar

step4c = import_module("scripts.04c_map_layouts")
PILOT = SAMPLE == "pilot"
DRAWS = list(step4c.DRAWS)[:5] if PILOT else step4c.DRAWS
FOLDER, CHOICE = RESULTS / "matchers", ROOT / "results/pilot/matchers/choice.json"
HEADERS = {"key": lambda key, text: key, "meaning": lambda key, text: text, "both": lambda key, text: f"{key} {text}"}
PICKS = ("best", "one to one")
INFO = ("dataset", "type", "style", "draw")
COMA_ROWS = 100
CONDITIONS = {"synthea": ["known", "drifted", "legacy", "headerless"], "mimic": ["known", "drifted", "legacy", "wide", "headerless"]}
WORKERS = 4


@lru_cache(None)
def tables(dataset):
    """Test records and training rows of one dataset, in the known layout."""
    records, train = step4c.load_records(dataset, "known", split="test")
    return records, train


@lru_cache(64)
def test_table(dataset, rtype, style, draw):
    return [step4c.layout(r, style, draw) for r in tables(dataset)[0] if r["type"] == rtype]


def layouts():
    return [(d, t, s, n) for d, t in schema_map.TARGETS for s in step4c.STYLES for n in DRAWS]


def frames(dataset, rtype, style, draw, header):
    """(source table, target table, {target column name: field})"""
    return frame_pair(test_table(dataset, rtype, style, draw), dataset, rtype, header)


def frame_pair(records, dataset, rtype, header):
    source = pd.DataFrame([schema_map.flatten(r) for r in records]).fillna("").astype(str)
    fields = schema_map.TARGETS[dataset, rtype][1]
    names = {HEADERS[header](k, v): k for k, v in fields.items()}
    rows = [schema_map.flatten(r) for r in tables(dataset)[1] if r["type"] == rtype]
    return source, pd.DataFrame([{n: str(row.get(k) or "") for n, k in names.items()} for row in rows]), names


def choice():
    return json.loads(CHOICE.read_text(encoding="utf-8"))


def headers(setup):
    return list(HEADERS) if PILOT else [choice()[setup]["header"]]


# ---------- the matchers ----------
def magneto(jobs):
    import magneto.magneto as package
    from magneto.utils.utils import get_samples
    matcher = lru_cache(None)(lambda: package_matcher(params=package.Magneto.DEFAULT_PARAMS))
    package_matcher = package.EmbeddingMatcher
    package.EmbeddingMatcher = lambda params: matcher()          # load the embedding model once, not once per table
    for info, header in jobs:
        np.random.seed(CONFIG["seed"])
        source, target, names = frames(*info, header)
        found = package.Magneto().get_matches(source, target)
        yield {**dict(zip(INFO, info)), "setup": "Magneto", "header": header, "names": names,
               "scores": [[s[1], t[1], float(v)] for (s, t), v in found.items()],
               "source_values": {c: get_samples(source[c], 10) for c in source},
               "target_values": {c: get_samples(target[c], 10) for c in target}}


def records():
    """One map per record-level table: the same test records and layouts as 04_convert.py."""
    import magneto.magneto as package
    best, out = choice()["Magneto"], []
    for dataset, conditions in CONDITIONS.items():
        for condition in conditions:
            found = step4c.load_records(dataset, condition, split="test")[0]
            for rtype in sorted({r["type"] for r in found}):
                np.random.seed(CONFIG["seed"])
                source, target, names = frame_pair([r for r in found if r["type"] == rtype], dataset, rtype, best["header"])
                scores = [[s[1], t[1], float(v)] for (s, t), v in package.Magneto().get_matches(source, target).items()]
                out.append({"dataset": dataset, "condition": condition, "type": rtype,
                            "column_map": column_map({"names": names, "scores": scores}, best["pick"])})
                print(out[-1], flush=True)
    write_jsonl(FOLDER / "records.jsonl", out)


def coma(job):
    from valentine import valentine_match
    from valentine.algorithms import Coma
    info, header = job
    source, target, names = frames(*info, header)
    source, target = source[::max(1, len(source) // COMA_ROWS)], target[::max(1, len(target) // COMA_ROWS)]
    found = valentine_match(source, target, Coma(use_instances=True), "source", "target")
    return {**dict(zip(INFO, info)), "setup": "COMA", "header": header, "names": names,
            "scores": [[s[1], t[1], float(v)] for (s, t), v in found.items()]}


def retrieve():
    chosen = lambda setup: [(i, h) for i in layouts() for h in headers(setup)]
    both = {h for s in ("Magneto", "Magneto + LLM") for h in headers(s)}
    rows = list(magneto([(i, h) for i in layouts() for h in sorted(both)]))
    write_jsonl(FOLDER / "magneto.jsonl", rows)
    with ProcessPoolExecutor(WORKERS) as pool:
        write_jsonl(FOLDER / "coma.jsonl", list(pool.map(coma, chosen("COMA"), chunksize=4)))


def authors_reranker(model):
    """The authors' LLMReranker, unchanged. Only its call to a paid API is sent to our own model server."""
    def completion(model, messages, **_):
        text = llm.chat(model, messages)["text"]
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
    sys.modules["litellm"] = types.SimpleNamespace(completion=completion)
    folder = Path(importlib.util.find_spec("magneto").submodule_search_locations[0])
    spec = importlib.util.spec_from_file_location("llm_reranker", folder / "llm_reranker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LLMReranker(llm_model=model)


def rerank(model):
    reranker, keep = authors_reranker(model), headers("Magneto + LLM")

    def one(row):
        first = {}
        for s, t, v in row["scores"]:
            first.setdefault(s, []).append((t, v))
        found = reranker.rematch(None, None, row["source_values"], row["target_values"], first)
        old = {(s, t): v for s, t, v in row["scores"]}           # equal LLM scores are ordered by Magneto's own score
        scores = [[s, t, v + 1e-3 * old[s, t]] for s, pairs in found.items() for t, v in pairs if (s, t) in old]
        return {**{k: row[k] for k in (*INFO, "header", "names")}, "setup": "Magneto + LLM", "model": model, "scores": scores}
    rows = [r for r in read_jsonl(FOLDER / "magneto.jsonl") if r["header"] in keep]
    write_jsonl(FOLDER / f"rerank_{model}.jsonl", step4c.parallel(one, rows, f"rerank {model}"))


# ---------- from scores to column maps ----------
def column_map(row, pick):
    fields, columns = list(row["names"].values()), list(dict.fromkeys(s for s, _, _ in row["scores"]))
    score = np.zeros((len(fields), max(len(columns), 1)))
    for s, t, v in row["scores"]:
        score[fields.index(row["names"][t]), columns.index(s)] = v
    pairs = zip(*linear_sum_assignment(score, maximize=True)) if pick == "one to one" else enumerate(score.argmax(axis=1))
    best = {fields[i]: columns[j] for i, j in pairs if score[i, j] > 0}
    return {f: best.get(f) for f in fields}


def wrong_map(job):
    """(layout, number of wrong records, table size) for one map."""
    info, columns = job
    table = test_table(*info)
    return step4c.wrong_records(table, columns)[0], len(table)


def scored():
    return [r for p in sorted(FOLDER.glob("*.jsonl")) if p.stem not in ("maps", "records") for r in read_jsonl(p)]


def choose():
    """Pilot only: the header and the pick with the fewest wrong maps, per setup. All models share one choice."""
    jobs = [(r, pick) for r in scored() for pick in PICKS]
    jobs = [(r, pick) for r, pick in jobs if r["setup"] != "Magneto" or pick == PICKS[1]]    # its bipartite step is already one to one
    with ProcessPoolExecutor(WORKERS) as pool:
        results = pool.map(wrong_map, [(tuple(r[k] for k in INFO), column_map(r, pick)) for r, pick in jobs], chunksize=8)
        table = pd.DataFrame([{"setup": r["setup"], "header": r["header"], "pick": pick, "model": r.get("model", "none"),
                               "wrong_map": wrong > step4c.WRONG_MAP * n} for (r, pick), (wrong, n) in zip(jobs, results)])
    table = table.groupby(["setup", "header", "pick"]).wrong_map.agg(["sum", "size"]).reset_index()
    print(table.to_string(index=False))
    table.to_csv(FOLDER / "choice.csv", index=False)
    best = table.sort_values(["setup", "sum"], kind="stable").groupby("setup").first()
    CHOICE.write_text(json.dumps(best[["header", "pick"]].to_dict("index"), indent=1), encoding="utf-8")
    print(CHOICE.read_text(encoding="utf-8"))


def maps():
    """One column map per layout and matcher, with the settings chosen on the pilot."""
    best = choice()
    return [{"model": r.get("model", "none"), **{k: r[k] for k in ("setup", *INFO)}, "column_map": column_map(r, best[r["setup"]]["pick"])}
            for r in scored() if r["header"] == best[r["setup"]]["header"]]


def search_one(m):
    info = tuple(m[k] for k in INFO)
    columns, ties = schema_map.search(test_table(*info), m["column_map"], tables(m["dataset"])[1])
    return {**m, "setup": m["setup"] + " + search", "column_map": columns, "ties": ties}


def search():
    found = maps()
    with ProcessPoolExecutor(WORKERS) as pool:
        repaired = list(step4c.step4.tqdm(pool.map(search_one, found, chunksize=2), total=len(found)))
    write_jsonl(FOLDER / "maps.jsonl", found + repaired)


def score_one(m):
    table = test_table(*(m[k] for k in INFO))
    wrong, fields, severe = step4c.wrong_records(table, m["column_map"])
    ties = m.get("ties", {})
    caught = schema_map.check(table, m["column_map"], tables(m["dataset"])[1])[0] > step4c.WRONG_MAP * len(table)
    bad = wrong > step4c.WRONG_MAP * len(table)
    asked = all(set(ties) & set(step4c.TARGETS_OF.get(f, ())) for f in fields)
    return {**{k: m[k] for k in ("model", "setup", *INFO)}, "n": len(table), "wrong": wrong, "severe": severe, "wrong_fields": " ".join(fields),
            "bad_map": bad, "caught": caught, "unannounced": bad and not caught and not asked, "questions": len(ties)}


def score():
    """results/table_matchers.csv (one row per map) and table_matcher_tests.csv (MAPS against every matcher, same layouts)."""
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame(pool.map(score_one, read_jsonl(FOLDER / "maps.jsonl"), chunksize=4))
    table.to_csv(RESULTS / "table_matchers.csv", index=False)
    print(table.pivot_table(index=["setup", "model"], columns="style", values="bad_map", aggfunc="sum", margins=True).to_string())
    ours = pd.read_csv(RESULTS / "table_layouts.csv")
    ours, rows = ours[ours.setup == "MAP + search"], []
    for (setup, model), g in table.groupby(["setup", "model"]):
        for mine in ([model] if model != "none" else sorted(ours.model.unique())):      # same LLM; without an LLM, against each MAPS
            a, b = ours[ours.model == mine].set_index(list(INFO)).bad_map, g.set_index(list(INFO)).bad_map
            b = b[a.index]
            rows.append({"MAPS_model": mine, "baseline": setup, "baseline_model": model, "layouts": len(a), "wrong_map_MAPS": int(a.sum()),
                         "wrong_map_baseline": int(b.sum()), "only_MAPS_right": int((~a & b).sum()), "only_baseline_right": int((a & ~b).sum()),
                         "p": mcnemar(~a, ~b)})
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
    pd.DataFrame(rows).to_csv(RESULTS / "table_matcher_tests.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rerank", metavar="MODEL", choices=list(CONFIG["models"]))
    for name in ("retrieve", "choose", "search", "score", "records"):
        p.add_argument(f"--{name}", action="store_true")
    args = p.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.rerank:
        rerank(args.rerank)
    for name in ("retrieve", "choose", "search", "score", "records"):
        if getattr(args, name):
            globals()[name]()
