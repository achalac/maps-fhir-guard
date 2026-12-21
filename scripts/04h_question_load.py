"""Step 4h. What MAPS costs the person who answers, and how the search grows with the number of columns. No LLM needed.

  python scripts/04h_question_load.py             results/table_questions.csv: questions, unanswered, answered, answered with mistakes
  python scripts/04h_question_load.py --time      results/table_search_time.csv: seconds per table with extra columns
"""
import argparse
import random
import sys
import time
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import schema_map
from fhirguard.common import CONFIG, RESULTS, read_jsonl

step4c = import_module("scripts.04c_map_layouts")
MISTAKES = (0.0, 0.05, 0.10, 0.20)          # share of questions answered wrongly
WIDTHS = (0, 20, 60, 140)                   # extra columns next to the 19 columns of the MIMIC laboratory table


def questions():
    t = pd.read_csv(RESULTS / "table_layouts.csv")
    t = t[t.setup == "MAP + search"].copy()
    t["asked"] = t.questions > 0
    rows = []
    for name, g in [*t.groupby("model"), *t.groupby("dataset"), ("all", t)]:
        row = {"group": name, "layouts": len(g), "asked": int(g.asked.sum()), "asked_right_map": int((g.asked & ~g.bad_map).sum()),
               "asked_wrong_map": int((g.asked & g.bad_map).sum()), "questions": int(g.questions.sum()), "wrong_unanswered": int(g.bad_map.sum())}
        for e in MISTAKES:
            # Worst case: one wrong answer spoils the map. So a map is right only if every one of its questions was answered correctly.
            right = (~g.bad_after_answers) * (1 - e) ** g.questions
            row[f"wrong_answered_{e:.0%}_mistakes"] = round(len(g) - right.sum(), 1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "table_questions.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    options = pd.Series([len(c) for m in read_jsonl(RESULTS / "layouts/search.jsonl") if m["setup"] == "MAP + search" for c in m["ties"].values()])
    print("alternatives per question:", options.value_counts().sort_index().to_dict())


def search_time():
    records, train = step4c.load_records("mimic", "known", split="test")
    records, rows = [r for r in records if r["type"] == "lab"], []
    maps = [m for m in read_jsonl(RESULTS / "layouts/qwen7b.jsonl") if (m["setup"], m["dataset"], m["type"], m["style"]) == ("MAP", "mimic", "lab", "renamed")]
    for extra in WIDTHS:
        for m in maps[:3]:
            rng, table = random.Random(f"{CONFIG['seed']}:{extra}"), [step4c.layout(r, m["style"], m["draw"]) for r in records]
            for r in table:                  # unrelated numbers, as in a wide export
                next(iter(r["source"].values())).update({f"extra_{i}": str(rng.randint(1, 10 ** 8)) for i in range(extra)})
            start = time.process_time()
            columns, ties = schema_map.search(table, m["column_map"], train)
            rows.append({"columns": len(schema_map.flatten(table[0])), "draw": m["draw"], "cpu_seconds": round(time.process_time() - start, 1),
                         "wrong_map": step4c.wrong_records(table, columns)[0] > step4c.WRONG_MAP * len(table), "questions": len(ties)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "table_search_time.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--time", action="store_true")
    search_time() if p.parse_args().time else questions()
