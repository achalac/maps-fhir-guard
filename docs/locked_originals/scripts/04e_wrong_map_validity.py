"""Step 4e. Would the HL7 validator notice a wrong column map?

For every wrong MAP map, 20 evenly spaced test records are converted and checked. Output: results/table_wrong_map_validity.csv
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import schema_map, scoring
from fhirguard.common import RESULTS, read_jsonl
from fhirguard.fields import extract
from fhirguard.validator import validate

step4c = import_module("scripts.04c_map_layouts")
KEY, ROWS = ["model", "dataset", "type", "style", "draw"], 20


def main():
    table = pd.read_csv(RESULTS / "table_layouts.csv")
    wrong_maps = set(map(tuple, table[(table.setup == "MAP") & table.bad_map][KEY].values))
    test = {d: step4c.load_records(d, "known", split="test")[0] for d in ("mimic", "synthea")}
    rows, outputs, seen = [], [], {}
    for model in ("llama8b", "qwen7b", "qwen32b"):
        for m in read_jsonl(RESULTS / "layouts" / f"{model}.jsonl"):
            key = tuple(m[k] for k in KEY)
            if m["setup"] != "MAP" or key not in wrong_maps:
                continue
            records = [r for r in test[m["dataset"]] if r["type"] == m["type"]]
            for i in range(ROWS):
                record = step4c.layout(records[i * len(records) // ROWS], m["style"], m["draw"])
                output = schema_map.generate(record, m["column_map"])["output"]
                text = json.dumps(output, sort_keys=True)
                if text not in seen:                                  # the same output is validated once
                    seen[text] = len(outputs)
                    outputs.append(output)
                flat = extract(output, record["type"]) if output else None
                wrong = bool(scoring.compare(record["ref"], flat, record["type"])) if flat else True
                rows.append([*key, seen[text], flat is not None, wrong])
    passed = [not errors for errors in validate(outputs)]
    df = pd.DataFrame(rows, columns=[*KEY, "output", "converted", "wrong"])
    df["valid"] = df.output.map(lambda i: passed[i]) & df.converted
    summarise(df)


def summarise(df):
    """One row per wrong map: wrong records in the sample, and how many of them pass the validator."""
    maps = df[df.wrong].groupby(KEY).valid.agg(wrong_records="size", wrong_but_valid="sum").reset_index()
    maps.to_csv(RESULTS / "table_wrong_map_validity.csv", index=False)
    by_model = maps.groupby("model")[["wrong_records", "wrong_but_valid"]].sum()
    print(by_model.assign(share=by_model.wrong_but_valid / by_model.wrong_records))
    print("all maps:", maps.wrong_but_valid.sum() / maps.wrong_records.sum())


if __name__ == "__main__":
    main()
