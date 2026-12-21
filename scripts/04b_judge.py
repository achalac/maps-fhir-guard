"""Step 4b. LLM judge: the probability that a converted record is faithful to its source.

A prior-art accept/reject signal, used only for comparison with FHIR-Guard in step 6.
Use a judge from another model family than the converter.
Example: python scripts/04b_judge.py --run mimic_known_GUARD_qwen7b --model llama8b
"""
import argparse
import json
import math
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import convert, llm
from fhirguard.common import RESULTS, read_jsonl, write_jsonl

step4 = import_module("scripts.04_convert")


def p_yes(tokens):
    """P(yes) / (P(yes) + P(no)) from the alternatives of the first answer token."""
    mass = {"yes": 0.0, "no": 0.0}
    for t in tokens[0]["top_logprobs"] if tokens else []:
        word = t["token"].strip().lower()
        if word in mass:
            mass[word] += math.exp(t["logprob"])
    total = sum(mass.values())
    return mass["yes"] / total if total else 0.5


def judge(record, output, model):
    question = (convert.task_text(record) + "\n\nProposed FHIR resource:\n" + json.dumps(output, ensure_ascii=False)
                + "\n\nDo not convert anything. Is every identifier, code, value, unit and date in the proposed resource "
                  "correct for the source record? Answer with one word, yes or no.")
    reply = llm.chat(model, [{"role": "user", "content": question}], top_logprobs=10, max_tokens=1)
    return {"p_yes": p_yes(reply["tokens"]), "seconds": reply["seconds"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    runs = read_jsonl(RESULTS / "runs" / f"{args.run}.jsonl")
    records = {r["id"]: r for r in step4.load_records(runs[0]["id"].split("-")[0], runs[0]["condition"])[0]}
    rows = list(step4.parallel(lambda r: judge(records[r["id"]], r["output"], args.model), runs, f"judge {args.run}"))
    write_jsonl(RESULTS / "judge" / f"{args.run}.jsonl", [{"id": r["id"], "judge": args.model, **j} for r, j in zip(runs, rows)])


if __name__ == "__main__":
    main()
