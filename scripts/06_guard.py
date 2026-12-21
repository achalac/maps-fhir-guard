"""Step 6. FHIR-Guard: layer signals, calibrated risk controller and test of the guarantee (RQ3, RQ4).

Examples
  python scripts/06_guard.py --run synthea_known_GUARD_pilot
  python scripts/06_guard.py --run synthea_known_GUARD_pilot --test-run synthea_drifted_GUARD_pilot   (drift test)

Repair happens earlier (04_convert.py --setup GUARD) in the same way for every split, so
calibration and test records stay exchangeable.

Train split: risk score. Calibration split: threshold. Test split: reported numbers only.
"""
import argparse
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import risk
from fhirguard.common import CONFIG, RESULTS, read_jsonl
from fhirguard.fields import extract
from fhirguard.layers import lost_fields, run_layers

load_records = import_module("scripts.04_convert").load_records
ABLATIONS = {"all layers": ("l2", "l3", "l4"), "no layer 2": ("l3", "l4"), "no layer 3": ("l2", "l4"),
             "no layer 4": ("l2", "l3")}
# Accept/reject signals from earlier work, calibrated like ours but with every error counted the same (loss 0 or 1).
PRIOR = {"token confidence, unweighted": ("doubt",), "LLM judge, unweighted": ("judge",)}


class Run:
    """Records, outputs, layer signals and true losses of one scored run."""

    def __init__(self, name, second=None):
        runs = read_jsonl(RESULTS / "runs" / f"{name}.jsonl")
        scored = {r["id"]: r for r in read_jsonl(RESULTS / "scored" / f"{name}.jsonl")}
        records, train = load_records(runs[0]["id"].split("-")[0], runs[0]["condition"])
        records = {r["id"]: r for r in records}
        self.records = [records[r["id"]] for r in runs]
        rows = [scored[r["id"]] for r in runs]
        # Layer 4 compares with the second model's output and with any extra samples.
        other = {r["id"]: [r["output"]] for r in read_jsonl(RESULTS / "runs" / f"{second}.jsonl")} if second else {}
        lost = lost_fields(self.records, [extract(r["output"], rec["type"]) if r["output"] else None
                                          for rec, r in zip(self.records, runs)], train)
        self.signals = [run_layers(rec, out["output"], row["validator_errors"], other.get(out["id"], []) + out.get("samples", []), lost)
                        for rec, out, row in zip(self.records, runs, rows)]
        judged = RESULTS / "judge" / f"{name}.jsonl"
        p_yes = {r["id"]: r["p_yes"] for r in read_jsonl(judged)} if judged.exists() else {}
        for s, out in zip(self.signals, runs):
            s["doubt"], s["judge"] = 1 - (out.get("confidence") or 0), 1 - p_yes.get(out["id"], 0.5)
        self.has = {"doubt": any(r.get("confidence") for r in runs), "judge": bool(p_yes)}
        # Records blocked by the validator are never accepted, so their loss is never counted.
        self.severity = np.array([r["severity"] if r["valid"] else "blocked" for r in rows])
        self.loss = np.array([r["loss"] for r in rows])
        self.split = np.array([r["split"] for r in rows])

    def part(self, split):
        i = np.flatnonzero(self.split == split)
        return [self.signals[k] for k in i], self.loss[i], self.severity[i] == "severe"


def detection(run):
    """Precision and recall of each layer against the true errors, on valid test records."""
    rows, keep = [], (run.split == "test") & (run.severity != "blocked")
    truth = run.severity[keep] != "none"
    for name, flag in (("layer 2", lambda s: bool(s["l2"])), ("layer 3", lambda s: bool(s["l3"])),
                       ("layer 4", lambda s: s["l4"] > 0), ("any", lambda s: bool(s["l2"] or s["l3"] or s["l4"] > 0))):
        hit = np.array([flag(s) for s in run.signals])[keep]
        rows.append({"layer": name, "n": int(keep.sum()), "errors": int(truth.sum()), "flagged": int(hit.sum()),
                     "precision": (hit & truth).sum() / hit.sum() if hit.any() else None,
                     "recall": (hit & truth).sum() / truth.sum() if truth.any() else None,
                     "recall_severe": hit[run.severity[keep] == "severe"].mean() if (run.severity[keep] == "severe").any() else None})
    return rows


def control(source, target_run, use=("l2", "l3", "l4"), recalibrate=0, weighted=True):
    """Calibrate on one run, evaluate on the test split of another. One row per target level.

    The reported test loss is always severity-weighted, so all methods are compared on the same measure.
    """
    delta = CONFIG["risk"]["delta"]
    train_signals, train_loss, _ = source.part("train")
    scorer = risk.RiskScore(use).fit(train_signals, train_loss)
    cal_signals, cal_loss, _ = (target_run if recalibrate else source).part("calibration")
    if recalibrate:
        pick = np.random.default_rng(CONFIG["seed"]).permutation(len(cal_loss))[:recalibrate]
        cal_signals, cal_loss = [cal_signals[i] for i in pick], cal_loss[pick]
    test_signals, test_loss, test_severe = target_run.part("test")
    if not weighted:
        train_loss, cal_loss = (train_loss > 0).astype(float), (cal_loss > 0).astype(float)
        scorer.fit(train_signals, train_loss)
    train_scores, cal_scores, test_scores = map(scorer.score, (train_signals, cal_signals, test_signals))
    rows = []
    for target in CONFIG["risk"]["targets"]:
        t = risk.choose_threshold(train_scores, cal_scores, cal_loss, target, delta)
        rows.append({"target": target, "n_cal": len(cal_loss), **risk.evaluate(test_scores, test_loss, test_severe, t)})
    fixed = risk.evaluate(test_scores, test_loss, test_severe, 0.5)
    return rows, fixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run used for training and calibration")
    p.add_argument("--test-run", help="run used for testing (default: same run)")
    p.add_argument("--second-model", nargs=2, metavar=("THIS", "OTHER"),
                   help="Layer 4 compares with the same run of another model, e.g. qwen7b llama8b")
    args = p.parse_args()

    twin = lambda name: name.replace(*args.second_model) if args.second_model else None
    source = Run(args.run, twin(args.run))
    target_run = Run(args.test_run, twin(args.test_run)) if args.test_run else source
    name = args.run + (f"__on__{args.test_run}" if args.test_run else "")
    rows = []
    for label, use in ABLATIONS.items():
        result, fixed = control(source, target_run, use)
        rows += [{"variant": label, **r} for r in result]
        if label == "all layers":
            rows.append({"variant": "fixed threshold 0.5", **fixed})
    for label, use in PRIOR.items():
        if source.has[use[0]] and target_run.has[use[0]]:
            rows += [{"variant": label, **r} for r in control(source, target_run, use, weighted=False)[0]]
            rows += [{"variant": label.replace("unweighted", "weighted"), **r} for r in control(source, target_run, use)[0]]
    if args.test_run:
        for n in CONFIG["risk"]["recalibration_sizes"]:
            rows += [{"variant": f"recalibrated on {n}", **r} for r in control(source, target_run, recalibrate=n)[0]]

    out = RESULTS / "guard"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(detection(target_run)).to_csv(out / f"{name}_detection.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"{name}_control.csv", index=False)
    print(pd.read_csv(out / f"{name}_detection.csv").round(3).to_string(index=False))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
