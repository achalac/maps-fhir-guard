"""Step 7. Paper tables and figures from the scored runs.

Test patients only. Output: results/table_tests.csv (MAPS against every method, patient bootstrap + Holm),
results/table_methods.csv, results/table_concentration.csv, results/figures/*.pdf and *.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard import scoring
from fhirguard.common import CONFIG, PROCESSED, RESULTS, read_jsonl
from fhirguard.stats import holm, paired_bootstrap

SEVERITY_COLORS = {"minor": "#84b9f3", "moderate": "#257de0", "severe": "#0e3d7e"}   # one hue, light to dark
OURS = "MAPS"
LAYOUT_COLORS = ["#b9b9b9", "#84b9f3", "#257de0", "#0e3d7e"]       # plain LLM map in grey, then the repairs
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name):
    folder = RESULTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def paired_tests(df):
    """Record accuracy of MAPS against every other method with the same model and layout (patient bootstrap, Holm over all tests)."""
    rng, rows = np.random.default_rng(CONFIG["seed"]), []
    for (dataset, condition, model), g in df[df.model != "none"].groupby(["dataset", "condition", "model"]):
        wide = g.pivot(index=["id", "patient"], columns="setup", values="correct").astype(float)
        for other in wide.columns.drop(OURS):
            diff, low, high, p = paired_bootstrap(wide[OURS] - wide[other], wide.index.get_level_values("patient"), rng)
            rows.append({"dataset": dataset, "condition": condition, "model": model, "baseline": other, "n": len(wide),
                         "ours_correct": wide[OURS].mean(), "baseline_correct": wide[other].mean(),
                         "difference": diff, "low": low, "high": high, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(list(table.p))
    table.to_csv(RESULTS / "table_tests.csv", index=False)
    sure = table.p_holm < 0.05
    print(table.assign(better=sure & (table.difference > 0), worse=sure & (table.difference < 0), unclear=~sure)
          .groupby("baseline")[["better", "unclear", "worse"]].sum().to_string())


def methods(df):
    """One row per method: the mean over the same 18 cases (dataset, layout, model), each case counted once.

    The severity columns are the sensitivity analyses of the protocol: author-set levels moved one step up and down,
    and severe errors only (loss 1 for severe, 0 for the rest).
    """
    df = df[df.model != "none"].assign(severe=lambda d: d.severity == "severe")
    for name, step in (("up", 1), ("down", -1)):
        level = df.errors.map(lambda e: scoring.shifted_severity(e, step))
        df[f"loss_{name}"], df[f"severe_{name}"] = level.map(scoring.WEIGHTS), level == "severe"
    columns = ["valid", "correct", "silent_error", "loss", "loss_up", "loss_down", "severe", "severe_up", "severe_down"]
    cases = df.groupby(["setup", "dataset", "condition", "model"])[columns].mean()
    table = cases.groupby("setup").mean()
    table.insert(0, "cases", cases.groupby("setup").size())
    table.sort_values("correct", ascending=False).to_csv(RESULTS / "table_methods.csv")
    print(table.round(4).sort_values("correct", ascending=False).to_string())


def concentration(df, contexts):
    """Share of severe errors in the top 10% of patients, and error rate by number of medications."""
    rows = []
    for run, g in df[df.valid].groupby("run"):
        severe = (g.severity == "severe").groupby(g.patient).sum().sort_values(ascending=False)
        top = severe.head(max(1, round(len(severe) * 0.1))).sum()
        meds = g.patient.map(lambda p: contexts[p]["n_medications"])
        complex_patient = meds > meds.median()
        rows.append({"run": run, "severe_errors": int(severe.sum()),
                     "share_in_top_10pct_patients": top / severe.sum() if severe.sum() else None,
                     "error_rate_fewer_medications": g.silent_error[~complex_patient].mean(),
                     "error_rate_more_medications": g.silent_error[complex_patient].mean()})
    pd.DataFrame(rows).to_csv(RESULTS / "table_concentration.csv", index=False)


def figure_gap(df):
    """Silent errors per 1,000 records, by severity. Mean over the same 18 cases for every method that uses an LLM."""
    df = df[df.model != "none"]
    cases = pd.DataFrame({level: (df.severity == level) & df.valid for level in SEVERITY_COLORS}).groupby(
        [df.setup, df.dataset, df.condition, df.model]).mean()
    share = cases.groupby("setup").mean() * 1000
    share = share.loc[share.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(share) + 1.1))
    left = 0
    for level, color in SEVERITY_COLORS.items():
        ax.barh(share.index, share[level], left=left, color=color, height=0.6, label=level, edgecolor="white", linewidth=1.5)
        left = left + share[level]
    for y, total in enumerate(left):
        ax.text(total + 5, y, f"{total:.1f}" if total < 1 else f"{total:.0f}", va="center")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Silent errors per 1,000 records (valid FHIR, but wrong)")
    ax.legend(title="Worst severity in record", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "silent_error_gap")


def figure_layouts():
    """Primary outcome: wrong column maps per naming style, for the LLM map alone and after each repair."""
    table = pd.read_csv(RESULTS / "table_layouts.csv")
    styles, setups = list(table["style"].unique()), ["MAP", "MAP + look again", "MAPR", "MAP + search"]
    models = [m for m in table.model.unique() if m != "none"]
    count = table.groupby(["model", "setup", "style"]).bad_map.sum()
    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 2.7), sharey=True)
    for ax, model in zip(axes, models):
        wrong = pd.DataFrame({s: [count[model, s, t] for t in styles] for s in setups}, index=styles)
        for i, setup in enumerate(setups):
            at = [y + (i - 1.5) * 0.2 for y in range(len(styles))]
            ax.barh(at, wrong[setup], height=0.17, color=LAYOUT_COLORS[i], label="MAPS (ours)" if setup == "MAP + search" else setup)
            for y, n in zip(at, wrong[setup]):
                ax.text(n + 2, y, int(n), va="center", fontsize=7)
        ax.set(title=model, xlim=(0, 118), xlabel="Wrong maps of 100", yticks=range(len(styles)), yticklabels=styles)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout()
    save(fig, "wrong_maps")


def figure_control(path):
    """Observed loss against the target, and the review workload it costs."""
    table = pd.read_csv(path)
    g = table[table.variant == "all layers"]
    simulated = " (simulated errors)" if "INJECT" in path.stem else ""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    limit = 100 * g.target.max() * 1.05
    a.plot([0, limit], [0, limit], color=MUTED, lw=1, ls="--", label="target")
    certified = g[g.accepted > 0]
    a.plot(100 * certified.target, 100 * certified.accepted_loss, "o-", color=BLUE, lw=2, ms=6, label="observed")
    a.legend(loc="lower right")
    a.set(xlabel="Target loss (%)", ylabel="Observed loss, accepted (%)", ylim=(0, limit))
    b.plot(100 * g.target, 100 * g.review_share, "o-", color=BLUE, lw=2, ms=6)
    b.set(xlabel="Target loss (%)", ylabel="Sent to review (%)", ylim=(0, 105))
    fig.suptitle(path.stem.replace("_control", "") + simulated, fontsize=9)
    fig.tight_layout()
    save(fig, path.stem)


def main():
    df = pd.DataFrame([r for f in sorted((RESULTS / "scored").glob("*.jsonl")) for r in read_jsonl(f)])
    df = df[(df.split == "test") & (df.setup != "INJECT")]
    short = {m["name"]: key for key, m in CONFIG["models"].items()}
    df["model"] = df.model.map(lambda m: short.get(m, m)).where(df.setup != "B1", "none")
    contexts = {c["patient"]: c for c in read_jsonl(PROCESSED / "patients.jsonl.gz")}
    paired_tests(df)
    methods(df)
    concentration(df, contexts)
    figure_gap(df)
    figure_layouts()
    for path in sorted((RESULTS / "guard").glob("*_control.csv")):
        figure_control(path)
    print("Tables and figures written to", RESULTS)


if __name__ == "__main__":
    main()
