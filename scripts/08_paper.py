"""Step 8. Every results table, every figure and every number in the text of the paper, made from the result files. Runs in seconds.

  python scripts/08_paper.py     writes results/paper/: table_*.csv, figure_*.png and .pdf, numbers.csv

numbers.csv has one line for each number quoted in the text: the section, what it is, and its value.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhirguard.common import RESULTS
from fhirguard.stats import holm

OUT = RESULTS / "paper"
MODELS = {"qwen7b": "Qwen2.5 7B", "llama8b": "Llama 3.1 8B", "qwen32b": "Qwen2.5 32B", "claude": "Claude Opus 5.5", "none": ""}
LLMS = ["qwen7b", "llama8b", "qwen32b"]
LAYOUT, CLUSTER = ["dataset", "type", "style", "draw"], ["dataset", "type", "style"]
INK, GRID, GREY, LIGHT, MID, DARK = "#222222", "#e6e6e6", "#b5b5b5", "#8fc1ee", "#2f7fd1", "#0b3a75"
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in INSTALLED), "font.size": 7, "axes.linewidth": 0.6, "hatch.linewidth": 0.6})
numbers = []


def read(name):
    t = pd.read_csv(RESULTS / name)
    return t.assign(model=t.model.fillna("none")) if "model" in t else t


def note(section, what, value):
    numbers.append({"section": section, "number": what, "value": value})


def table(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def arm(t, setup, model="none"):
    """Which layouts have a wrong map, for one method."""
    return t[(t.setup == setup) & (t.model == model)].set_index(LAYOUT).bad_map


def clusters(a, b):
    """Clusters (table type x naming style) in which a has fewer and more wrong maps than b, and the two-sided exact sign test."""
    x, y = (s.groupby(CLUSTER).sum() for s in (a, b[a.index]))
    better, worse = int((x < y).sum()), int((x > y).sum())
    return better, worse, binomtest(better, better + worse).pvalue if better + worse else 1.0


def fixed_broken(before, after):
    after = after[before.index]
    return int((before & ~after).sum()), int((~before & after).sum())


# ---------- main study ----------
def main_study():
    t, tests = read("table_layouts.csv"), read("table_layout_tests.csv").set_index(["setup", "model"])
    maps, search = t[t.setup == "MAP"], t[t.setup == "MAP + search"]
    sign = {m: clusters(arm(t, "MAP + search", m), arm(t, "MAP", m)) for m in LLMS}
    p = dict(zip(LLMS, holm([sign[m][2] for m in LLMS])))
    rows = []
    for setup in ("MAP", "MAP + look again", "MAPR", "MAP + search"):
        wrong = {m: int(arm(t, setup, m).sum()) for m in LLMS}
        rows.append({"method": "MAPS, LLM start" if setup == "MAP + search" else setup, **{MODELS[m]: wrong[m] for m in LLMS}, "sum": sum(wrong.values()),
                     **{f"{MODELS[m]} fixed / broken": "" if setup == "MAP" else "{} / {}".format(*fixed_broken(arm(t, "MAP", m), arm(t, setup, m))) for m in LLMS}})
    rows += [{"method": "clusters better / worse", **{MODELS[m]: f"{sign[m][0]} / {sign[m][1]}" for m in LLMS}},
             {"method": "p, sign test (Holm)", **{MODELS[m]: p[m] for m in LLMS}},
             {"method": "p, McNemar (Holm)", **{MODELS[m]: tests.p_holm["MAP + search", m] for m in LLMS}}]
    table("table_4_main_study", rows)

    s = "main study"
    note(s, "wrong maps before / after the search, of 1,200", f"{maps.bad_map.sum()} / {search.bad_map.sum()}")
    note(s, "plain maps wrong on MIMIC without column names", f"{maps[(maps.dataset == 'mimic') & (maps['style'] == 'no names')].bad_map.sum()} of 120")
    note(s, "wrong maps on Synthea after the search", int(search[search.dataset == "synthea"].bad_map.sum()))
    for style in ("renamed", "vendor names", "no names"):
        a, b = (int(x[(x.dataset == "mimic") & (x["style"] == style)].bad_map.sum()) for x in (maps, search))
        note(s, f"MIMIC, {style}: wrong maps before, after, reduction", f"{a}, {b}, {1 - b / a:.0%}")
    a, b = (int(x[(x.model == "qwen32b") & (x["style"] == "vendor names")].bad_map.sum()) for x in (maps, search))
    note(s, "Qwen2.5 32B, vendor names: wrong maps before / after", f"{a} / {b}")
    note(s, "layouts without names, wrong maps of 100: random start", int(t[t.setup == "search only"].bad_map.sum()))
    for m in LLMS:
        note(s, f"layouts without names, wrong maps of 100: {MODELS[m]} start", int(search[(search.model == m) & (search["style"] == "no names")].bad_map.sum()))

    s, right = "questions", search[~search.bad_map]
    note(s, "maps still wrong: all / flagged by the checks / without a question on a wrong field",
         f"{search.bad_map.sum()} / {(search.bad_map & search.caught).sum()} / {(search.bad_map & ~search.asked_about_every_wrong_field).sum()}")
    note(s, "correct maps with a question / all correct maps", f"{(right.questions > 0).sum()} / {len(right)}")
    note(s, "questions / layouts with a question / most on one layout", f"{search.questions.sum()} / {(search.questions > 0).sum()} / {search.questions.max()}")
    for d in ("mimic", "synthea"):
        g = search[search.dataset == d]
        note(s, f"{d} layouts with a question / all", f"{(g.questions > 0).sum()} / {len(g)}")
    q = read("table_questions.csv").set_index("group").loc["all"]
    table("table_11_questions", [{"questions": "no search, no questions (MAP)", "wrong maps": int(maps.bad_map.sum())},
                                {"questions": "unanswered", "wrong maps": q.wrong_unanswered},
                                *[{"questions": f"{e} of answers wrong, worst case", "wrong maps": q[f"wrong_answered_{e}_mistakes"]} for e in ("0%", "5%", "10%", "20%")]])
    per_map = lambda e: sum(1 - (not b) * (1 - e) ** n for b, n in zip(search.bad_after_answers, search.questions))
    note(s, "share of wrong answers at which answering is no better than not answering", f"{next(e for e in range(100) if per_map(e / 100) >= search.bad_map.sum()) - 1}% to "
         f"{next(e for e in range(100) if per_map(e / 100) >= search.bad_map.sum())}%")


def matchers():
    m, t = read("table_matchers.csv"), read("table_layouts.csv")
    starts = [("COMA", "none"), ("Magneto", "none"), *[("Magneto + LLM", x) for x in LLMS]]
    rows = []
    for source, start, model in [*[(m, *s) for s in starts], *[(t, "MAP", x) for x in LLMS]]:
        a, b = arm(source, start, model), arm(source, start + " + search", model)
        rows.append({"starting map": f"{'LLM' if start == 'MAP' else start.replace(' + LLM', '')} {MODELS[model]}".strip(), "alone": int(a.sum()),
                     "with our search": int(b.sum()), "fixed / broken": "{} / {}".format(*fixed_broken(a, b))})
    table("table_5_starting_maps", rows)
    tests = []
    for ours in LLMS:                                   # MAPS with the LLM start against each matcher, alone and with our search
        for setup, model in [("COMA", "none"), ("Magneto", "none"), ("Magneto + LLM", ours)]:
            for s in (setup, setup + " + search"):
                better, worse, p = clusters(arm(t, "MAP + search", ours), arm(m, s, model))
                tests.append({"MAPS, LLM start": ours, "against": s, "its model": model, "clusters better": better, "clusters worse": worse, "p": p})
    for row, p in zip(tests, holm([x["p"] for x in tests])):
        row["p_holm"] = p
    table("tests_starting_maps", tests)
    x = pd.DataFrame(tests)
    p = lambda mask: x[mask].p_holm
    s = "starting maps"
    note(s, "MAPS (LLM start) against COMA alone: largest p", round(p(x.against == "COMA").max(), 4))
    note(s, "MAPS (LLM start) against Magneto alone, with or without LLM: smallest p", round(p(x.against.isin(["Magneto", "Magneto + LLM"])).min(), 4))
    note(s, "Magneto start against LLM start: clusters better", " ".join(map(str, sorted(x[x.against == "Magneto + search"]["clusters worse"]))))
    note(s, "Magneto start against LLM start: smallest p", round(p(x.against == "Magneto + search").min(), 4))
    left = m[(m.setup == "Magneto + search") & m.bad_map]
    note(s, "Magneto start, wrong maps left: wrong records each / flagged / table", f"{sorted(set(left.wrong))} of {sorted(set(left.n))} / {left.caught.sum()} / {sorted(set(left.dataset + ' ' + left.type + ', ' + left['style']))}")


# ---------- confirmation study ----------
def confirmation():
    t, tests = read("confirm/table_confirm.csv"), read("confirm/table_confirm_tests.csv")
    ours = arm(t, "Magneto + search")
    rows = [{"group": "ours", "method": "MAPS, Magneto start", "wrong maps": int(ours.sum()), "layouts": len(ours)}]
    for r in tests.itertuples():
        rows.append({"group": r.family, "method": f"{r.compared_with} {MODELS[r.model]}".strip(), "wrong maps": r.wrong_other, "layouts": r.layouts,
                     "MAPS on the same layouts": r.wrong_ours, "clusters MAPS better": r.clusters_better, "clusters MAPS worse": r.clusters_worse,
                     "p (Holm)": r.p_sign_holm, "p McNemar (Holm)": r.p_mcnemar_holm})
    table("table_6_confirmation", [r for r in rows if r["group"] != "ablations"])
    table("table_7_ablation", [r for r in rows if r["group"] in ("ours", "ablations") or r["method"] == "Magneto"])
    s = "confirmation study"
    prior = tests[tests.family == "prior work"]
    note(s, "prior methods compared / with p below 0.05 / largest p", f"{len(prior)} / {(prior.p_sign_holm < 0.05).sum()} / {prior.p_sign_holm.max():.2g}")
    note(s, "clusters in which a prior method is better than MAPS", int(prior.clusters_worse.sum()))
    for start, model in [("Magneto", "none"), ("COMA", "none"), *[(x, m) for x in ("Magneto + LLM", "MAP") for m in LLMS]]:
        note(s, f"{start} {MODELS[model]}: maps fixed / broken by the search", "{} / {}".format(*fixed_broken(arm(t, start, model), arm(t, start + " + search", model))))
    g = t[t.setup == "Magneto + search"]
    left, right = g[g.bad_map], g[~g.bad_map]
    note(s, "MAPS, wrong maps left, by table and wrong field", left.groupby(["dataset", "type", "wrong_fields"]).size().to_dict())
    note(s, "MAPS, wrong maps left: with a question on every wrong field / wrong after correct answers", f"{left.asked_about_every_wrong_field.sum()} / {g.bad_after_answers.sum()}")
    note(s, "MAPS, correct maps with a question / all correct maps", f"{(right.questions > 0).sum()} / {len(right)}")


# ---------- other analyses ----------
def external():
    t, rows = read("table_external.csv"), []
    for m in [*LLMS, "claude"]:
        row = {"starting map": MODELS[m]}
        if m == "claude":
            g = t[(t.source == "layout study") & (t.model == m)]
            a, b = g.bad_before.sum(), g.bad_after.sum()
        else:
            g = read("table_layouts.csv").query("model == @m and draw < 105")
            a, b = (g[g.setup == s].bad_map.sum() for s in ("MAP", "MAP + search"))
        row["main-study layouts (of 100)"] = f"{a} -> {b}"
        for style in ("OMOP names", "no names"):
            g = t[(t.source == "OMOP") & (t.model == m) & (t["style"] == style)]
            row[f"OMOP table, {style} (of 20)"] = f"{g.bad_before.sum()} -> {g.bad_after.sum()}" if len(g) else ""
        rows.append(row)
    table("table_9_external", rows)
    o, s = t[t.source == "OMOP"], "external table"
    opened = o[o.model != "claude"]
    note(s, "open models: wrong before / after / maps", f"{opened.bad_before.sum()} / {opened.bad_after.sum()} / {len(opened)}")
    note(s, "still wrong, only the test name", int((o[o.bad_after].fields_after == "name").sum()))
    note(s, "maps flagged / questions per map / wrong after correct answers", f"{o.flagged.sum()} of {len(o)} / {o.questions.mean():.1f} / {o.bad_after_answers.sum()}")
    d, r = read("table_dictionary.csv"), read("table_dictionary_records.csv")
    for name, g in d.groupby("dictionary"):
        note("smaller dictionary", f"{name}: wrong before / after / broken / without a question", " / ".join(str(int(g[c].sum())) for c in ("wrong_before", "wrong_after", "broken", "unannounced")))
        note("smaller dictionary", f"{name}: records correct after the search (%)", round(r[r.dictionary == name].correct_after.mean(), 1))


def secondary():
    """Secondary analyses added later (scripts/04j_secondary.py): Tables VIII, X and the Magneto columns of Table XI."""
    c = read("secondary/cutoffs.csv").fillna({"model": "none"})
    limits = [k for k in c.columns if k.startswith("wrong maps")]
    rows = []
    for study, setup, name in (("main study", "MAP", "MAP, three models"), ("main study", "MAP + search", "MAPS, LLM start, three models"),
                               ("main study", "Magneto", "Magneto"), ("main study", "Magneto + search", "MAPS, Magneto start"),
                               ("confirmation", "COMA", "COMA"), ("confirmation", "Magneto", "Magneto"), ("confirmation", "Magneto + search", "MAPS, Magneto start")):
        g = c[(c.study == study) & (c.setup == setup)]
        rows.append({"study": study, "method": name, **{k.replace("wrong maps, more than ", "> ").replace(" of records", ""): int(g[k].sum()) for k in limits}})
    table("table_8_cutoffs", rows)
    d = read("secondary/dictionary_seeds_summary.csv")             # 20 random draws of the removed codes
    table("table_10_dictionary_magneto", d.to_dict("records"))
    d = read("secondary/dictionary_magneto.csv")
    d["order"] = d.dictionary.str.extract(r"(\d+)").astype(int)
    table("table_10_dictionary_magneto_first_draw", d.sort_values("order", ascending=False).drop(columns="order").to_dict("records"))
    q = read("secondary/questions_magneto.csv")
    table("table_11_questions_magneto", q[q.group == "all"].to_dict("records"))
    o, s = read("secondary/overlap_tests.csv"), "list-overlap baseline"
    for r in o.itertuples():
        note(s, f"{r.study}: wrong maps MAPS / baseline / clusters better / worse / p sign", f"{r.wrong_MAPS} / {r.wrong_list_overlap} / {r.clusters_better} / {r.clusters_worse} / {r.p_sign:.2g}")
    o, s = read("secondary/assignment_tests.csv"), "assignment baseline"
    for r in o.itertuples():
        note(s, f"{r.study}: wrong maps MAPS / baseline / clusters better / worse / p sign", f"{r.wrong_MAPS} / {r.wrong_assignment} / {r.clusters_better} / {r.clusters_worse} / {r.p_sign:.2g}")
    for r in read("secondary/closed_all_tests.csv").itertuples():
        note("closed model, 300 confirmation layouts", f"Claude {r.compared_with}: wrong maps MAPS / Claude / clusters MAPS better / worse / p sign",
             f"{r.wrong_MAPS} / {r.wrong_other} / {r.clusters_better} / {r.clusters_worse} / {r.p_sign:.2g}")
    r = read("secondary/records_after_search.csv")
    note("record level", "layouts with more wrong records after the search", int(r["layouts with more wrong records after"].sum()))
    m = read("secondary/omop_magneto.csv")
    note("external table", "Magneto start: wrong before / after / flagged / wrong after correct answers", f"{m.bad_before.sum()} / {m.bad_after.sum()} / {m.flagged.sum()} / {m.bad_after_answers.sum()}")


def records():
    t, tests = pd.read_csv(RESULTS / "table_records_magneto.csv"), read("table_records_magneto_tests.csv")
    sure, names = tests.p_holm < 0.05, {"MAPS-MAGNETO": "MAPS, Magneto start", "MAPS": "MAPS, LLM start", "MAGNETO": "Magneto"}
    count = tests.assign(better=sure & (tests.difference > 0), unclear=~sure, worse=sure & (tests.difference < 0)).groupby("compared_with")[["better", "unclear", "worse"]].sum()
    table("table_12_records", [{"method": names.get(r.setup, r.setup), "cases": r.cases, "valid %": round(100 * r.valid, 1), "correct %": round(100 * r.correct, 1),
                                "silent errors per 1,000": round(1000 * r.silent_error, 1), "severe %": round(100 * r.severe, 2),
                                "MAPS (Magneto start) better / unclear / worse": " / ".join(map(str, count.loc[r.setup])) if r.setup in count.index else ""} for r in t.itertuples()])
    s, gap, errors = "record level", read("table_gap.csv").set_index("run"), read("table_errors.csv")
    note(s, "tests in the table", len(tests))
    worse = tests[sure & (tests.difference < 0)]
    note(s, "cases in which the Magneto start is worse", [f"{r.compared_with} {r.dataset} {r.condition} {r.ours_correct:.3f} against {r.other_correct:.3f}" for r in worse.itertuples()])
    note(s, "cases in which MAP is already 100% correct", f"{(read('table_tests.csv').query('baseline == \"MAP\"').baseline_correct == 1).sum()} of 18")
    for run in ("mimic_drifted_MAP_llama8b", "mimic_drifted_MAPS_llama8b", "mimic_headerless_MAP_qwen7b", "mimic_headerless_MAP_llama8b", "mimic_headerless_MAPS_qwen7b", "mimic_headerless_MAPS_llama8b"):
        note(s, f"{run}: records, valid, correct", f"{gap.n[run]}, {gap.valid[run]}, {gap.correct[run]}")
    show = lambda q: {f"{r.run} {r.resource} {r.error} {r.field}": r.count for r in errors.query(q).itertuples()}
    note("kinds of errors", "encounter lost", show("run == 'mimic_drifted_MAP_llama8b' and field == 'encounter'"))
    note("kinds of errors", "encounter invented for laboratory results", show("run.str.match('mimic_known_B[45]') and resource == 'lab' and field == 'encounter' and error == 'hallucinated'"))
    note("kinds of errors", "negation changed", show("run == 'synthea_drifted_B5_llama8b' and error == 'negation'"))
    note("kinds of errors", "unit invented, MAPS with Magneto start", show("run == 'mimic_legacy_MAPS-MAGNETO' and error == 'hallucinated'"))
    m = pd.read_csv(RESULTS / "table_methods.csv").set_index("setup")
    for c, what in (("severe", "levels as set"), ("severe_up", "author-set levels one step up"), ("severe_down", "author-set levels one step down")):
        note("severity", f"records with a severe error (%), {what}", {k: round(100 * v, 2) for k, v in m[c].items()})


def guard():
    rows = []
    for d in ("mimic", "synthea"):
        for m in ("qwen7b", "llama8b"):
            for tested in ("known", "drifted"):
                name = f"{d}_known_GUARD_{m}" + ("" if tested == "known" else f"__on__{d}_drifted_GUARD_{m}")
                t = pd.read_csv(RESULTS / f"guard/{name}_control.csv")
                row = {"dataset": d, "model": MODELS[m], "layout": tested}
                for r in t[(t.variant == "all layers") & t.target.isin([0.01, 0.02, 0.05])].itertuples():
                    row[f"target {r.target:.0%}: review / loss"] = f"{r.review_share:.1%} / " + (f"{r.accepted_loss:.2%}" if r.accepted else "-")
                rows.append(row)
    table("table_14_guard", rows)


def cost():
    done = pd.read_csv(RESULTS / "done.csv", names=["step", "seconds", "exit", "place", "gpu"])
    part = lambda a, b="": done[done.step.str.contains(a) & done.step.str.contains(b) & ~done.step.str.contains(":")].seconds
    note("cost", "search and conversion of one table, LLM start: seconds, least to most", f"{part('setup MAPS ').min():.0f} to {part('setup MAPS ').max():.0f}")
    note("cost", "B4, one test set: hours, least to most", f"{part('setup B4', 'split test').min() / 3600:.1f} to {part('setup B4', 'split test').max() / 3600:.1f}")
    if (RESULTS / "table_search_time.csv").exists():
        for n, s in read("table_search_time.csv").groupby("columns").cpu_seconds.mean().items():
            note("cost", f"search on a table with {n} columns: mean CPU seconds", round(s))


# ---------- figures ----------
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def clean(ax, grid):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def figure_1():
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.set(xlim=(0, 100), ylim=(0, 90))
    ax.axis("off")

    def box(x, y, w, h, title, body, fill="#eaf2fb", edge=MID):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fill, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h - 4.6, title, ha="center", va="center", weight="bold", color=INK, fontsize=7)
        ax.text(x + w / 2, y + (h - 6) / 2, body, ha="center", va="center", color=INK, fontsize=5.7, linespacing=1.3)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.9, shrinkA=0, shrinkB=0))
    box(1, 70, 42, 19, "New table (no labels)", "rows, unknown column names", "#f4f4f4", "#888888")
    box(57, 70, 42, 19, "1. Starting map", "Magneto or COMA (no LLM),\nor one LLM call")
    box(57, 40, 42, 21, "2. Convert with rules", "map + fixed rules:\none FHIR resource per row")
    box(1, 40, 42, 21, "3. Check the table", "findings against the\nsource rows and site data")
    box(1, 10, 42, 21, "4. Search", "change or swap columns;\nkeep the fewest findings")
    box(57, 21.5, 42, 12.5, "Repaired map", "converts all rows", "#f4f4f4", DARK)
    box(57, 5, 42, 12.5, "Questions", "tied columns, for a person", "#f4f4f4", DARK)
    ax.text(50, 0, "Site data: code dictionary, patient and encounter lists, earlier records", ha="center", va="bottom", fontsize=6.3, color=INK, style="italic")
    for a, b in (((43, 79.5), (57, 79.5)), ((78, 70), (78, 61)), ((57, 50.5), (43, 50.5)), ((17, 40), (17, 31)), ((27, 31), (27, 40)), ((43, 24), (57, 27.5)), ((43, 17), (57, 11.5))):
        arrow(a, b)
    ax.text(14.8, 35.5, "fails", fontsize=6, ha="right", va="center")
    ax.text(29.2, 35.5, "next map", fontsize=6, ha="left", va="center")
    save(fig, "figure_1_maps")


def figure_2():
    share = read("table_layouts.csv").groupby(["dataset", "style", "setup"]).bad_map.mean() * 100
    styles, bars = ["original names", "renamed", "vendor names", "no names"], [("MAP", "MAP", GREY, ""), ("MAP + look again", "MAP + look again", LIGHT, "////"), ("MAPR", "MAPR", MID, ""), ("MAP + search", "MAPS (LLM start)", DARK, "")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.15), sharey=True)
    for ax, (dataset, title) in zip(axes, [("synthea", "Synthea"), ("mimic", "MIMIC-IV demo")]):
        for i, (setup, label, color, hatch) in enumerate(bars):
            v, at = [share[dataset, s, setup] for s in styles], [j + (i - 1.5) * 0.2 for j in range(4)]
            ax.bar(at, v, 0.18, color=color, label=label, hatch=hatch, edgecolor="white" if hatch else color, lw=0)
            if i in (0, 3):
                for x, y in zip(at, v):
                    ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=5.2, color=INK)
        ax.set_title(title, fontsize=7.5, weight="bold")
        ax.set_xticks(range(4), ["Orig.", "Re-\nnamed", "Vendor", "No\nnames"], fontsize=6.2)
        ax.set_ylim(0, 110)
        clean(ax, "y")
    axes[0].set_ylabel("Wrong maps (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.53, 0.95), ncol=2, frameon=False, fontsize=6.5, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "figure_2_main_study")


def figure_3():
    t = read("confirm/table_confirm.csv")
    wrong = t.groupby(["setup", "model"]).bad_map.sum()
    order = ("llama8b", "qwen7b", "qwen32b")
    starts = [("COMA", "none", "COMA"), *[("MAP", m, f"LLM map, {MODELS[m]}") for m in order], *[("Magneto + LLM", m, f"Magneto + {MODELS[m]}") for m in order], ("Magneto", "none", "Magneto")]
    rows = [(label, int(wrong[s, m]), int(wrong[s + " + search", m])) for s, m, label in starts]   # fixed order, top to bottom
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    for i, (label, a, b) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([b, a], [y, y], color="#cfcfcf", lw=1.4, zorder=1)
        ax.scatter([a], [y], s=26, color=GREY, edgecolor="#666666", lw=0.5, zorder=3, label="Alone" if i == 0 else None)
        ax.scatter([b], [y], s=26, marker="D", color=DARK, zorder=3, label="With our checks and search (MAPS)" if i == 0 else None)
        ax.annotate(str(a), (a, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.3, color=INK)
        ax.annotate(str(b), (b, y), xytext=(-6, 0), textcoords="offset points", va="center", ha="right", fontsize=6.3, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set(xlabel="Wrong maps of 300 layouts (confirmation study)", xlim=(-30, max(r[1] for r in rows) + 35))
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "figure_3_confirmation")


def figure_4():
    t = pd.read_csv(RESULTS / "table_records_magneto.csv", index_col=0).sort_values("correct")
    names = {"MAPS-MAGNETO": "MAPS (Magneto start)", "MAPS": "MAPS (LLM start)", "MAGNETO": "Magneto"}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, r in enumerate(t.itertuples()):
        valid, correct = 100 * r.valid, 100 * r.correct
        ax.barh(i + 0.19, valid, 0.34, color=GREY)
        ax.barh(i - 0.19, correct, 0.34, color=DARK if "MAPS" in r.Index else MID)
        ax.text(valid - 1, i + 0.17, f"{valid:.1f}", va="center", ha="right", fontsize=5.6, color=INK)
        ax.text(correct - 1, i - 0.21, f"{correct:.1f}", va="center", ha="right", fontsize=5.6, color="white")
        ax.text(101, i + 0.02, f"{1000 * r.silent_error:.1f}", va="center", fontsize=6.5, color=INK)
    for color, label in ((GREY, "Valid FHIR"), (MID, "Correct"), (DARK, "Correct (MAPS)")):
        ax.barh(-5, 0, color=color, label=label)
    ax.set(ylim=(-0.6, len(t) - 0.4), xlim=(0, 100), xlabel="Records (%), mean of the record-level cases")
    ax.set_yticks(range(len(t)), [names.get(k, k) for k in t.index])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.text(101, len(t) - 0.35, "Silent errors\nper 1,000", fontsize=6, va="bottom", color=INK)
    fig.legend(loc="lower center", bbox_to_anchor=(0.45, 0.97), ncol=3, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "figure_4_records")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "table_layouts.csv").exists():
        LLMS[:] = [m for m in LLMS if m in set(read("table_layouts.csv").model)]       # a run without the 32B model
    for part in (main_study, matchers, confirmation, external, secondary, records, guard, cost, figure_1, figure_2, figure_3, figure_4):
        try:
            part()
        except FileNotFoundError as e:                  # a run that is not complete yet
            print(f"{part.__name__}: skipped, {Path(str(e.filename)).name} does not exist yet")
    pd.DataFrame(numbers).to_csv(OUT / "numbers.csv", index=False)
    print(pd.DataFrame(numbers).to_string(index=False, max_colwidth=150))
    print("Written to", OUT)


if __name__ == "__main__":
    main()
