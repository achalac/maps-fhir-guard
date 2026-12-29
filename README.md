# MAPS: detecting and repairing silent column-mapping failures in clinical table-to-FHIR conversion

This repository holds the code, data and results of the paper

> A. Aponso, W. Karunathilake, M. Edirisooriya, L. Chandradeva and G. Poravi, "Valid Is Not Safe: Detecting and
> Repairing Silent Column-Mapping Failures in Clinical Table-to-FHIR Conversion," submitted to *IEEE Access*.

A converted record can pass the official HL7 FHIR validator and still say something different from its source. We call
this a *silent error*. In table-to-FHIR conversion, the most damaging silent errors come from one wrong column map, which
corrupts every record of the table.

**MAPS** takes a column map from any matcher or large language model (LLM), converts the table with fixed rules, and
checks the converted records without labels: against the source row, the site's code dictionary, and the site's patient
and encounter lists. It then repairs the map by a search guided by the failed checks. Columns that the checks cannot tell
apart are returned as short questions for a person. In the main setting, the starting map comes from the Magneto matcher,
so MAPS needs no LLM and no GPU.

## Main results

Confirmation study: 300 new table layouts with new patients, naming styles and column orders. The plan was time-stamped
before the first run (`docs/`).

| Method | Wrong column maps (of 300) |
|---|---|
| **MAPS (Magneto start)** | **29** |
| Magneto | 125 |
| COMA | 252 |
| Magneto + LLM rerank (Qwen2.5 7B / Llama 3.1 8B / Qwen2.5 32B) | 122 / 144 / 107 |
| Column map of the LLM (same three models) | 151 / 132 / 62 |

MAPS was significantly better than all eight prior methods (two-sided exact sign test on 50 clusters, Holm-adjusted
*p* ≤ 0.0026). The differences were not significant against MAPR with Qwen2.5 32B (39 wrong maps, *p* = 0.12) or against
the map of the closed model Claude Opus 5.5 on 100 layouts (3 against 10, *p* = 0.45). Asked later about all 300 layouts,
Claude left 10 wrong maps (against 29, *p* = 1) and none after our search (`results/secondary/closed_all_tests.csv`). Every arm and the ablations are in
`results/paper/table_6_confirmation.csv` and `table_7_ablation.csv`.

All 29 remaining wrong maps are MIMIC medication tables (29 of 60 such layouts) in which the stop time of an order was read
as its start time; the checks cannot tell these two columns apart, so MAPS asks a question about them. It asks a question on
every MIMIC layout, right or wrong. MAPS needs the complete code list of the site: with 1% of the codes removed at random from the
dictionary, the search broke correct maps in 6 of 20 draws, and in every draw at 90%
(`results/secondary/dictionary_seeds_summary.csv`).

Main study (1,200 layouts, three open LLMs): our search reduced wrong maps from 458 to 137 when started from the LLM maps,
and from 141 to 5 when started from Magneto. In the nine record-level tables of the main study, MAPS with the Magneto start converted 99.9% of
records correctly, against 58.1% for Magneto alone. `RESULTS.xlsx` gives every table of the paper in one file.

## Repository structure

| Path | Contents |
|---|---|
| `run_study.py`, `run_study.ipynb` | Runs the whole study in order, on a local computer, Kaggle or Colab |
| `config.yaml` | Study settings: samples, models, model servers, risk targets |
| `fhirguard/` | Library code (table below) |
| `scripts/` | The study steps, numbered in running order |
| `prompts/` | Prompts of the LLM methods |
| `rules/` | Severity rules, unit equivalences, naming styles of the confirmation study |
| `docs/` | Confirmation plan, SHA-256 of every file it depends on, and its OpenTimestamps proof |
| `data/raw/` | Downloaded source data with checksums (MIMIC-IV demo, its FHIR and OMOP versions, LOINC map) |
| `data/processed/` | Prepared study data: source rows paired with their reference FHIR resources, samples, dictionaries |
| `results/` | Every model output, score, table and figure; `results/paper/` holds exactly what the paper shows |
| `tests/` | Unit tests |
| `RESULTS.xlsx` | All paper tables and the main results, one sheet each |

| Module in `fhirguard/` | Purpose |
|---|---|
| `pairs_synthea.py`, `pairs_mimic.py`, `fields.py` | Pair each source row with its reference FHIR resource; flatten resources for comparison |
| `scoring.py` | Equivalence-aware comparison of output and reference, error types, severity |
| `schema_map.py` | Column maps from an LLM (MAP), LLM repair (MAPR) and the MAPS checks and search |
| `mapper.py` | Rule-based conversion (B1) |
| `retrieval.py`, `llm.py`, `convert.py` | Record-by-record LLM conversion (B4, B5, HYBRID) |
| `claude_cli.py` | The closed model, called through the Claude Code command line |
| `validator.py`, `layers.py`, `risk.py` | HL7 validator, record-level checks and the risk controller of GUARD |
| `drift.py` | Layout changes: renamed, vendor-style and missing column names, legacy and wide tables |
| `stats.py` | Patient bootstrap, McNemar, Holm |
| `decisions.py` | Downstream decision checks (allergy, dose, laboratory flag); reported in `table_gap.csv`, not used in the paper |
| `inject.py` | Planted errors, used by the self-check `scripts/check_code.py` |

## Requirements

- Python 3.12: `pip install -r requirements.txt`
- Java 17 or later, for the HL7 FHIR validator (downloaded by the scripts: `validator_cli.jar` 7.0.10, SHA-256
  `ffbde7e60e6a949a0bc6f73461732f06f47fad96e2df13bd95094c83e5143e37`, run with `-version 4.0.1 -tx n/a`, no extra
  profiles; errors and fatal issues count, warnings do not)
- For the model runs only: Linux or WSL2 with an NVIDIA GPU, or Kaggle or Colab. The matchers and vLLM are installed by
  `run_study.py` in a separate environment, with pinned versions.

## Reproducing the results

`run_study.py` runs all 254 steps of the paper in order: rule-based conversion, every LLM method, the published matchers
(Magneto, COMA, Magneto with an LLM rerank), the OMOP table, the confirmation study with its ablations, the analysis and
the secondary analyses and the paper tables. Nothing is trained. Each finished step is written to `results/done.csv` and skipped on the next run, and
an interrupted step continues from its last saved record, so a run can be stopped and continued at any time.

```
python run_study.py --status      # what is done and what is left
```

There are four levels of reproduction.

**Level 1: tables and figures from the saved scores (minutes, any computer).**
```
python scripts/08_paper.py        # results/paper/: every table, figure and number of the paper
python scripts/07_report.py       # the main result tables in results/ (about 4 minutes)
```

**Level 2: the whole analysis from the saved model outputs (about 13 hours on a 12-thread laptop CPU, Java 17; about 7
of them are the 20-draw dictionary test).**
Search, conversion, HL7 validation, scoring, risk control, statistical tests, tables and figures, in a new folder
(`maps-fhir-guard` below is the folder of this repository):
```
python run_study.py --pack --model-outputs     # run_package/dataset/project.dat, without any analysis result
mkdir ../again && tar -xf run_package/dataset/project.dat -C ../again && cd ../again
python run_study.py                            # the 74 analysis steps
python ../maps-fhir-guard/scripts/09_compare.py ../maps-fhir-guard/results results   # compare every table
```
On Kaggle or Colab, upload `project.dat` and run `run_study.ipynb` in a session without a GPU. Their CPU sessions have
only 4 (Kaggle) or 2 (free Colab) CPU threads, so expect the analysis to take two to three times as long as on a laptop
(an estimate) and to need several sessions; each session continues from the `results.tar.gz` of the one before, as in
steps 6 and 7 of the Kaggle instructions below.

**Level 3: everything from the beginning.**
```
python run_study.py --pack --fresh             # project.dat with the data but without results
```
Then run it on Kaggle, Colab or your own computer as described below (always in a new folder, because `run_study.py`
skips every step that `results/done.csv` already lists), and compare with `scripts/09_compare.py`. Only
the saved maps of the closed model are kept, because it needs a paid account. Temperature is 0, seeds are fixed and all
package versions are pinned, but GPUs can round differently when many requests run at once, so a few LLM answers may
differ.

**Level 4: the datasets from the original sources (1 to 2 hours, Java 17).** In the new folder of level 3, after deleting
`data/processed/` (keep `data/synthea_order.json.gz`), before running `run_study.py`:
```
python scripts/01_download.py                  # MIMIC-IV demo (CSV, FHIR, OMOP), LOINC map, Synthea, HL7 validator
python scripts/02_preprocess.py                # runs Synthea and pairs every source row with its reference FHIR
python scripts/03_validate_data.py             # study sample, code dictionary, plausible ranges, data_report.md
python scripts/03b_pilot_sample.py             # pilot sample (development only)
python scripts/03c_confirm_sample.py           # confirmation sample
python scripts/04g_external_table.py --build   # OMOP table
```

### Time and hardware for level 3

The Kaggle row is measured (the time of every step is in `results/done.csv`); the other rows are estimates from it. The
analysis column is the CPU part measured on a 12-thread laptop; on a Kaggle or Colab CPU session it takes longer (see
level 2).

| Hardware | Model runs | Qwen2.5 32B | Sessions | Analysis (CPU) |
|---|---|---|---|---|
| Kaggle, GPU T4 x2 (recommended) | about 38 h | yes | at least 4 of up to 10.5 h; the free quota of 30 GPU-hours a week spreads it over 2 weeks | 13–15 h |
| Colab, 1 x T4 | about 54–56 h | no: set `WITHOUT_32B = True` | many; Colab Pro or pay-as-you-go is more practical than the free tier | 13–15 h |
| Local, one GPU with 16 GB (e.g. RTX 4080), Linux or WSL2 | about 25–35 h (estimate) | no: use `--without-32b` | one run | 12–15 h |
| Local, 30 GB of GPU memory or more | less than on Kaggle | yes | one run | 12–15 h |

Kaggle offers only T4 x2 or a P100, and vLLM does not run on the P100. Qwen2.5 32B needs 30 GB of GPU memory; without it,
its rows can still be checked from the saved outputs at level 2.

### Kaggle (2 x T4)

1. On your computer: `python run_study.py --pack --fresh` (later sessions: `--pack`).
2. Kaggle → Datasets → New Dataset: upload `run_package/dataset/project.dat`, private, named `fhir-guard-study`.
3. Code → New Notebook → File → Import Notebook: `run_study.ipynb`. Add the dataset as input.
4. Settings: Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
5. Save Version → **Save & Run All**. The session runs for up to 10.5 hours with the browser closed.
6. Download `results.tar.gz` from the Output tab, then `python run_study.py --continue-from results.tar.gz`.
7. `python run_study.py --pack`, upload the new `project.dat` as a new dataset version, and run again until
   `--status` shows every GPU step done. The analysis then runs on your computer or in a Kaggle session without a GPU.

With the Kaggle command line, set `KAGGLE_USERNAME` before `--pack`; `run_package/` then also holds the kernel metadata
(`kaggle datasets create -p run_package/dataset`, `kaggle kernels push -p run_package/kernel`).

### Colab (1 x T4)

1. Make `project.dat` with `python run_study.py --pack --fresh` and put it in `My Drive/fhir-guard/`.
2. Upload `run_study.ipynb` to Colab and set `WITHOUT_32B = True` in its first code cell.
3. Runtime → T4 GPU → Run all, and allow Drive access. Results are saved to `My Drive/fhir-guard/results.tar.gz`
   every 10 minutes; after a disconnect, run all again and it continues.
4. Bring the results home with `python run_study.py --continue-from results.tar.gz`.

### Your own computer

Everything, from scratch, on Linux or WSL2 with an NVIDIA GPU (Java 17 and Python 3.12):
```
pip install -r requirements.txt
python run_study.py --pack --fresh                                   # data and code, no results
mkdir ../fresh && tar -xf run_package/dataset/project.dat -C ../fresh && cd ../fresh
python run_study.py                  # with 30 GB of GPU memory or more: every result of the paper
python run_study.py --without-32b    # with one GPU of 12 to 29 GB: all but the Qwen2.5 32B rows
python ../maps-fhir-guard/scripts/09_compare.py ../maps-fhir-guard/results results   # compare with the saved results
```
The run can be stopped and started again with the same command. The script checks the GPU and runs only what it can serve. Any OpenAI-compatible server set in `config.yaml` can also be used.

## Where each result of the paper is

`python scripts/08_paper.py` makes all of these from the files in `results/`.

| In the paper | File in `results/paper/` | Made from (in `results/`) | Script |
|---|---|---|---|
| Table IV, Fig. 2 (main study) | `table_4_main_study.csv`, `figure_2_main_study` | `table_layouts.csv`, `table_layout_tests.csv` | `04c_map_layouts.py` |
| Table V (starting maps) | `table_5_starting_maps.csv`, `tests_starting_maps.csv` | `table_matchers.csv` | `04d_matchers.py` |
| Table VI, Fig. 3 (confirmation) | `table_6_confirmation.csv`, `figure_3_confirmation` | `confirm/table_confirm.csv`, `confirm/table_confirm_tests.csv` | `04i_confirm.py` |
| Table VII (ablation) | `table_7_ablation.csv` | as Table VI | `04i_confirm.py` |
| Table VIII (other limits for a wrong map) | `table_8_cutoffs.csv` | `secondary/cutoffs.csv` | `04j_secondary.py --tables` |
| Table IX (closed model, OMOP) | `table_9_external.csv` | `table_external.csv`, `secondary/omop_magneto.csv` | `04g_external_table.py`, `04j_secondary.py --omop` |
| Table X (Magneto start, smaller dictionary, 20 draws) | `table_10_dictionary_magneto.csv`, `table_10_dictionary_magneto_first_draw.csv` | `secondary/dictionary_seeds_summary.csv`, `secondary/dictionary_seeds.csv`, `secondary/dictionary_magneto.csv` | `04j_secondary.py --dictionary-seeds`, `--dictionary` |
| Table XI (questions) | `table_11_questions.csv`, `table_11_questions_magneto.csv` | `table_questions.csv`, `secondary/questions_magneto.csv` | `04h_question_load.py`, `04j_secondary.py --questions` |
| Table XII, Fig. 4 (records) | `table_12_records.csv`, `figure_4_records` | `table_records_magneto.csv`, `table_records_magneto_tests.csv` | `05_score.py`, `04i_confirm.py` |
| Table XIV (GUARD) | `table_14_guard.csv` | `guard/*_control.csv` | `06_guard.py` |
| Section VI-E (simpler baselines, table types) | `numbers.csv` | `secondary/overlap_tests.csv`, `secondary/assignment_tests.csv`, `secondary/by_type.csv`, `secondary/records_after_search.csv` | `04j_secondary.py --overlap`, `--assignment` |
| Section V-F (sensitivity of the cluster tests) | (text only) | `secondary/cluster_sensitivity.csv` | `04j_secondary.py --clusters` |
| Section VI-C (closed model on all 300 layouts) | `numbers.csv` | `secondary/closed_all.csv`, `secondary/closed_all_tests.csv`, `secondary/closed_confirm_more.jsonl` | `04j_secondary.py --closed-all` |
| Numbers in the text | `numbers.csv` | the files above, `table_errors.csv`, `table_gap.csv`, `table_methods.csv`, `table_dictionary*.csv`, `table_search_time.csv` | `04f_dictionary.py`, `07_report.py` and the scripts above |

Tables I to III and XIII and Fig. 1 describe the methods and hold no results. Pilot runs (`results/pilot*`,
`results/early_checks`) were used only for development choices; no number in the paper comes from them.

### Reading the result files

The `.csv` files open in Excel or LibreOffice. The `.jsonl` files hold one record per line.

| File in `results/` | One row is | Main columns |
|---|---|---|
| `table_methods.csv` | one method, mean over 18 cases | `correct`, `silent_error` (0.996 = 99.6%) |
| `table_layouts.csv` | one column map | `style`, `wrong` of `n`, `bad_map` (more than 5% of records wrong), `caught`, `questions` |
| `table_layout_tests.csv` | a repair method against MAP, per model | wrong maps, `fixed`, `broken`, `p_holm` |
| `table_tests.csv` | MAPS against another method in one case | `difference` (above 0: MAPS better), 95% interval, `p_holm` |
| `table_gap.csv` | one run | `valid`, `correct`, `gap`, each with a 95% interval |
| `table_errors.csv` | one kind of error in one run | `resource`, `error`, `field`, `severity`, `count` |
| `guard/*_control.csv` | one risk target | `target`, `review_share`, `accepted_loss` |
| `runs/`, `scored/`, `judge/` | one record | model outputs, their scores, the LLM judge's answers |
| `done.csv` | one finished step | command, seconds, exit code, platform, GPU |

A run name reads `dataset_layout_method_model`, for example `mimic_drifted_MAPS_llama8b`. In the layout tables, MAPS with
the LLM start is called `MAP + search` and MAPS with the Magneto start `Magneto + search`.

## Verifying that the confirmation study was planned first

`docs/confirmation_plan.md` was written before the first confirmation run. `docs/confirmation_lock.txt` holds its SHA-256
and that of every code and data file it depends on, and `docs/confirmation_lock.txt.ots` is an OpenTimestamps proof of
that file (20 December 2026).
```
sha256sum -c docs/confirmation_lock.txt
pip install opentimestamps-client && ots verify docs/confirmation_lock.txt.ots
```
`sha256sum` reports five files that changed after the confirmation study had been scored: `scripts/04d_matchers.py`
(change 14 below), `run_study.py`, `scripts/04e_wrong_map_validity.py`, `scripts/04f_dictionary.py` (change 16) and
`scripts/02_preprocess.py` (change 17). None of these changes alters a result. The versions that were time-stamped are
kept in `docs/locked_originals/`; this check passes for all five:
```
cd docs/locked_originals && sha256sum -c --ignore-missing ../confirmation_lock.txt
```

## Changes during the study

Methods, prompts, checks, outcomes and the locked sample were fixed on 14 December 2026, before any result on the locked
sample was produced with the study models. Every later change is listed here and reported in the paper.

1. **14 Dec, severity rules.** Each level was given a published basis, and one rule was added (a wrong code on a high-alert
   drug is severe), after the pilot results had been seen and before any final output was scored. No clinician rated the levels.
2. **15 Dec, two secondary analyses:** MAPS against a search from random maps on the layouts without column names, and
   paired tests of record accuracy (patient bootstrap, Holm).
3. **14–19 Dec, running the steps.** The GPU work was split over several Kaggle sessions and later joined in one script,
   with the same models, settings and scripts.
4. **20 Dec, a crash fixed in a record-level check** (an output with a blank unit). The old and new check agree on all
   68,577 saved outputs that were compared.
5. **20 Dec, report scripts finished after the main results had been seen.** Tables use test patients only, as planned.
6. **20 Dec, published schema matchers added as baselines after the main results had been seen** (`04d_matchers.py`):
   Magneto alone and with each LLM, and COMA. Their settings were chosen on pilot layouts only and used once on the
   400 locked layouts; every result is reported, and our search is also started from their maps.
7. **20 Dec, two secondary analyses for the paper:** how many records made by a wrong map pass the HL7 validator
   (`04e_wrong_map_validity.py`), and a paired test of silent errors in B5 against B4.
8. **20 Dec, secondary analyses added later:** smaller code dictionaries (`04f_dictionary.py`); the OMOP
   MEASUREMENT table of the MIMIC-IV demo and the closed model Claude Opus 5.5 (`04g_external_table.py`; its temperature
   cannot be set through the command line); question load and search time (`04h_question_load.py`).
9. **20 Dec, main test.** Layouts of one table type and naming style are correlated, so the exact sign test on clusters
   became the main test and McNemar's test on layouts supports it. Both give the same conclusion.
10. **20 Dec, 100,000 instead of 5,000 bootstrap resamples** in the paired record tests. No conclusion changed.
11. **20 Dec, repeated calculations are cached** in the search (`fhirguard/common.py`). Saved repairs run again gave
    identical maps and questions.
12. **20 Dec, confirmation study added and time-stamped before its first run** (`docs/confirmation_plan.md`). The Magneto
    start was chosen after the main results had been seen, so it was tested once more on other patients, ten new naming
    styles and new column orders, with ablations.
13. **20 Dec, one sentence of the confirmation plan is not exact.** It says that no column map had been scored on the
    calibration patients. The scripts had also converted and scored them with MAPS (LLM start) in the nine record-level
    tables (`results/scored/`). No table uses these scores and they were not used for any choice.
14. **21 Dec, a file name added to a skip list** in `scored()` of `04d_matchers.py`, so that a run from scratch does not
    stop at the file `records.jsonl`. The maps of the old and new code are the same.
15. **20 Dec, package versions pinned** in `requirements.txt` and, for the matchers, in `run_study.py`.
16. **21 Dec, `run_study.py` also runs the steps that were run by hand before** (GUARD's risk control, `04e`, `04h --time`,
    `07`, `08_paper.py`), and has `--pack --model-outputs`, `--pack --fresh` and `--without-32b`. Run again with the new
    script, these steps gave the same tables.
17. **21 Dec, `02_preprocess.py` keeps the study order of the Synthea patients** (`data/synthea_order.json.gz`). Synthea
    creates the same patients on every run but writes them in a different order, which changed the sample drawn from a rebuild.
18. **22 Dec, further secondary analyses** in the new script `scripts/04j_secondary.py`, with results in `results/secondary/`:
    wrong maps by dataset and table type, other limits for a wrong map (0%, 1%, 5%, 10%), records made worse by the search,
    a baseline that reads the patient, encounter and code columns by overlap with the site lists, the question load, a
    smaller code dictionary (100% down to 80% of the codes) and the OMOP table, all with the Magneto start. MAPS, the other
    scripts and every earlier result are unchanged; `run_study.py` runs the new steps after `04h`, and `08_paper.py` makes
    the new tables (paper tables renumbered: VIII to XIV).
19. **23 Dec, three more secondary analyses** in `scripts/04j_secondary.py`: the dictionary test repeated with 20 random
    draws of the removed codes (`--dictionary-seeds`; the first draw is the earlier one and gave the same result), a baseline
    that assigns columns one-to-one by the same check scores without the repeated steps of the search (`--assignment`), and
    Claude Opus 5.5 asked about the other 200 confirmation layouts with the same prompt (`--closed-all`; its maps are saved
    in `results/secondary/closed_confirm_more.jsonl` and reused, so a rerun needs no Claude account). MAPS, the other
    scripts and every earlier result are unchanged.
20. **23 Dec, `08_paper.py` draws Fig. 3 in the fixed order of the paper and places the labels of Fig. 4 as in the paper**,
    so that `results/paper/` holds exactly the figures of the paper. The numbers in both figures did not change.
21. **23 Dec, `run_study.py` downloads the HL7 validator under a temporary name and tries three times**, so that a broken
    download no longer leaves a damaged file that later runs would use. No result changes.
22. **29 Dec, one more secondary analysis** in `scripts/04j_secondary.py --clusters`: the cluster sign tests repeated
    with each table type left out in turn, and with the five table types as units (`results/secondary/cluster_sensitivity.csv`).
    It only reads the saved layout scores; MAPS, the other scripts and every earlier result are unchanged.

### Reproducibility checks done before release

- The 38 unit tests pass (`python -m pytest -q`).
- Level 4 on a clean machine: every record of the study, confirmation, pilot and OMOP samples was the same, apart from one
  allergy reaction severity in the study sample, a field the study does not use.
- The matchers run again on another computer: COMA and the record-level maps were the same. 24 of the 400 Magneto maps
  differed, because Magneto breaks ties between equally frequent values in an order that depends on the processor; the
  numbers of wrong maps before (141) and after our search (5) were the same.
- Level 2 on a clean Kaggle CPU session: every table of the main study, matchers, OMOP table, questions, records and GUARD
  was the same, apart from GUARD thresholds that differ by about 1e-16.
- Release test on a fresh copy of this repository: Level 1 rebuilt the 14 paper tables and 4 figures identically (the PDF copies
  of the figures differ only in their time stamp); the five
  secondary steps of change 19, rerun without a Claude account, gave byte-identical files; `--pack --fresh` starts at
  0 of 253 steps and `--pack --model-outputs` at 179 of 253 (release v1.0; change 22 added one step).

## Data processing decisions

1. Synthea writes FHIR times in local time and CSV times in UTC, so it is run with the JVM set to UTC.
2. Synthea's CSV has no dose. The strength in the RxNorm name is added as `DOSE` and `DOSE_UNIT` in the source and as
   `doseQuantity` in the reference.
3. Synthea rounds laboratory values to one decimal in its CSV, so the reference is compared at that precision.
4. Synthea has no "no known allergy" record; one is added for each patient without allergies, to test negation.
5. MIMIC medication orders are used only when they have one drug row; dose ranges and rows without a code are dropped and
   counted in `data/processed/data_report.md`.
6. MIMIC has no allergy table, so allergy results come from Synthea only.
7. Laboratory code equivalence uses the MIT-LCP `d_labitems_to_loinc` map.
8. The code dictionary is built from the two datasets, not from the full LOINC, SNOMED CT or RxNorm terminologies.

## Troubleshooting

| Problem | Solution |
|---|---|
| `Java 17 or later is needed` | Install Java 17 or later (for example Eclipse Temurin) and open a new terminal |
| Not enough GPU memory | Use `--without-32b`, Kaggle, or an OpenAI-compatible server set in `config.yaml` |
| Kaggle: no internet or no GPU choice | Verify the phone number of the account; set Internet On and Accelerator GPU T4 x2 |
| A session stopped at its time limit | `--continue-from results.tar.gz`, `--pack`, upload and run again; finished steps are skipped |
| A step failed | Its error is printed under its name; run the same command again |

## Licences

The code is released under the MIT License (`LICENSE`). The data keep the licences of their
sources: the MIMIC-IV Clinical Database Demo, MIMIC-IV Demo on FHIR and the MIMIC-IV demo in the OMOP Common Data Model are
openly available from PhysioNet under the Open Database License; please cite them as listed in the paper and do not
attempt re-identification. Synthea data are synthetic.

## Citation

Please cite the paper above; the full reference will be added on publication. `CITATION.cff` gives the same
reference in a machine-readable form (GitHub shows it under "Cite this repository"). Each release is also archived on
Zenodo; the DOI of the release used in the paper is given in the paper.
