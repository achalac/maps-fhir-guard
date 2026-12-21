# FHIR-Guard

Code, data and results for *Valid Is Not Safe: Detecting and Repairing Silent Column-Mapping Failures in LLM-Based FHIR Conversion* (project FG-2026-01).

A **silent error** is a converted record that passes the official HL7 validator but says something different from the source.

**MAPS**, the method of this study, takes a column map, converts the table with fixed rules, checks the converted table without labels, and repairs
the map with a search. The starting map can come from the Magneto matcher (main setting, no LLM) or from an LLM.

## Quick start

| I want to | Do this | Needs |
|---|---|---|
| See the results | Open `RESULTS.xlsx`, or `results/paper/` for exactly what the paper shows | Excel or LibreOffice |
| Make the tables again from the saved scores | `pip install -r requirements.txt`, then level 1 below | any computer, minutes |
| Score the saved model outputs again | level 2 below | any computer with Java 17, hours |
| Run the models again on **Kaggle** | level 3, "Kaggle" | free account, 2 x T4 |
| Run the models again on **Colab** | level 3, "Colab" | free account, 1 x T4, slower |
| Run the models again on **my computer** | level 3, "Your own computer" | Linux or WSL2, NVIDIA GPU with 12 GB or more |
| Build the datasets again | level 4 below | any computer with Java 17, 1-2 hours |

The same script, `run_study.py`, does the work in all places. Nothing is trained.

## Layout

| Path | Purpose |
|---|---|
| `config.yaml` | Every study setting: cohorts, sample sizes, models, risk targets |
| `rules/` | Severity rules, unit equivalence, decision rules. Frozen on 14 Dec 2026, one severity rule added the same day (see "Changes during the study"). The decision rules still need published sources |
| `prompts/` | Prompt text for the LLM setups |
| `fhirguard/` | Library, one short file per idea (table below) |
| `scripts/01` to `09` | The study, in running order. `08_paper.py` makes every table, figure and number of the paper, `09_compare.py` compares two runs |
| `docs/` | Plan of the confirmation study, the SHA-256 of every file it depends on, and its public time stamp |
| `tests/` | Unit tests for scoring, drift, layers, controller and statistics |
| `RESULTS.xlsx` | The main results and graphs in one Excel file |
| `data/` | The datasets, original (`raw/`) and prepared (`processed/`) |
| `results/` | All outputs, scores, tables and graphs |
| `tools/` | Java tools, downloaded by the scripts when needed |

| Module | Idea |
|---|---|
| `pairs_synthea.py`, `pairs_mimic.py` | Match each source row to its reference FHIR resource |
| `fields.py` | FHIR resource to flat record (same code for reference and output) |
| `scoring.py` | Equivalence-aware comparison, error taxonomy, severity |
| `mapper.py` | Baseline B1, rule-based |
| `retrieval.py`, `llm.py`, `convert.py` | LLM setups B2 to B4 and the retry prompt |
| `drift.py` | Schema-drift and stress suite |
| `inject.py` | Plants known errors to test the detector (simulation only) |
| `validator.py`, `layers.py`, `risk.py` | Layers 1 to 5 |
| `decisions.py` | Downstream checks: allergy, dose, lab flag, HbA1c |
| `stats.py` | Patient-level bootstrap, McNemar, Holm, kappa |

## Results

Final run, finished 21 December 2026: all 229 steps (main study, matchers and confirmation study), 135 runs, locked sample, **test patients only** (42 MIMIC-IV demo, 1,190 Synthea). **Open `RESULTS.xlsx` to see everything in Excel.** Changes to the plan are listed under "Changes during the study".

**Main setting: MAPS = Magneto's column map + our checks and search (no LLM, no GPU).** Main study: 141 wrong maps of 400 for Magneto alone, **5** after our search (136 fixed, 0 broken).
Confirmation study (new patients, new naming styles and column orders, 300 layouts, plan time-stamped before the run; `results/confirm/`, `results/paper/table_6_confirmation.csv`):

| Method (300 layouts) | Wrong maps | MAPS better / worse (clusters of 50) | p, sign test (Holm) |
|---|---|---|---|
| **MAPS, Magneto start (ours)** | **29** | | |
| Magneto | 125 | 17 / 0 | < 0.001 |
| COMA | 252 | 38 / 0 | < 0.001 |
| Magneto + LLM (Qwen 7B / Llama 8B / Qwen 32B) | 122 / 144 / 107 | 17/0, 20/1, 15/1 | < 0.001, < 0.001, 0.001 |
| LLM map (Qwen 7B / Llama 8B / Qwen 32B) | 151 / 132 / 62 | 30/1, 29/3, 17/3 | < 0.001, < 0.001, 0.003 |
| MAP + look again (same 3 models) | 152 / 121 / 63 | 30/1, 27/3, 14/3 | < 0.001, < 0.001, 0.025 |
| MAPR (same 3 models) | 139 / 85 / 39 | 25/1, 19/3, 11/4 | < 0.001, 0.003, **0.12 (not significant)** |
| Our search from other starts: LLM / Magneto + LLM / COMA | 30, 28, 18 / 54, 24, 63 / 36 | | none significantly different |
| Claude Opus 5.5 map, 100 layouts (MAPS: 10) | 3, after our search 0 | 2 / 5 | 0.45 (not significant) |

Ablations (confirmation, `table_7_ablation.csv`): no code dictionary 95 (p 0.005), no comparison with the source row 68 (p 0.031), no patient and encounter lists 65 (p 0.047),
no swaps 58 (p 0.12), no whole-table check 29. All 29 remaining wrong maps are MIMIC medication tables with start and stop time swapped; MAPS asked about the wrong field in all 29.

The tables below give the LLM start ("MAPS, LLM start" = MAP + search) of the main study, as planned first.

**1. Wrong column maps (primary outcome), LLM start.** 400 table layouts per model. A map is wrong when more than 5% of the table's records are wrong.

| Model | MAP (plain LLM map) | MAP + look again | MAPR | **MAPS (ours)** | MAPS: fixed / broken | p (McNemar, Holm) |
|---|---|---|---|---|---|---|
| Qwen2.5 7B | 179 | 169 | 165 | **48** | 131 / 0 | < 0.001 |
| Llama 3.1 8B | 174 | 164 | 129 | **46** | 128 / 0 | < 0.001 |
| Qwen2.5 32B | 105 | 95 | 78 | **43** | 62 / 0 | < 0.001 |
| Total of 1,200 | 458 | 428 | 372 | **137** | 321 / 0 | |

Control without an LLM ("search only"), on the 100 layouts without column names: 32 wrong maps, against 17 (Qwen 7B), 22 (Llama 8B) and 12 (Qwen 32B) for MAPS on the same layouts.

**2. Records, mean over the same 18 cases** (9 dataset and layout pairs x 2 models).

| Method | Valid FHIR | Correct | Silent errors per 1,000 records | MAPS significantly better / unclear / worse |
|---|---|---|---|---|
| **MAPS, Magneto start** | 100% | **99.9%** | 1.1 | 2 / 14 / 2 against the LLM start |
| **MAPS, LLM start** | 99.6% | **99.6%** | **0.4** | |
| HYBRID | 99.6% | 97.2% | 24 | 5 / 13 / 0 |
| GUARD | 95.5% | 83.3% | 121 | 15 / 3 / 0 |
| MAPR | 98.7% | 83.1% | 156 | 6 / 12 / 0 |
| B5 | 97.0% | 75.6% | 214 | 16 / 2 / 0 |
| B4 | 89.3% | 71.9% | 174 | 17 / 1 / 0 |
| MAP | 96.4% | 68.2% | 282 | 8 / 10 / 0 |

B1 (rules) is 100% correct on the known layout and 0% on every changed layout.

**3. GUARD's risk control (RQ3).** Calibrated on the known layout. Each cell: records sent to review / observed loss in the accepted records.

| Dataset, model | Tested on | Target 1% | Target 2% | Target 5% |
|---|---|---|---|---|
| MIMIC, Qwen 7B | known | 100% / none accepted | 14.7% / 0.7% | 0.9% / 3.8% |
| MIMIC, Qwen 7B | drifted | 100% / none accepted | 30.4% / 1.6% | 7.2% / **7.6% (above target)** |
| MIMIC, Llama 8B | known | 100% / none accepted | 8.3% / 1.0% | 2.4% / 3.0% |
| MIMIC, Llama 8B | drifted | 100% / none accepted | 21.6% / 1.6% | 17.8% / 3.1% |
| Synthea, both models | known | at most 0.5% / 0.0% | same | same |
| Synthea, both models | drifted | at most 2.5% / 0.0% | same | same |

**4. Secondary analyses, added after the main results had been seen** (`results/table_matchers.csv`, `table_external.csv`, `table_questions.csv`, `table_dictionary.csv`)

| Starting map, 400 layouts each | Wrong maps alone | With our checks and search | Fixed / broken |
|---|---|---|---|
| COMA | 280 | 45 | 235 / 0 |
| Magneto (no LLM) | 141 | **5** | 136 / 0 |
| Magneto + Qwen 7B / Llama 8B / Qwen 32B | 119 / 164 / 80 | 26 / 29 / 29 | 93 / 0, 135 / 0, 51 / 0 |
| LLM map (MAPS) Qwen 7B / Llama 8B / Qwen 32B | 179 / 174 / 105 | 48 / 46 / 43 | 131 / 0, 128 / 0, 62 / 0 |

- **Magneto + our search** has the fewest wrong maps, which is why it is the main setting in the paper (chosen after these results and then tested in the confirmation study). The gain comes from the checks and the search, not from the LLM.
- **Claude Opus 5.5** alone: 5 wrong maps of 100 (MAPS with the open models: 9 to 12 on the same layouts); 0 after the search.
- **OMOP table** (not made by us): the open models' maps were wrong in 120 of 120 cases, 50 after the search; Claude 3 of 40, then 0.
- **Questions:** 1,139 on 1,200 layouts. Wrong maps: 137 unanswered, 7 with correct answers, 110 in the worst case with 10% wrong answers.
- **Dictionary:** codes of training patients only: 138 wrong maps, nothing broken. Codes of the training records only: 378 correct maps broken. MAPS needs the complete code list of the site.

**Limits to state with these results**
- MAP is already perfect in 10 of the 18 cases. MAPS helps when column names are changed or missing.
- With Qwen 32B on vendor names, 20 of 100 maps are wrong before and after MAPS.
- The checks miss most maps that are still wrong after MAPS (15 of 137 caught). MAPS asked a question about the wrong fields of all the others, so a person must read its questions (`ties`). It also asked questions on 354 of its 1,063 correct maps.
- GUARD is more accurate than MAP in 7 of the 18 cases and less accurate in 11.
- The risk guarantee covers only the layout it was calibrated on: see MIMIC, Qwen 7B, drifted.
- Do not claim fewer *severe* errors than MAP: with author-set levels one step down, both have none.

### How to open the result files

**Start with `RESULTS.xlsx`.** It has the main tables and graphs, one per sheet, with an explanation on the first sheet.

The complete files are in `results/`. The `.csv` files open with a double click in Excel, LibreOffice or Google Sheets. The `.jsonl` files are text, one record per line: use Python, not Excel.

| File in `results/` | What one row is | Read these columns |
|---|---|---|
| `table_methods.csv` | one method, mean over 18 cases. **Start here** | `correct`, `silent_error` (shares: 0.996 = 99.6%) |
| `table_layout_tests.csv` | one repair method against MAP, per model (table 1 above) | `wrong_map_MAP` and `wrong_map` of 400, `fixed`, `broken`, `p_holm` |
| `table_tests.csv` | MAPS against one method in one case | `difference` (above 0: MAPS is better), `low` to `high` (95% interval), `p_holm` |
| `table_gap.csv` | one run | `valid`, `correct`, `gap` (silent errors), each with its 95% interval |
| `table_errors.csv` | one kind of error in one run | `resource`, `error`, `field`, `severity`, `count` |
| `table_layouts.csv` | one column map (detail behind table 1) | `style`, `wrong` of `n`, `bad_map`, `caught`, `questions` |
| `table_concentration.csv` | one run | share of severe errors in the 10% of patients with most of them |
| `guard/*_control.csv` | one target level (table 3 above; `variant` = `all layers`) | `target`, `review_share`, `accepted_loss` |
| `guard/*_detection.csv` | one check layer | `precision`, `recall`, `recall_severe` |
| `figures/` | graphs for the paper, as PNG and PDF | `wrong_maps`, `silent_error_gap` |
| `runs/`, `scored/`, `judge/` | one record (`.jsonl`) | raw outputs, their scores, the LLM judge's answers |
| `done.csv` | one finished step | command, seconds, exit code, and for later steps platform and GPU |

- A run name reads `dataset_layout_method_model`, for example `mimic_drifted_MAPS_llama8b`. In `table_layouts.csv` and `table_layout_tests.csv`, MAPS is called `MAP + search`.
- `p_holm` below 0.05 means a significant difference after correcting for all tests in that table.
- In `table_methods.csv`, the `_up` and `_down` columns are the severity sensitivity analyses: author-set levels moved one step up or down.
- **Do not report `patients_with_flip` yet:** the limits in `rules/decision_rules.yaml` still need published sources.
- Development (pilot) runs are not used in any number above.

## Where each result of the paper is

`python scripts/08_paper.py` makes all of these again in seconds from the files in `results/`.

| In the paper | File in `results/paper/` | Made from (in `results/`) | Script that makes the source |
|---|---|---|---|
| Table IV, Fig. 2 (main study) | `table_4_main_study.csv`, `figure_2_main_study` | `table_layouts.csv`, `table_layout_tests.csv` | `04c_map_layouts.py` |
| Table V (starting maps) | `table_5_starting_maps.csv`, `tests_starting_maps.csv` | `table_matchers.csv` | `04d_matchers.py` |
| Table VI, Fig. 3 (confirmation) | `table_6_confirmation.csv`, `figure_3_confirmation` | `confirm/table_confirm.csv`, `confirm/table_confirm_tests.csv` | `04i_confirm.py` |
| Table VII (ablation) | `table_7_ablation.csv` | same as Table VI | `04i_confirm.py` |
| Table VIII (closed model, OMOP) | `table_8_external.csv` | `table_external.csv` | `04g_external_table.py` |
| Table IX (questions) | `table_9_questions.csv` | `table_questions.csv` | `04h_question_load.py` |
| Table X, Fig. 4 (records) | `table_10_records.csv`, `figure_4_records` | `table_records_magneto.csv`, `table_records_magneto_tests.csv` | `05_score.py`, `04i_confirm.py` |
| Table XII (GUARD) | `table_12_guard.csv` | `guard/*_control.csv` | `06_guard.py` |
| Every number in the text | `numbers.csv` | all of the above, `table_errors.csv`, `table_gap.csv`, `table_methods.csv`, `table_dictionary*.csv`, `table_search_time.csv` | `04f_dictionary.py`, `07_report.py` and the scripts above |

Tables I to III and XI and Fig. 1 describe the methods and hold no results.

## Reproduce the results

Needs Python 3.12 (`pip install -r requirements.txt`). Tested with numpy 2.4.6, pandas 3.0.3, scipy 1.17.1, scikit-learn 1.10.0, matplotlib 3.10.9.
The datasets and all model outputs are included, so levels 1 and 2 need no GPU.

**Level 1. Make the tables and graphs again from the saved scores (minutes).** They come out identical.
```
python run_study.py --status                            # every step should be done
python scripts/05_score.py                              # table_gap.csv, table_errors.csv
python scripts/07_report.py                             # table_methods.csv, table_tests.csv, figures/ (about 4 minutes)
python scripts/04i_confirm.py --records                 # table_records_magneto*.csv
python scripts/08_paper.py                              # results/paper/: every table, figure and number of the paper
FG_SAMPLE=confirm python scripts/04i_confirm.py --tests # results/confirm/table_confirm_tests.csv
```
On Windows PowerShell write the last line as `$env:FG_SAMPLE="confirm"; python scripts/04i_confirm.py --tests; $env:FG_SAMPLE="sample"`.

**Level 2. Repeat the whole analysis from the saved answers of the models (about 4.5 hours on a Kaggle CPU session, Java 17 or later, no GPU).**
Searches, conversions, HL7 validation, scoring, risk control, tests, tables and figures. It runs in a new folder, so the saved results stay as they are:
```
python run_study.py --pack --model-outputs              # makes run_package/dataset/project.dat without any analysis result
mkdir ../again
tar -xf run_package/dataset/project.dat -C ../again
cd ../again
python run_study.py                                     # downloads the HL7 validator, then runs the 62 analysis steps
python ../fhir-guard/scripts/09_compare.py ../fhir-guard/results results     # compares every table with the saved one
```
On Kaggle or Colab: upload this `project.dat` and run `run_study.ipynb` in a session **without** a GPU.

**Level 3. Run everything from the beginning (about 38 GPU-hours on Kaggle 2 x T4, free; times for other GPUs below).** Every model run again, then the analysis, in one go:
```
python run_study.py --pack --fresh                      # makes run_package/dataset/project.dat without results
```
Then follow "Step by step" below for Kaggle or Colab, or unpack it in a new folder as in level 2 and run `python run_study.py` on a computer with a
sufficient GPU. Only the saved maps of the closed model (Claude Opus 5.5) are kept, because it needs a paid account. Compare with `scripts/09_compare.py`.
Temperature is 0, seeds are fixed and vLLM is pinned to 0.35.0, but GPUs can round differently when many requests run at once, so a few answers
may differ. Magneto, COMA, the search, the scoring and the tests do not use a GPU.

**Level 4. Build the datasets again from the original sources (about 1 hour, Java).** In a copy of this folder, without `data/`:
```
python scripts/01_download.py                  # MIMIC-IV demo, its FHIR and OMOP versions, LOINC map, Synthea, HL7 validator (SHA-256 checked)
python scripts/02_preprocess.py                # runs Synthea, pairs every source row with its reference FHIR
python scripts/03_validate_data.py             # study sample, code dictionary, plausible ranges, data_report.md
python scripts/03b_pilot_sample.py             # pilot sample
python scripts/03c_confirm_sample.py           # confirmation sample
python scripts/04g_external_table.py --build   # OMOP table
```
Not needed for levels 1 to 3.

### What was tested

- **Unit tests:** `python -m pytest -q` (38 tests) pass.
- **Level 4, data from the original sources:** run on a clean Kaggle CPU machine. Patients, terminology, ranges and dictionaries were the same; every record of the sample,
  confirmation, pilot and OMOP files was the same, apart from one allergy reaction severity in the sample (a field the study does not use). Newer code also stores a
  field `ref.dates`, which the study does not read.
- **Matchers, run again** (`04d --records`, `04d --retrieve`, on another computer): the record-level maps were the same (22 of 22), and so were all 400 COMA maps.
  24 of the 400 Magneto maps differed, because Magneto breaks ties between equally frequent values in an order that depends on the processor. The numbers of wrong
  maps were the same before (141) and after our search (5).
- **The 12 analysis steps added to `run_study.py`** (change 16) were run again with it and gave the same tables (`scripts/09_compare.py`).
- **Level 2:** run on a clean Kaggle CPU machine from `--pack --model-outputs` (4.5 h). Every table of the main study, the matchers, the external table, the questions, the
  records and GUARD was the same as the saved one (`09_compare.py`), apart from GUARD thresholds that differ by 1e-16 (rounding). The confirmation part of this test
  was run before the confirmation LLM maps existed, so its confirmation tables are incomplete and were not compared; the confirmation analysis
  in `results/confirm` was run once, on a laptop CPU, from the saved maps.

### Check that the confirmation study was planned first

`docs/confirmation_plan.md` was written before the first run. `docs/confirmation_lock.txt` holds its SHA-256 and that of the code and data.
`docs/confirmation_lock.txt.ots` is a public time stamp of that file (20 December 2026).
```
sha256sum -c docs/confirmation_lock.txt                 # Linux, Mac, Git Bash
pip install opentimestamps-client
ots verify docs/confirmation_lock.txt.ots               # or upload both files at opentimestamps.org
```
`sha256sum` reports five differences, all files changed after the confirmation study was scored: `scripts/04d_matchers.py` (change 14), `run_study.py`,
`scripts/04e_wrong_map_validity.py`, `scripts/04f_dictionary.py` (change 16) and `scripts/02_preprocess.py` (change 17).

### If something goes wrong

| Message or problem | What to do |
|---|---|
| `Java 17 or later is needed` | Install Eclipse Temurin 17 or later and open a new terminal |
| `Not enough GPU memory` | Use Kaggle or Colab, or start any OpenAI-compatible server and put its address in `config.yaml` |
| Kaggle: no internet, or the GPU cannot be chosen | Verify your phone number in the Kaggle settings; set Internet to On and Accelerator to GPU T4 x2 |
| A session stopped at the time limit | Bring `results.tar.gz` home, `--pack`, upload, run again: finished steps are skipped |
| A step failed | Its error is printed under its name. Run the same command again; only unfinished steps run |

## Changes during the study

The methods, prompts, checks, outcomes and locked sample were fixed on 14 December 2026, before any result on the locked sample was produced with the study models. Changes after that:
1. **14 Dec, severity rules.** Every level got a published basis, and one rule was added: a wrong code on a high-alert drug is severe. Written before any final output was scored, but after seeing the severity results of the pilot. No clinician rated the levels.
2. **15 Dec, two analyses added after results had been seen**, both reported as secondary: MAPS against search only on the 100 layouts without column names (exploratory), and paired tests on record accuracy (patient bootstrap, Holm).
3. **14-19 Dec, how the steps are run.** The GPU work was split over several Kaggle sessions and later joined in one script. Same models, settings and scripts.
4. **20 Dec, a crash fixed in check layer 3** (an output with a blank unit). The old and new check agree on all 68,577 saved outputs compared; the one stopped step was run again.
5. **20 Dec, report scripts finished, after the main results had been seen.** Tables use test patients only, as planned. The paired tests now compare MAPS, the main method, with the others; they were first written for GUARD.
6. **20 Dec, published schema matchers added as baselines, after the main results had been seen** (`scripts/04d_matchers.py`): Magneto (PVLDB 2025) without an LLM and with each of the three models, and COMA with names and values. Written down before any of their results on the locked layouts: their settings (names of the target columns, how pairs are chosen) are picked on pilot layouts only and used once on the same 400 layouts; every result is reported; MAPS is compared with each by exact McNemar with Holm correction; our search is also started from their maps.
7. **20 Dec, two analyses added for the paper, after results had been seen:** how many records made by a wrong map still pass the HL7 validator (`scripts/04e_wrong_map_validity.py`: 88% of 8,928 sampled wrong records), and a paired test of silent errors in B5 against B4 (patient bootstrap, Holm over 18).
8. **20 Dec, after a review of the draft, after the main results had been seen. All secondary and all reported:**
   - **Smaller dictionaries** (`scripts/04f_dictionary.py`): the repair is run again from the same LLM maps with codes of training patients only, and with codes of the training records of the sample only. Scoring keeps the full dictionary.
   - **A table we did not make and a stronger model** (`scripts/04g_external_table.py`): the MEASUREMENT table of the OMOP version of the MIMIC-IV demo (PhysioNet, checksums verified), and Claude Opus 5.5 on this table and on column orders 100-104 of the layout study (100 layouts). The model was called through the Claude Code command line, so its temperature could not be set.
   - **Question load and search time** (`scripts/04h_question_load.py`): unanswered and answered questions, answers with mistakes (worst case: one wrong answer spoils the map), and the search on tables with extra columns.
9. **20 Dec, main test changed for the paper.** The plan used McNemar's test on layouts. Layouts of one table type and naming style are correlated, so the cluster-level sign test is now the main test and McNemar supports it. Both give the same conclusion.
10. **20 Dec, 100,000 bootstrap resamples instead of 5,000** in the paired record tests. No conclusion changed (smallest adjusted p now 0.002).
11. **20 Dec, repeated calculations are remembered** (`cached` in `fhirguard/common.py`), so the search is faster. Same results: 8 saved repairs were run again and gave identical maps and questions, and all unit tests pass.
12. **20 Dec, confirmation study added, planned before its first run** (`docs/confirmation_plan.md`). In the main study, our search left the fewest wrong maps
   when it started from Magneto's map. This was seen after the results, so it was tested once more on other patients, ten new naming styles and new column
   orders, with ablations. Plan, code and data were hashed and time-stamped first. New files: `rules/public_names.yaml`, `scripts/03c_confirm_sample.py`,
   `scripts/04i_confirm.py`; `04c`, `04d`, `04_convert` and `run_study.py` can now run this sample too, and searches use 4 processes. Three saved searches of
   the main study were repeated with the new code and were identical.
13. **20 Dec, one sentence of the confirmation plan is not exact.** It says that no column map was ever scored on the calibration patients. In fact the script
   had also converted and scored them with MAPS (LLM start) in the nine record-level tables (files in `results/scored/`). No table uses these scores, they were not
   used for any choice, and no matcher had been run on these patients.
14. **21 Dec, a file name added to a skip list after the confirmation study was finished** (`scored()` in `scripts/04d_matchers.py`). A run from scratch would
   have stopped there, because it also read the new file `records.jsonl`. No result changes: the maps made by the old and the new code are the same.
15. **20 Dec, package versions fixed** in `requirements.txt` and for the matchers in `run_study.py` (the versions the study was run with).
16. **21 Dec, `run_study.py` now also runs the steps that were run by hand before** (GUARD's risk control, `04e`, `04h --time`, `07`, and the new `08_paper.py`),
   packs the saved maps of the closed model with `--fresh`, has `--pack --model-outputs` to repeat only the analysis, and has `--without-32b` for one 16 GB GPU. `04e` and `04f` skip a model that was not run. No result changes: the 12 steps were run again with the new script and gave the same tables.
17. **21 Dec, `scripts/02_preprocess.py` keeps the study order of the Synthea patients** (`data/synthea_order.json.gz`). Synthea makes the same patients on every run,
   but writes them in a different order, so a rebuilt data set drew a slightly different sample. With the saved order, a rebuild gives the same study records.
   The order file was made from the saved data; no result changes.

## Run

Needs Python 3.12 and Java 17 or later. About 4 GB of free disk.

```bash
pip install -r requirements.txt
python scripts/01_download.py        # MIMIC-IV demo, MIMIC-IV FHIR demo, LOINC map, Synthea, validator
python scripts/02_preprocess.py      # generate Synthea, pair source rows with FHIR (about 1 hour)
python scripts/03_validate_data.py   # integrity checks, data_report.md, study sample
python scripts/check_code.py         # self-check of the scoring code on every study record
python -m pytest

# start any OpenAI-compatible server and set its URL in config.yaml, then:
python scripts/04_convert.py --setup B4 --dataset mimic --condition known --model pilot --samples 2
python scripts/04_convert.py --setup GUARD --dataset mimic --condition known --model pilot
python scripts/05_score.py
python scripts/06_guard.py --run mimic_known_GUARD_pilot
python scripts/07_report.py          # needs the MAPS runs of the full study

# risk control of the full study: same for llama8b (--second-model llama8b qwen7b) and for synthea
python scripts/06_guard.py --run mimic_known_GUARD_qwen7b --second-model qwen7b llama8b
python scripts/06_guard.py --run mimic_known_GUARD_qwen7b --test-run mimic_drifted_GUARD_qwen7b --second-model qwen7b llama8b
```

| Setup | What it does | Prior work it stands for |
|---|---|---|
| `B1` | Rule-based mapper for the known layout | conventional ETL |
| `MAP` | LLM maps the columns once per layout, rules convert every record | LLM schema mapping (arXiv 2507.03067, JMIR Med Inform 2026 e100368) |
| `B2`, `B3` | Plain prompt; + FHIR elements | zero-shot and schema prompting |
| `B3R` | B3 + validator retry | closed-loop validation and repair (arXiv 2607.24371) |
| `B4`, `B5` | + terminology candidates and examples; + validator retry | SG-LLM style grounding (arXiv 2601.05847) |
| `GUARD` | B4 + validator, layers 2 and 3, repair | this study |
| `MAPR` | MAP, then the LLM corrects its own map from the failed table-level checks | this study |
| `MAPS` | MAP, then a search repairs the map: take the column change or swap that removes most failed checks, repeat. No extra LLM call. Columns the checks cannot decide between are reported as `ties` for a person | this study (constraint-guided matching goes back to LSD, SIGMOD 2001) |
| `HYBRID` | MAPR, then the LLM repairs only the records that still contradict their source | this study |
| `INJECT` | Simulated errors, for testing the detector only | none |

These are re-implementations of the idea on our data, not the authors' code. Say so in the paper. LINK-FHIR (fine-tuned) is not included.
Step 6 also calibrates two accept/reject signals from earlier work on the same outputs: token confidence and an LLM judge, with an unweighted loss (after arXiv 2603.00924).

Conditions: `known`, `perturbed`, `drifted` (main drift test), `legacy` (hardest: no codes, merged value and unit, new names, dates and unit spellings) and single changes `renamed`, `split`, `merged`, `date_format`, `unit_spelling`, `negation_phrase`, `missing_unit`, `uncoded`. MIMIC also has `wide` (every column of the original table) and `headerless` (every column, no column names).

`04c_map_layouts.py` repeats the one-time column map over 10 column orders and example sets per layout, because one wrong map corrupts a whole table. `--search` repairs the saved maps and runs a control that searches from random maps without an LLM; `--score` writes `table_layouts.csv`. `04d_matchers.py` runs Magneto and COMA on the same layouts and writes `table_matchers.csv` and `table_matcher_tests.csv`. After a search, a wrong map may pass every check, so always read its `ties`.

Layer 2 assumes the hospital's own patient and encounter lists are available (`patients.jsonl.gz`, `encounters.jsonl.gz`, both built from source tables, not from references).

### Running the study: one script, one notebook

One command runs the whole study in order and skips every step already finished (`results/done.csv`):

| Where | How | GPU |
|---|---|---|
| Your computer | `python run_study.py` (`--status` lists what is left) | your own: 12 GB or more per 7-8B model with vLLM (Linux/WSL2), or any OpenAI-compatible server at the addresses in `config.yaml` |
| Kaggle | `python run_study.py --pack`, upload `run_package/dataset`, open `run_study.ipynb` with GPU T4 x2, Save & Run All | 2 x T4, both models at once |
| Colab | put `project.dat` in `My Drive/fhir-guard/`, open `run_study.ipynb`, T4 runtime, Run all; saved to Drive every 10 minutes | 1 x T4, one model at a time |

The notebook only unpacks the project and calls `run_study.py`, so all three run the same steps with the same scripts.
**One go:** the same command runs all 241 steps of the paper, the comparisons added later included: B1 (rules), then every LLM step (column maps, MAP, MAPR, HYBRID, B4, GUARD, B5, judge, Qwen 32B maps),
the published matchers (Magneto, COMA, Magneto + LLM rerank), the OMOP table, the confirmation study (all its arms and ablations), then the analysis (MAPS search, MAPS conversions, validation, scoring, GUARD's risk control, all secondary analyses and the paper tables),
which starts only when every LLM step is done and needs no GPU. On Kaggle or Colab it runs in a session **without** a GPU, to save GPU hours. Before running LLM steps on your own computer, make sure it is sufficient: the script checks the GPU
and stops with a message when it is not. Bring cloud results home with `python run_study.py --continue-from results.tar.gz`.

#### Step by step

Nothing is trained: the GPUs only run three existing models (Qwen2.5-7B, Llama-3.1-8B, Qwen2.5-32B) on the records.
Each time, start on your own computer:

```
python run_study.py --status          # what is done and what is left
python run_study.py --pack            # makes run_package/dataset/project.dat, with the results so far
python run_study.py --pack --fresh    # the same without results: the study starts from the beginning
```
Use `--fresh` only for the first upload of a run from scratch. After that use `--pack`, so finished steps are kept.

**Kaggle (2 x T4, both models at once, one per GPU; 30 GPU-hours a week)**
1. Kaggle -> Datasets -> New Dataset: upload `run_package/dataset/project.dat`, private, named `fhir-guard-study`.
2. Code -> New Notebook -> File -> Import Notebook: choose `run_study.ipynb`.
3. Add Input -> the dataset `fhir-guard-study`.
4. Settings: Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
5. Save Version -> **Save & Run All (Commit)**. It runs for up to 10.5 hours with the browser closed.
6. Download `results.tar.gz` from the version's Output tab, then on your computer:
   `python run_study.py --continue-from results.tar.gz`, then `--status`, then `--pack`.
7. Upload the new `project.dat` as a new version of the dataset and Save & Run All again,
   until `--status` shows every GPU step done.

From the command line instead (set the environment variable `KAGGLE_USERNAME` to your Kaggle name before `--pack`): `kaggle datasets create -p run_package/dataset` (later
`kaggle datasets version -p run_package/dataset -m "next"`), `kaggle kernels push -p run_package/kernel`,
`kaggle kernels status <your-kaggle-name>/fhir-guard-study-run`,
`kaggle kernels output <your-kaggle-name>/fhir-guard-study-run -p kaggle_out`.

**Colab (1 x T4, one model at a time; free sessions disconnect)**
1. In Google Drive make `My Drive/fhir-guard/` and put `project.dat` in it.
2. colab.research.google.com -> File -> Upload notebook -> `run_study.ipynb`. In the first code cell set `WITHOUT_32B = True`: Qwen2.5-32B needs
   30 GB of GPU memory and does not fit on one T4. Everything else runs, and the tables then have no rows for that model. To repeat its rows as well, use Kaggle.
3. Runtime -> Change runtime type -> **T4 GPU**; Runtime -> **Run all**; allow Drive access.
4. Results are saved to `My Drive/fhir-guard/results.tar.gz` every 10 minutes. After a disconnect, open the
   notebook and Run all again: it continues.
5. Download `results.tar.gz` and run `python run_study.py --continue-from results.tar.gz` on your computer.

**Your own computer**
```
pip install -r requirements.txt   # once; Java 17 is also needed for the HL7 validator
python run_study.py
```
With Linux or WSL2 and 30 GB of GPU memory or more it runs everything. With one GPU of 12 to 29 GB use `python run_study.py --without-32b`,
which leaves out Qwen2.5-32B. With a smaller GPU it runs only what it safely can, and says so. The final analysis needs no GPU and runs here once every GPU step is done.

#### How long it takes from scratch

Measured on Kaggle (every step's time is in `results/done.csv`); the other rows are estimates from those times. Nothing is trained, so this is the time
the three models need to answer, plus the CPU analysis.

| Hardware | GPU part | Qwen2.5 32B rows | Sessions | Then: analysis on CPU |
|---|---|---|---|---|
| **Kaggle, GPU T4 x2** (recommended) | **about 38 h** (Llama 8B and Qwen 7B run side by side, one per GPU, about 28 h; Qwen2.5 32B on both GPUs, 6.4 h; matcher retrieval, 2.3 h; start-up of each session) | yes | at least 4 sessions of up to 10.5 h; with the free 30 GPU-hours a week it spans 2 weeks | about 5-7 h |
| Kaggle, one T4 | Kaggle offers GPU T4 x2 or P100 only, and vLLM does not run on the P100: choose T4 x2 | | | |
| **Colab, 1 x T4** (`WITHOUT_32B = True`) | about 54-56 h (the two models one after the other) | no: 32B needs 30 GB | many sessions: free sessions disconnect and have usage limits, so Colab Pro or pay-as-you-go is more practical | about 5-7 h |
| **Your computer, RTX 4080 16 GB** (Linux or WSL2, `--without-32b`) | about 25-35 h (estimate: about twice as fast as a T4 for the models; the HL7 validation inside B4, GUARD and B5 runs on the CPU and does not speed up) | no: 32B needs 30 GB | one run; it can be stopped and started again | about 4-7 h |
| Your computer, 30 GB or more of GPU memory (for example 2 x RTX 4090, A100 40 GB) | shorter than Kaggle | yes | one run | about 4-7 h |

Optional, before level 3: build the datasets again (level 4), about 1 hour on a CPU. On a GPU with less than 30 GB, the rows for Qwen2.5 32B can still be
checked from the saved model outputs with level 2.

The longest single chain is Llama on MIMIC (about 12 h). The judge adds about 25 minutes per GUARD run (8 runs).
Steps cut by the time limit keep their saved records and continue in the next session.

### Pilot runs

`python scripts/03b_pilot_sample.py` draws development records from train-split patients only. With `FG_SAMPLE=pilot`, every script uses them and writes to `results/pilot`. **Pilot numbers are for design decisions, not for the paper.**

### Running the LLM experiments

Use a GPU with 16 GB or more. Set `conversion: workers` to 16 to 32 and serve the model with vLLM, which answers many requests at once.
Baselines need only `--split test`. B4 and GUARD need all splits, because the risk controller is trained and calibrated on the others.
Runs resume where they stopped. Time 200 records first and scale up from that.

On a small laptop, keep `workers: 1`, run one script at a time and use the CPU for the LLM.

## Data decisions (report these in the paper)

1. **Synthea time zone.** Synthea writes FHIR times in the computer's local zone but CSV times in UTC. It is run with the JVM set to UTC.
2. **Synthea dose.** Its CSV has no dose column. The strength in the RxNorm name (one ingredient, simple unit) is added as `DOSE` and `DOSE_UNIT` in the source and as `doseQuantity` in the reference. It is a strength per unit, not a prescribed regimen. Below 1 mg it is written in mcg.
3. **Synthea lab precision.** The CSV rounds to one decimal, so the reference is compared at CSV precision. Rows rounded away to zero are dropped.
4. **No known allergy.** Synthea has no such record. One is added for each patient without allergies, so negation can be tested.
5. **MIMIC medications.** Only orders with one drug row are used. Dose ranges, rows without a code, and references without a start time or dose are dropped and counted in `data_report.md`.
6. **MIMIC has no allergy table**, so negation and allergy results come from Synthea only.
7. **Lab code equivalence** uses the published MIT-LCP `d_labitems_to_loinc` map.
8. **Terminology** is a site dictionary built from the two datasets, not full LOINC, SNOMED CT or RxNorm.

## Statistical guarantee

The controller uses Learn-then-Test with a Hoeffding-Bentkus bound: with probability at least 90%, the expected severity-weighted loss among *accepted* records is at or below the target. It assumes calibration and test records are exchangeable. Records from the same patient are correlated, so the guarantee is approximate for MIMIC (100 patients), and it is not expected to hold under drift, which is what RQ4 measures.

Certifying 1% at 90% confidence needs at least 230 accepted, error-free calibration records.

## Licences

MIMIC-IV demo and MIMIC-IV demo on FHIR: ODbL, PhysioNet. Cite both datasets. Do not attempt re-identification.
