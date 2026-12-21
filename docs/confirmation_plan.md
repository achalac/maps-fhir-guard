# Confirmation study: plan, written before any result

Date: 20 December 2026. The SHA-256 of this file and of the code and data below was stamped in a public time archive
(OpenTimestamps, file `confirmation_lock.txt.ots`) before the first run.

## Why
The main study had a secondary result: our table checks and search, started from the column map of the Magneto matcher, left fewer wrong
maps (5 of 400) than when started from an LLM's map (43 to 48 of 400). That setting was noticed after the results were known. So it may
be partly luck. This study tests it once more on patients, column names and column orders that played no part in that choice.

## Main method (fixed)
MAPS = label-free table checks + check-guided search, started from a given column map. Main setting here: the starting map is
Magneto's (retriever and one-to-one step, no LLM). Code, checks, search limits and Magneto settings are those of the main study, unchanged.

## Data (fixed)
- Patients: the study's calibration patients (42 MIMIC-IV demo, 1,224 Synthea; 2,704 records). No column map was ever scored on them.
- 5 table types x 10 new naming styles x 6 new column orders (200 to 205, different for each style) = 300 layouts, in 50 clusters
  (table type x naming style).
- Names: OMOP CDM, PCORnet CDM, i2b2, HL7 v2 fields, eICU, CDISC SDTM, OpenMRS, German, shortened names, no names (`rules/public_names.yaml`).

## Outcome
Wrong map: more than 5% of the table's records are wrong (as in the main study). Questions to a person count as NOT answered.

## Comparisons
1. **Prior work (main family, 8 tests):** Magneto, COMA, Magneto + LLM (3 models), LLM map (3 models).
2. Other LLM arms: look again (3), MAPR (3).
3. Other starting maps for the same search: LLM (3), COMA, Magneto + LLM (3), random maps without any matcher.
4. Ablations of MAPS: without the code dictionary; without patient and encounter lists; without the whole-table check; without the
   comparison with the source row; without swaps.
5. Closed model, 100 layouts (orders 200 and 201): Claude Opus 5.5 map, and the same map after our search.

## Test
Two-sided exact sign test on clusters (in how many clusters does one method have fewer wrong maps), Holm correction inside each family.
Exact McNemar on layouts is supporting evidence only.

**Claim "MAPS leaves fewer wrong maps than prior work"** only for methods with a corrected p below 0.05 in family 1.
For families 2 to 5 the same rule, reported as secondary. If a method is better than ours, that is reported in the same place.

## Reporting
All arms are reported, whatever the result. Nothing is changed and rerun after the results are known, except for a program error, which would be
described.
