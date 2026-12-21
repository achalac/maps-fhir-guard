# Data validation report

## Source rows matched to reference FHIR

| Batch | Type | Counts |
|---|---|---|
| mimic | medication | source_rows 18,087, single_drug_orders 12,382, matched 12,382, kept 10,989, no_single_source_dose_or_start 874, no_source_code 12, reference_lacks_start_or_dose 507 |
| mimic | lab | source_rows 107,727, numeric 95,246, matched 95,246, kept 95,246 |
| synthea_A0 | medication | source_rows 32,544, matched 32,456, kept_with_dose 19,135 |
| synthea_A0 | lab | source_rows 175,080, matched 172,273, kept_at_csv_precision 171,748 |
| synthea_A0 | allergy | source_rows 1,108, matched 1,108, no_known_allergy_added 932 |
| synthea_B0 | medication | source_rows 26,055, matched 25,969, kept_with_dose 15,454 |
| synthea_B0 | lab | source_rows 137,407, matched 135,943, kept_at_csv_precision 135,739 |
| synthea_B0 | allergy | source_rows 1,237, matched 1,237, no_known_allergy_added 894 |
| synthea_B1 | medication | source_rows 30,860, matched 30,776, kept_with_dose 18,947 |
| synthea_B1 | lab | source_rows 144,912, matched 143,378, kept_at_csv_precision 142,899 |
| synthea_B1 | allergy | source_rows 1,160, matched 1,160, no_known_allergy_added 940 |
| synthea_B2 | medication | source_rows 30,411, matched 30,337, kept_with_dose 17,219 |
| synthea_B2 | lab | source_rows 146,703, matched 145,099, kept_at_csv_precision 144,790 |
| synthea_B2 | allergy | source_rows 1,248, matched 1,248, no_known_allergy_added 908 |
| synthea_B3 | medication | source_rows 33,059, matched 32,995, kept_with_dose 17,249 |
| synthea_B3 | lab | source_rows 169,128, matched 166,937, kept_at_csv_precision 166,559 |
| synthea_B3 | allergy | source_rows 924, matched 924, no_known_allergy_added 977 |
| synthea_B4 | medication | source_rows 28,842, matched 28,746, kept_with_dose 18,276 |
| synthea_B4 | lab | source_rows 130,321, matched 128,862, kept_at_csv_precision 128,428 |
| synthea_B4 | allergy | source_rows 1,200, matched 1,200, no_known_allergy_added 934 |

## Integrity

- Pairs: 328,589, patients: 6,893
- Duplicate pair ids: 0
- Patients in more than one split: 0
- Dictionary codes: 5,438
- Codes with a plausible range: 831

## Rule-based mapper vs reference (all pairs)

| Dataset | Type | n | Exact match | Mismatches |
|---|---|---|---|---|
| mimic | lab | 95,246 | 100.00% | none |
| mimic | medication | 10,989 | 100.00% | none |
| synthea | allergy | 12,462 | 100.00% | none |
| synthea | lab | 103,612 | 100.00% | none |
| synthea | medication | 106,280 | 100.00% | none |

Example mismatches:

- none

## HL7 validator pass rate (errors only, offline terminology)

| Dataset | Resource | n | Pass |
|---|---|---|---|
| synthea | rule-based mapper output | 300 | 100.0% |
| mimic | rule-based mapper output | 300 | 100.0% |

## Study sample

| Dataset | Type | Split | Records | Patients |
|---|---|---|---|---|
| mimic | lab | calibration | 630 | 42 |
| mimic | lab | test | 630 | 42 |
| mimic | lab | train | 240 | 16 |
| mimic | medication | calibration | 624 | 42 |
| mimic | medication | test | 634 | 42 |
| mimic | medication | train | 242 | 16 |
| synthea | allergy | calibration | 225 | 225 |
| synthea | allergy | test | 250 | 250 |
| synthea | allergy | train | 125 | 125 |
| synthea | lab | calibration | 627 | 627 |
| synthea | lab | test | 583 | 583 |
| synthea | lab | train | 290 | 290 |
| synthea | medication | calibration | 598 | 598 |
| synthea | medication | test | 593 | 593 |
| synthea | medication | train | 309 | 309 |
