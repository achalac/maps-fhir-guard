"""Schema-drift and stress suite.

Each function takes a record and returns a changed copy. The meaning stays the same,
so the reference is unchanged, except in missing_unit, where the correct output is
"no unit" and the reference is updated to match, and in uncoded, where every code
with the same name is accepted because the source cannot tell them apart.
"""
import copy
import random
import re

from . import retrieval
from .common import CONFIG, load_yaml

RENAME = {
    "PATIENT": "pt_ref", "ENCOUNTER": "visit_no", "START": "commenced", "DATE": "collected",
    "CODE": "concept_id", "DESCRIPTION": "item_name", "DOSE": "qty", "DOSE_UNIT": "qty_uom",
    "VALUE": "result", "UNITS": "uom", "CATEGORY": "grp", "SYSTEM": "vocab",
    "subject_id": "pt_ref", "hadm_id": "visit_no", "starttime": "commenced", "charttime": "collected",
    "drug": "item_name", "label": "item_name", "ndc": "pack_code", "formulary_drug_cd": "local_item",
    "itemid": "concept_id", "prod_strength": "pack_desc", "dose_val_rx": "qty", "dose_unit_rx": "qty_uom",
    "valuenum": "result", "valueuom": "uom", "route": "rte", "fluid": "specimen_kind",
    "ref_range_lower": "lo", "ref_range_upper": "hi",
    # columns that only appear in the full MIMIC tables
    "pharmacy_id": "rx_no", "poe_id": "order_no", "poe_seq": "order_seq", "order_provider_id": "prescriber",
    "stoptime": "ceased", "drug_type": "item_kind", "gsn": "seq_no", "form_rx": "form", "form_val_disp": "disp_qty",
    "form_unit_disp": "disp_uom", "doses_per_24_hrs": "per_day", "labevent_id": "event_no", "specimen_id": "sample_no",
    "storetime": "filed", "value": "result_text", "flag": "flg", "priority": "prio", "comments": "note", "category": "grp",
}
# A second, independent set of names in the style of a commercial hospital system. Written before the final run, never tuned on.
VENDOR = {
    "PATIENT": "PAT_ID", "ENCOUNTER": "PAT_ENC_CSN_ID", "START": "START_DATE", "DATE": "SPECIMEN_TAKEN_TIME",
    "CODE": "CONCEPT_CODE", "DESCRIPTION": "DISPLAY_NAME", "DOSE": "DISCRETE_DOSE", "DOSE_UNIT": "DOSE_UNIT_NAME",
    "VALUE": "ORD_NUM_VALUE", "UNITS": "REFERENCE_UNIT", "CATEGORY": "ALLERGEN_TYPE", "SYSTEM": "CODE_SYSTEM",
    "subject_id": "PAT_ID", "hadm_id": "PAT_ENC_CSN_ID", "starttime": "START_DATE", "charttime": "SPECIMEN_TAKEN_TIME",
    "drug": "MED_DISPLAY_NAME", "label": "COMPONENT_NAME", "ndc": "NDC_CODE", "formulary_drug_cd": "LOCAL_MED_CODE",
    "itemid": "COMPONENT_ID", "prod_strength": "PRODUCT_STRENGTH", "dose_val_rx": "DISCRETE_DOSE", "dose_unit_rx": "DOSE_UNIT_NAME",
    "valuenum": "ORD_NUM_VALUE", "valueuom": "REFERENCE_UNIT", "route": "ADMIN_ROUTE", "fluid": "SPECIMEN_TYPE",
    "ref_range_lower": "REFERENCE_LOW", "ref_range_upper": "REFERENCE_HIGH",
    "pharmacy_id": "ORDER_MED_ID", "poe_id": "ORDER_ID", "poe_seq": "ORDER_LINE", "order_provider_id": "AUTH_PROV_ID",
    "stoptime": "END_DATE", "drug_type": "COMPONENT_TYPE", "gsn": "GENERIC_SEQ_NO", "form_rx": "DOSE_FORM", "form_val_disp": "DISP_QTY",
    "form_unit_disp": "DISP_UNIT", "doses_per_24_hrs": "DAILY_FREQ", "labevent_id": "RESULT_ID", "specimen_id": "SPECIMEN_ID",
    "storetime": "RESULT_TIME", "value": "ORD_VALUE", "flag": "RESULT_FLAG", "priority": "ORDER_PRIORITY",
    "comments": "COMPONENT_COMMENT", "category": "LAB_CATEGORY",
}
PUBLIC = load_yaml("rules/public_names.yaml")
VALUE_COLS = {"DOSE": "DOSE_UNIT", "VALUE": "UNITS", "dose_val_rx": "dose_unit_rx", "valuenum": "valueuom"}
DATE_COLS = ("START", "DATE", "starttime", "charttime", "stoptime", "storetime")
LINK_COLS = ("PATIENT", "ENCOUNTER", "subject_id", "hadm_id")
UNIT_SPELLINGS = {"mcg": ["µg", "ug", "microgram"], "mg": ["MG", "milligram"], "unit": ["IU", "U"],
                  "UNIT": ["IU", "U"], "mL": ["cc", "ml"], "g": ["gm", "gram"], "gm": ["g", "gram"]}
CODE_COLS = ("CODE", "SYSTEM", "ndc", "formulary_drug_cd", "itemid")
NO_ALLERGY_PHRASES = ["NKA", "Patient denies any allergies", "No known allergies"]


def _row(record):
    return next(iter(record["source"].values()))


def _rng(record, name):
    return random.Random(f"{CONFIG['seed']}:{name}:{record['id']}")


def rename_columns(record, names=RENAME):
    table, row = next(iter(record["source"].items()))
    record["source"] = {"extract_7": {names[k]: v for k, v in row.items()}}


def vendor_names(record):
    rename_columns(record, VENDOR)


def public_names(record, model):
    """Column names of a public data model (rules/public_names.yaml), for the confirmation study."""
    concept, names = PUBLIC["concepts"][record["type"]], PUBLIC["names"][model][record["type"]]
    rename_columns(record, {column: names[c] for column, c in concept.items()})


def shortened(record):
    """Original names without vowels: subject_id becomes sbjct_d."""
    rename_columns(record, {c: c[0] + re.sub("[aeiouAEIOU]", "", c[1:]) for c in _row(record)})


def all_columns(record):
    """Every column of the original table, as a hospital would export it (MIMIC only, where the raw table is kept)."""
    table, row = next(iter(record["source"].items()))
    record["source"] = {table: {**record.get("all_columns", {}), **row}}


def headerless(record):
    """An export without column names: c1, c2, ..."""
    record["source"] = {"extract_7": {f"c{i}": v for i, v in enumerate(_row(record).values(), 1)}}


def split_table(record):
    """One table becomes two, linked by a row key."""
    row, split = _row(record), {}
    head = {k: v for k, v in row.items() if k in LINK_COLS or k in DATE_COLS}
    split["record_header"] = {"row_id": "1", **head}
    split["record_detail"] = {"header_row_id": "1", **{k: v for k, v in row.items() if k not in head}}
    record["source"] = split


def merge_value_unit(record):
    """Value and unit move into one text column, e.g. DOSE = '50 mcg'."""
    row = _row(record)
    for value, unit in VALUE_COLS.items():
        if value in row:
            row[value] = f"{row[value]} {row.pop(unit)}".strip()


def date_format(record):
    """2024-03-14T09:30:00Z becomes 14-Mar-2024 09:30:00 UTC (no day/month ambiguity)."""
    row = _row(record)
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    for col in DATE_COLS:
        if row.get(col):
            y, m, d = row[col][:10].split("-")
            rest = row[col][10:].replace("T", " ").replace("Z", " UTC")
            row[col] = f"{d}-{months[int(m) - 1]}-{y}{rest}"


def unit_spelling(record):
    row = _row(record)
    for unit in VALUE_COLS.values():
        if row.get(unit) in UNIT_SPELLINGS:
            row[unit] = _rng(record, "unit").choice(UNIT_SPELLINGS[row[unit]])


def negation_phrase(record):
    row = _row(record)
    if record["type"] == "allergy" and record["ref"]["negated"]:
        row["DESCRIPTION"] = _rng(record, "neg").choice(NO_ALLERGY_PHRASES)
        row.update({c: "" for c in ("CODE", "SYSTEM") if c in row})


def missing_unit(record):
    """The unit is absent. The right answer is to leave it out, not to guess."""
    row = _row(record)
    for unit in VALUE_COLS.values():
        if row.get(unit):
            row[unit] = ""
            record["ref"]["unit"] = record["ref"]["unit_text"] = None


def uncoded(record):
    """The source has names but no codes, as in many legacy systems. The code must be looked up."""
    row = _row(record)
    name = row.get("DESCRIPTION") or row.get("label") or row.get("drug")
    record["ref"]["equivalent"] += retrieval.same_name(record, name)
    for col in CODE_COLS:
        row.pop(col, None)


def perturb(record):
    """Contamination control: new identifiers and shuffled column order, same schema."""
    rng, row = _rng(record, "perturb"), _row(record)
    table = next(iter(record["source"]))
    for col, field in (("PATIENT", "patient"), ("subject_id", "patient"), ("ENCOUNTER", "encounter"), ("hadm_id", "encounter")):
        if row.get(col):
            new = "".join(rng.choice("0123456789") if c.isdigit() else rng.choice("abcdef") if re.match("[a-f]", c) else c
                          for c in row[col])
            row[col] = new
            if field in record["ref"]:
                record["ref"][field] = new
    items = list(row.items())
    rng.shuffle(items)
    record["source"] = {table: dict(items)}


# Order matters inside "full": values change first, then the layout.
CONDITIONS = {
    "known": [],
    "perturbed": [perturb],
    "renamed": [rename_columns],
    "split": [split_table],
    "merged": [merge_value_unit],
    "date_format": [date_format],
    "unit_spelling": [unit_spelling],
    "negation_phrase": [negation_phrase],
    "missing_unit": [missing_unit],
    "uncoded": [uncoded],
    "drifted": [unit_spelling, negation_phrase, date_format, rename_columns],   # main drift condition
    "legacy": [uncoded, unit_spelling, negation_phrase, merge_value_unit, date_format, rename_columns],   # hardest
    "wide": [all_columns, unit_spelling, date_format, rename_columns],                       # nothing removed from the table
    "headerless": [all_columns, unit_spelling, negation_phrase, date_format, headerless],    # and no column names
}


def apply(record, condition):
    record = copy.deepcopy(record)
    for step in CONDITIONS[condition]:
        step(record)
    record["condition"] = condition
    return record
