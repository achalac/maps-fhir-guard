"""Equivalence-aware comparison, error taxonomy and severity.

compare() returns one entry per wrong field. Two values that mean the same thing
(1 g = 1000 mg, 10:00Z = 06:00-04:00, itemid = its LOINC code) are not errors.
"""
import re
from datetime import datetime

from .common import cached, load_yaml
from .fields import NO_ALLERGY_TEXT
from .retrieval import same_concept, terminology

SEVERITY = load_yaml("rules/severity.yaml")
WEIGHTS = SEVERITY["weights"]
RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}

_UNITS, _UNITS_LOWER = {}, {}
for _name, (_dim, _factor, _spellings) in load_yaml("rules/units.yaml").items():
    for _s in _spellings:
        _UNITS[_s] = (_dim, float(_factor))
for _s, _v in _UNITS.items():
    _UNITS_LOWER.setdefault(_s.lower(), _v)


# ---------- normalisation ----------
@cached
def parse_unit(unit):
    """(dimension, factor) for a known unit, (raw text, 1) otherwise, None if empty."""
    if unit is None or not str(unit).strip():
        return None
    u = str(unit).strip()
    return _UNITS.get(u) or _UNITS_LOWER.get(u.lower()) or (u.lower(), 1.0)


@cached
def is_known_unit(unit):
    u = str(unit or "").strip()
    return u in _UNITS or u.lower() in _UNITS_LOWER


@cached
def parse_number(x):
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def parse_date(x):
    """(datetime, has_time) or None."""
    if not x:
        return None
    try:
        return datetime.fromisoformat(str(x).strip()), len(str(x).strip()) > 10
    except ValueError:
        return None


@cached
def norm_code(code):
    """Codes must match exactly. Only an 11-digit NDC may be written with or without hyphens."""
    if code is None:
        return None
    code = str(code).strip().upper()
    plain = code.replace("-", "")
    return plain if len(plain) == 11 and plain.isdigit() else code


def high_alert_class(text):
    text = str(text or "").lower()
    for group, names in SEVERITY["high_alert"].items():
        if any(re.search(rf"\b{n}", text) for n in names):
            return group
    return None


# ---------- field comparisons ----------
def _error(field, kind, rule, ref, gen, level=None):
    return {"field": field, "type": kind, "rule": rule,
            "severity": level or SEVERITY["rules"][rule]["level"], "ref": ref, "gen": gen}


def compare_quantity(ref, gen, rtype, high_alert):
    """Compare value and unit together, after converting both to a common unit."""
    r, g = parse_number(ref["value"]), parse_number(gen["value"])
    if ref["value"] is None and gen["value"] is None:
        return None
    if ref["value"] is None:
        return _error("value", "hallucinated", "hallucinated_field", None, gen["value"])
    if gen["value"] is None:
        return _error("value", "omission", "omission", ref["value"], None)
    if r is None or g is None:                         # text results such as "NEG"
        if r is None and str(ref["value"]).strip().lower() == str(gen["value"]).strip().lower():
            return None
        return _error("value", "value", "lab_value_wrong" if rtype == "lab" else "dose_ratio_lt_2",
                      ref["value"], gen["value"])
    ref_u = parse_unit(ref["unit"])
    shown = [f"{ref['value']} {ref['unit']}", f"{gen['value']} {gen['unit']}"]
    # FHIR quantities carry a machine code and a display unit; both must be right.
    for unit in dict.fromkeys([gen["unit"], gen.get("unit_text")]):
        gen_u = parse_unit(unit)
        if gen["unit_text"] != gen["unit"]:
            shown[1] = f"{gen['value']} code={gen['unit']} unit={gen['unit_text']}"
        if ref_u is None and gen_u is None:
            ratio = _ratio(r, g)
        elif ref_u is None:
            return _error("unit", "hallucinated", "hallucinated_field", *shown)
        elif gen_u is None:
            return _error("unit", "omission", "omission", *shown)
        elif ref_u[0] != gen_u[0]:
            return _error("unit", "unit", "dose_error_high_alert" if high_alert else "unit_not_comparable", *shown)
        else:
            ratio = _ratio(r * ref_u[1], g * gen_u[1])
        if ratio <= 1.001:
            continue
        field = "unit" if _ratio(r, g) <= 1.001 else "value"
        if rtype == "lab":
            rule = "lab_ratio_ge_10" if ratio >= 9.99 else "lab_value_wrong"
        elif ratio >= 9.99:
            rule = "dose_ratio_ge_10"
        elif high_alert:
            rule = "dose_error_high_alert"
        else:
            rule = "dose_ratio_2_to_10" if ratio >= 2 else "dose_ratio_lt_2"
        return _error(field, field, rule, *shown)
    return None


def _ratio(a, b):
    if a == b:
        return 1.0
    if a == 0 or b == 0 or (a < 0) != (b < 0):
        return float("inf")
    return max(abs(a / b), abs(b / a))


def compare_date(ref, gen):
    if ref is None and gen is None:
        return None
    if gen is None:
        return _error("date", "omission", "omission", ref, None)
    if ref is None:
        return _error("date", "hallucinated", "hallucinated_field", None, gen)
    a, b = parse_date(ref), parse_date(gen)
    if b is None:
        return _error("date", "date_time", "date_shift_ge_1_day", ref, gen)
    (a, a_time), b = a, b[0]
    same_day = a.date() == b.date()
    if not a_time:                                     # only a date is known
        return None if same_day else _error("date", "date_time", "date_shift_ge_1_day", ref, gen)
    if a.tzinfo and b.tzinfo and a == b:
        return None
    if a.replace(tzinfo=None) == b.replace(tzinfo=None):
        if a.tzinfo is None:                           # source has no zone to preserve
            return None
        return _error("date", "date_time", "time_zone_loss", ref, gen)
    return _error("date", "date_time", "time_shift_same_day" if same_day else "date_shift_ge_1_day", ref, gen)


def compare_dates(ref, gen):
    """Every start date stated in the output must be right. Reports the worst one."""
    found = [compare_date(ref, d) for d in gen["dates"] or [None]]
    return max(filter(None, found), key=lambda e: RANK[e["severity"]], default=None)


def _names(rtype):
    """{normalised code: names} for the dictionary in use."""
    return _index(id(terminology()), rtype)


@cached
def _index(_dictionary, rtype):
    index = {}
    for _, code, display, _ in terminology().get(rtype, []):
        index.setdefault(norm_code(code), []).append(display)
    return index


def compare_code(ref, gen, rtype, high_alert=None):
    """ref['equivalent'] lists every accepted [system, code] pair for the concept."""
    accepted = {}
    for system, code in ref["equivalent"]:
        accepted.setdefault(norm_code(code), []).append(system)
    if gen["code"] is None:
        return _error("code", "omission", "omission", ref["code"], None)
    for system, code in gen["codings"]:
        if norm_code(code) not in accepted:
            if rtype == "medication":              # the stated drug can be the high-alert one
                stated = _names(rtype).get(norm_code(code), [])
                high_alert = high_alert or high_alert_class(" ".join(map(str, [gen["text"], *stated])))
            return _error("code", "code", "wrong_code_high_alert" if high_alert else "wrong_code", ref["code"], code)
        if system not in accepted[norm_code(code)]:
            return _error("code", "coding_system", "wrong_coding_system", accepted[norm_code(code)][0], system)
    names = [ref["text"]] + [name for code in accepted for name in _names(rtype).get(code, [])]
    if gen["text"] and not (rtype == "allergy" and NO_ALLERGY_TEXT.search(str(gen["text"]))) and not same_concept(gen["text"], names):
        return _error("name", "name", "wrong_name", ref["text"], gen["text"])
    return None


def compare_reference(field, ref, gen):
    rule = "wrong_patient" if field == "patient" else "wrong_encounter"
    if ref == gen:
        return None
    if gen is None:
        return _error(field, "omission", "omission", ref, None)
    if ref is None:
        return _error(field, "hallucinated", "hallucinated_field", None, gen)
    return _error(field, "reference", rule, ref, gen)


def compare(ref, gen, rtype):
    """List of field errors between the reference and the generated flat record."""
    errors = [compare_reference("patient", ref["patient"], gen["patient"]),
              compare_dates(ref["date"], gen)]
    if rtype == "allergy":
        if ref["negated"] != gen["negated"]:
            errors.append(_error("negated", "negation", "negation_changed", ref["negated"], gen["negated"]))
        elif gen["code"] is None and not gen["text"]:
            errors.append(_error("code", "omission", "allergy_dropped", ref["code"], None))
        else:
            errors.append(compare_code(ref, gen, rtype))
    else:
        alert = high_alert_class(ref["text"]) if rtype == "medication" else None
        errors += [compare_reference("encounter", ref["encounter"], gen["encounter"]),
                   compare_code(ref, gen, rtype, alert), compare_quantity(ref, gen, rtype, alert)]
        if rtype == "medication" and gen["frequency"] is not None and ref["frequency"] is None:
            errors.append(_error("frequency", "hallucinated", "hallucinated_field", None, gen["frequency"]))
    return [e for e in errors if e]


def worst_severity(errors):
    return max((e["severity"] for e in errors), key=RANK.get, default="none")


def shifted_severity(errors, step):
    """Sensitivity analysis: worst severity when every author-set level moves one step up (+1) or down (-1)."""
    names = list(RANK)
    levels = [RANK[e["severity"]] + (step if SEVERITY["rules"][e["rule"]]["source"] == "authors" else 0) for e in errors]
    return names[max((min(max(v, 1), 3) for v in levels), default=0)]


def loss(errors):
    """Severity-weighted loss of one record, in [0, 1]."""
    return WEIGHTS[worst_severity(errors)]
