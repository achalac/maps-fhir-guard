"""Downstream decision checks, run on the reference and on the converted record.

A flip is any difference in output. Only the converted record changes; the rest of
the patient's chart is taken from the reference on both sides.
"""
from .common import load_yaml
from .retrieval import terminology
from .scoring import norm_code, parse_number, parse_unit

RULES = load_yaml("rules/decision_rules.yaml")
_display = None


def coded_name(rtype, flat):
    """Name that clinical software would see: looked up from the code, else the free text."""
    global _display
    if _display is None:
        _display = {t: {norm_code(code): d for _, code, d, _ in rows} for t, rows in terminology().items()}
    return str(_display.get(rtype, {}).get(norm_code(flat["code"])) or flat["text"] or "").lower()


def _in_base(value, unit):
    v, u = parse_number(value), parse_unit(unit)
    return (None, None) if v is None or u is None else (u[0], v * u[1])


def allergy_alerts(allergies, drugs):
    alerts = set()
    for name, rule in RULES["allergy_classes"].items():
        if any(w in a for a in allergies for w in rule["allergen"]):
            alerts |= {(name, w) for d in drugs for w in rule["drugs"] if w in d}
    return alerts


def dose_check(name, flat):
    for drug, (limit, unit) in RULES["max_single_dose"].items():
        if drug in name:
            dim, dose = _in_base(flat["value"], flat["unit"])
            limit_dim, limit = _in_base(limit, unit)
            if dim != limit_dim:
                return "not checked"
            return "high" if dose > limit else "ok"
    return "no rule"


def lab_flag(flat, low, high, unit):
    dim, value = _in_base(flat["value"], flat["unit"])
    _, factor = parse_unit(unit)
    if dim != parse_unit(unit)[0]:
        return "not checked"
    if low is not None and value < low * factor:
        return "low"
    return "high" if high is not None and value > high * factor else "normal"


def decide(record, flat, context):
    """All decision outputs that this record can influence."""
    rtype = record["type"]
    if flat is None:
        return {"record": "missing"}
    out = {"patient": flat["patient"]}       # a wrong patient link sends the alert to the wrong chart
    if rtype == "medication":
        name = coded_name(rtype, flat)
        out["allergy"] = sorted(allergy_alerts([a.lower() for a in context["allergies"]], [name]))
        out["dose"] = dose_check(name, flat)
    elif rtype == "allergy":
        name = "" if flat["negated"] else coded_name(rtype, flat)
        out["allergy"] = sorted(allergy_alerts([name], [m.lower() for m in context["medications"]]))
        out["no_known_allergy"] = flat["negated"]
    else:
        accepted = {norm_code(c) for _, c in record["ref"]["equivalent"]}
        same_test = norm_code(flat["code"]) in accepted
        if "range" in record:                                    # printed on the MIMIC row
            low, high, unit = record["range"]
            out["flag"] = lab_flag(flat, low, high, unit) if same_test and parse_unit(unit) else "not checked"
        elif str(flat["code"]) in RULES["lab_ranges"]:
            out["flag"] = lab_flag(flat, *RULES["lab_ranges"][str(flat["code"])])
        else:
            out["flag"] = "no rule"
        rule = RULES["hba1c_measure"]
        if context["diabetes"] and record["dataset"] == "synthea":
            out["hba1c_poor_control"] = (flat["code"] == rule["loinc"]
                                         and (parse_number(flat["value"]) or 0) > rule["poor_control_above"])
    return out


def flips(record, flat, context):
    """Names of the decisions that differ between the reference and the converted record."""
    a, b = decide(record, record["ref"], context), decide(record, flat, context)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
