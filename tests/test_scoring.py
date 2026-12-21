"""Scoring, severity and layer checks on small hand-written cases."""
import copy

import pytest

from fhirguard import drift, risk, scoring, stats
from fhirguard.fields import extract
from fhirguard.mapper import convert

SOURCE = {"medications": {"PATIENT": "P-1042", "ENCOUNTER": "E-7", "START": "2024-03-14T09:30:00Z", "CODE": "966221",
                          "DESCRIPTION": "levothyroxine sodium 0.05 MG Oral Tablet", "DOSE": "50", "DOSE_UNIT": "mcg"}}


def reference(resource, rtype="medication"):
    ref = extract(resource, rtype)
    ref["equivalent"] = ref.pop("codings")
    return ref


def record():
    return {"id": "x", "dataset": "synthea", "type": "medication", "source": copy.deepcopy(SOURCE),
            "ref": reference(convert(SOURCE))}


def rules(change, source=SOURCE):
    """Apply a change to a correct resource and return the triggered rule names."""
    resource = convert(source)
    change(resource)
    return [e["rule"] for e in scoring.compare(reference(convert(source)), extract(resource, "medication"), "medication")]


def set_dose(value, unit):
    def change(r):
        r["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"] = {"value": value, "unit": unit, "code": unit}
    return change


def test_worked_example_from_project_description():
    """50 mcg written as 50 mg is severe; a one-day date shift is moderate."""
    def change(r):
        set_dose(50, "mg")(r)
        r["authoredOn"] = "2024-03-13"
    assert set(rules(change)) == {"dose_ratio_ge_10", "date_shift_ge_1_day"}


@pytest.mark.parametrize("value,unit,expected", [
    (50, "ug", []), (50, "µg", []), (0.05, "mg", []), (50, "MCG", []),
    (100, "ug", ["dose_ratio_2_to_10"]), (60, "ug", ["dose_ratio_lt_2"]),
    (500, "ug", ["dose_ratio_ge_10"]), (50, "mL", ["unit_not_comparable"]), (50, None, ["omission"])])
def test_dose(value, unit, expected):
    assert rules(set_dose(value, unit)) == expected


def test_unit_code_and_display_must_agree():
    def change(r):
        r["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"] = {"value": 50, "unit": "mcg", "code": "mg"}
    assert rules(change) == ["dose_ratio_ge_10"]


def test_high_alert_drug_is_severe():
    source = {"medications": {**SOURCE["medications"], "DESCRIPTION": "insulin glargine", "DOSE": "10", "DOSE_UNIT": "unit"}}
    assert rules(set_dose(12, "unit"), source) == ["dose_error_high_alert"]


def test_wrong_code_on_high_alert_drug_is_severe():
    source = {"medications": {**SOURCE["medications"], "DESCRIPTION": "insulin glargine", "DOSE": "10", "DOSE_UNIT": "unit"}}
    wrong = lambda r: r["medicationCodeableConcept"]["coding"][0].update(code="1")
    assert rules(wrong, source) == ["wrong_code_high_alert"]


def test_shifted_severity_moves_only_author_levels():
    author, spec = {"rule": "omission", "severity": "moderate"}, {"rule": "wrong_code", "severity": "moderate"}
    assert [scoring.shifted_severity([author], s) for s in (-1, 0, 1)] == ["minor", "moderate", "severe"]
    assert [scoring.shifted_severity([spec], s) for s in (-1, 0, 1)] == ["moderate"] * 3
    assert scoring.shifted_severity([], 1) == "none"


@pytest.mark.parametrize("date,expected", [
    ("2024-03-14T09:30:00+00:00", []), ("2024-03-14T05:30:00-04:00", []),
    ("2024-03-14T09:30:00-04:00", ["time_zone_loss"]), ("2024-03-14T11:30:00Z", ["time_shift_same_day"]),
    ("2024-03-15T09:30:00Z", ["date_shift_ge_1_day"])])
def test_dates(date, expected):
    assert rules(lambda r: r.update(authoredOn=date)) == expected


def test_code_and_reference_rules():
    coding = lambda r: r["medicationCodeableConcept"]["coding"][0]
    assert rules(lambda r: coding(r).update(code="1")) == ["wrong_code"]
    assert rules(lambda r: coding(r).update(system="http://loinc.org")) == ["wrong_coding_system"]
    assert rules(lambda r: r["subject"].update(reference="Patient/P-9")) == ["wrong_patient"]


def test_negation():
    source = {"allergies": {"PATIENT": "P", "START": "2024-01-01", "CODE": "716186003", "SYSTEM": "SNOMED-CT",
                            "DESCRIPTION": "No known allergy", "CATEGORY": ""}}
    ref = reference(convert(source), "allergy")
    assert ref["negated"]
    wrong = convert(source)
    wrong["code"] = {"text": "Allergy to nuts"}
    assert [e["rule"] for e in scoring.compare(ref, extract(wrong, "allergy"), "allergy")] == ["negation_changed"]


def test_malformed_output_does_not_crash():
    bad = {"resourceType": "MedicationRequest", "subject": "P", "medicationCodeableConcept": [],
           "dosageInstruction": {"doseAndRate": [{"doseQuantity": {"value": {"a": 1}, "unit": ["mg"]}}]}}
    assert scoring.compare(record()["ref"], extract(bad, "medication"), "medication")


def test_blank_unit_text_is_flagged_and_does_not_crash():
    from fhirguard.layers import run_layers
    flat = convert(SOURCE)
    quantity = flat["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"]
    quantity["code"], quantity["unit"] = "mcg", " "
    assert "unit: ' ' is not a recognised unit" in run_layers(record(), flat, [])["problems"]


def test_drift_breaks_mapper_but_keeps_meaning():
    from fhirguard.layers import layer3
    for name in drift.CONDITIONS:
        r = drift.apply(record(), name)
        correct = convert(SOURCE)
        if name == "perturbed":
            correct = convert(r["source"])
        if name == "missing_unit":
            q = correct["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"]
            for k in ("unit", "code", "system"):
                q.pop(k)
        assert layer3(r, extract(correct, "medication")) == [], name
    with pytest.raises(KeyError):
        convert(drift.apply(record(), "renamed")["source"])


def test_risk_controller_controls_the_loss():
    """Over repeated simulations the true accepted loss exceeds the target in at most ~delta of runs."""
    import numpy as np
    rng, target, delta = np.random.default_rng(0), 0.05, 0.1
    draw = lambda n: (lambda s: (s, (rng.random(n) < s ** 2 * 0.5).astype(float)))(rng.random(n))
    violations = 0
    for _ in range(200):
        t = risk.choose_threshold(draw(500)[0], *draw(800), target, delta)
        violations += t is not None and t ** 2 * 0.5 / 3 > target     # E[0.5 s^2 | s <= t] = t^2/6
    assert violations / 200 <= delta + 0.03


def test_controller_refuses_when_data_are_too_few():
    import numpy as np
    assert risk.min_records(0.01, 0.1) == 230
    zeros = np.zeros(100)
    assert risk.choose_threshold(zeros, zeros, zeros, 0.01, 0.1) is None


def test_lab_reference_uses_csv_precision():
    from fhirguard.pairs_synthea import at_source_precision
    assert at_source_precision(5.94, "5.9") == 5.9
    assert at_source_precision(0.0105, "0.0") is None      # rounded away
    assert at_source_precision(7.2, "5.9") is None         # a real mismatch is never hidden


def test_paired_bootstrap_resamples_patients():
    import numpy as np
    patients = [i // 4 for i in range(200)]
    diff, low, high, p = stats.paired_bootstrap([1, 0, 0, 0] * 50, patients, np.random.default_rng(1))
    assert diff == low == high == 0.25 and p < 0.001              # every patient has the same difference
    assert stats.paired_bootstrap([0] * 200, patients, np.random.default_rng(1))[3] == 1.0


def test_statistics():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.mcnemar([1, 1, 0], [1, 1, 0]) == 1.0
    assert stats.cohen_kappa([1, 0, 1], [1, 0, 1]) == 1.0
