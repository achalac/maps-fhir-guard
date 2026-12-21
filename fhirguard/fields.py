"""Turn a FHIR resource into a small flat record that can be compared field by field.

The same extractor is used for reference and LLM-generated resources, so both
sides are always treated the same way.
"""
import re

RESOURCE = {"medication": "MedicationRequest", "lab": "Observation", "allergy": "AllergyIntolerance"}

NO_ALLERGY_CODES = {"716186003", "409137002", "429625007", "428607008"}
NO_ALLERGY_TEXT = re.compile(r"\b(no known|nka|nkda|denies|no allerg)", re.I)


def _dict(x):
    return x if isinstance(x, dict) else {}


def _first(x):
    """First element of a list (or the object itself), always as a dict."""
    if isinstance(x, list):
        x = x[0] if x else {}
    return _dict(x)


def _ref_id(x):
    ref = _dict(x).get("reference")
    return str(ref).replace("urn:uuid:", "").split("/")[-1] if ref else None


def _concept(concept):
    concept = _dict(concept)
    codings = concept.get("coding")
    codings = [c for c in codings if isinstance(c, dict) and c.get("code") is not None] if isinstance(codings, list) else []
    main = codings[0] if codings else {}
    return {
        "code": _scalar(main.get("code")),
        "system": _scalar(main.get("system")),
        "text": concept.get("text") or main.get("display"),
        "codings": [[_scalar(c.get("system")), _scalar(c.get("code"))] for c in codings],
    }


def _scalar(x):
    """Drop nested objects that a model may put where a plain value belongs."""
    return None if isinstance(x, (dict, list)) else x


def _quantity(q):
    q = _dict(q)
    unit, code = _scalar(q.get("unit")), _scalar(q.get("code"))
    return {"value": _scalar(q.get("value")), "unit": code or unit, "unit_text": unit or code}


def _medication(resource):
    """The coded drug, given inline or as a contained Medication resource."""
    if "medicationCodeableConcept" in resource:
        return resource["medicationCodeableConcept"]
    target = _ref_id(resource.get("medicationReference"))
    for item in resource.get("contained") or []:
        if target and "#" + str(_dict(item).get("id")) == target:
            return _dict(item).get("code")
    return None


def _dates(*values):
    """Main date, plus every stated date, so that a second contradicting date is not missed."""
    stated = [v for v in map(_scalar, values) if v is not None]
    return {"date": stated[0] if stated else None, "dates": stated}


def extract(resource, rtype):
    """Return the flat record for one resource, or None if the resource type is wrong."""
    if not isinstance(resource, dict) or resource.get("resourceType") != RESOURCE[rtype]:
        return None
    if rtype == "medication":
        dosage = _first(resource.get("dosageInstruction"))
        repeat = _dict(_dict(dosage.get("timing")).get("repeat"))
        validity = _dict(_dict(resource.get("dispenseRequest")).get("validityPeriod"))
        return {
            "patient": _ref_id(resource.get("subject")),
            "encounter": _ref_id(resource.get("encounter")),
            **_concept(_medication(resource)),
            **_quantity(_first(dosage.get("doseAndRate")).get("doseQuantity")),
            **_dates(validity.get("start"), _dict(repeat.get("boundsPeriod")).get("start"), resource.get("authoredOn")),
            "frequency": _scalar(repeat.get("frequency")),
        }
    if rtype == "lab":
        out = {
            "patient": _ref_id(resource.get("subject")),
            "encounter": _ref_id(resource.get("encounter")),
            **_concept(resource.get("code")),
            **_quantity(resource.get("valueQuantity")),
            **_dates(resource.get("effectiveDateTime"), resource.get("effectiveInstant"),
                     _dict(resource.get("effectivePeriod")).get("start")),
        }
        if out["value"] is None:
            out["value"] = _scalar(resource.get("valueString"))
        return out
    concept = _concept(resource.get("code"))
    says_none = str(concept["code"]) in NO_ALLERGY_CODES or bool(NO_ALLERGY_TEXT.search(str(concept["text"] or "")))
    refuted = _first(_dict(resource.get("verificationStatus")).get("coding")).get("code") == "refuted"
    return {
        "patient": _ref_id(resource.get("patient")),
        **concept,
        # "refuted peanut allergy" means no allergy; "refuted no-known-allergy" means the opposite.
        "negated": says_none != refuted,
        **_dates(resource.get("recordedDate"), resource.get("onsetDateTime")),
    }
