"""LLM conversion setups B2 to B4 and the shared feedback prompt used by B5 and FHIR-Guard."""
import json

from . import llm, mapper, retrieval
from .common import CONFIG, ROOT
from .fields import RESOURCE

UTC_NOTE = " Times ending in Z or UTC are in UTC."
EASTERN_NOTE = " Source times are local US Eastern time."
SITE_NOTE = {
    ("synthea", "medication"): "Source codes are RxNorm (http://www.nlm.nih.gov/research/umls/rxnorm)." + UTC_NOTE,
    ("synthea", "lab"): "Source codes are LOINC (http://loinc.org)." + UTC_NOTE,
    ("synthea", "allergy"): "Source codes are SNOMED CT (http://snomed.info/sct) or RxNorm "
                            "(http://www.nlm.nih.gov/research/umls/rxnorm).",
    ("mimic", "medication"): "Drug codes are NDC (http://hl7.org/fhir/sid/ndc). If the NDC is 0, use the formulary code "
                             "(http://mimic.mit.edu/fhir/mimic/CodeSystem/mimic-medication-formulary-drug-cd)." + EASTERN_NOTE,
    ("mimic", "lab"): "Laboratory items use the local code system "
                      "http://mimic.mit.edu/fhir/mimic/CodeSystem/mimic-d-labitems." + EASTERN_NOTE,
}


def _prompt(name):
    return (ROOT / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def task_text(record):
    return (_prompt("task").replace("{resource}", RESOURCE[record["type"]])
            .replace("{site_note}", SITE_NOTE[record["dataset"], record["type"]])
            .replace("{source}", json.dumps(record["source"], ensure_ascii=False, indent=1)))


def build_messages(record, setup, train=()):
    """B2 = plain task, B3 = + FHIR schema, B4 = + terminology candidates and examples."""
    parts = []
    if setup in ("B3", "B4"):
        parts.append(_prompt(record["type"]))
    if setup == "B4":
        lines = [" | ".join(filter(None, (f"- {c['system']}", c["code"], c["display"], c["detail"]))) for c in retrieval.candidates(record)]
        parts.append("Possibly relevant codes (use the source code if it is present, otherwise choose the best match):\n" + "\n".join(lines))
        for ex in retrieval.examples(record, train):
            parts.append("Example source:\n" + json.dumps(ex["source"], ensure_ascii=False)
                         + "\nExample output:\n" + json.dumps(mapper.convert(ex["source"]), ensure_ascii=False))
    parts.append(task_text(record))
    return [{"role": "system", "content": "You convert health records to HL7 FHIR R4 JSON."},
            {"role": "user", "content": "\n\n".join(parts)}]


def generate(record, setup, model, train=(), temperature=None, seed=0):
    """One conversion. Returns {'output': resource or None, 'raw': text, usage...}."""
    if setup == "B1":
        try:
            return {"output": mapper.convert(record["source"]), "raw": "", "seconds": 0.0, "tokens_in": 0, "tokens_out": 0}
        except (KeyError, ValueError) as e:
            return {"output": None, "raw": f"mapper failed: {e!r}", "seconds": 0.0, "tokens_in": 0, "tokens_out": 0}
    temperature = CONFIG["conversion"]["temperature"] if temperature is None else temperature
    reply = llm.chat(model, build_messages(record, setup, train), temperature, seed)
    return {"output": llm.parse_json(reply["text"]), "raw": reply.pop("text"), **reply}


def retry(record, setup, model, train, previous, problems):
    """Ask for a corrected resource, naming the failed checks. Used by B3R, B5 and FHIR-Guard repair."""
    messages = build_messages(record, setup, train) + [
        {"role": "assistant", "content": previous["raw"]},
        {"role": "user", "content": "The resource failed these checks:\n- " + "\n- ".join(problems[:8])
                                    + "\nCorrect them using the source record. Return only the full corrected JSON."}]
    reply = llm.chat(model, messages, CONFIG["conversion"]["temperature"])
    return {"output": llm.parse_json(reply["text"]), "raw": reply.pop("text"), **reply}
