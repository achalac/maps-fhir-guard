"""Grounding for setup B4: terminology candidates and few-shot examples by word overlap."""
import re
from functools import lru_cache

import pandas as pd

from .common import PROCESSED

_terms = None
_details = {}
SITE_SYSTEMS = {"synthea": ("http://loinc.org", "http://www.nlm.nih.gov", "http://snomed.info"),
                "mimic": ("http://mimic.mit.edu", "http://hl7.org/fhir/sid/ndc")}


@lru_cache(200_000)
def _words(text):
    return frozenset(re.findall(r"[a-z]{3,}|\d+", text.lower()))


def words(text):
    return _words(str(text))


def terminology():
    """Site code dictionary built in step 3 (columns: type, system, code, display)."""
    global _terms
    if _terms is None:
        table = pd.read_csv(PROCESSED / "terminology.csv", dtype=str, keep_default_na=False)
        _terms = {t: [(r["system"], r["code"], r["display"], words(r["display"])) for r in g.to_dict("records")]
                  for t, g in table.groupby("type")}
        _details.update({(r.system, r.code): r.detail for r in table.itertuples() if r.detail})
    return _terms


def same_concept(text, names):
    """False only if the text shares no word with any accepted name. Names without a full word ("pH") cannot be compared."""
    mine, accepted = words(text), [words(n) for n in names]
    return not mine or not all(accepted) or any(mine & a for a in accepted)


def overlap(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def candidates(record, k=5, name=None):
    """Top-k site dictionary codes: same name first, then shared words, then matching specimen.

    Without a name, every cell of the source row is searched.
    """
    cells = {str(v).strip().lower() for table in record["source"].values() for v in table.values()}
    query = words(" ".join(cells))
    names, near = ({name.strip().lower()}, words(name)) if name else (cells, query)
    terminology()
    return [dict(zip(("system", "code", "display", "detail"), t))
            for t in _ranked(id(_terms), record["type"], record["dataset"], frozenset(names), near, query, k)]


@lru_cache(50_000)
def _ranked(_dictionary, rtype, dataset, names, near, query, k):
    """The k best dictionary rows. Cached, because a search asks for the same row many times."""
    pool = [t for t in terminology().get(rtype, []) if t[0].startswith(SITE_SYSTEMS[dataset])]
    detail = lambda t: _details.get((t[0], t[1]), "")
    def rank(t):
        same = t[2].strip().lower() in names
        return -(1.0 if same else len(near & t[3]) / (len(t[3]) or 1)), not same, -len(query & words(detail(t).split(",")[0])), t[1]
    return [(t[0], t[1], t[2], detail(t)) for t in sorted(pool, key=rank)[:k]]


def same_name(record, name):
    """Every site code that a source row without a code cannot tell apart: same name and, for labs, same specimen."""
    specimen = next(iter(record["source"].values())).get("fluid")
    return [[s, c] for s, c, d, _ in terminology().get(record["type"], [])
            if d.strip().lower() == name.strip().lower() and s.startswith(SITE_SYSTEMS[record["dataset"]])
            and (specimen is None or _details.get((s, c), "").split(",")[0] == specimen)]


def examples(record, train, k=2):
    """k training records of the same type and dataset with the most similar source row."""
    query = words(record["source"])
    pool = [t for t in train if t["type"] == record["type"] and t["dataset"] == record["dataset"]
            and t["patient"] != record["patient"]]          # never show a record its own answer
    return sorted(pool, key=lambda t: (-overlap(query, words(t["source"])), t["id"]))[:k]
