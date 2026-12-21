"""Layer 1: official HL7 FHIR validator, run once for a whole batch of resources."""
import json
import shutil
import tempfile
from pathlib import Path

from .common import CONFIG, ROOT, run_java

CHUNK = 1000     # files per run, limits Java memory


def validate(resources):
    """Return one list of error messages per resource. An empty list means it passes."""
    results = []
    for i in range(0, len(resources), CHUNK):
        results += _run(resources[i:i + CHUNK])
    return results


def _run(resources):
    cfg = CONFIG["validator"]
    results = [["Output is not a JSON object"] if not isinstance(r, dict) else None for r in resources]
    tmp_root = ROOT / "tools/tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=tmp_root))
    try:
        (work / "in").mkdir()
        todo = [i for i, r in enumerate(results) if r is None]
        if not todo:
            return results
        for i in todo:
            (work / "in" / f"{i}.json").write_text(json.dumps(resources[i]), encoding="utf-8")
        out = work / "out.json"
        run = run_java([
            f"-Djava.io.tmpdir={tmp_root}",
            f"-Duser.home={ROOT / 'tools/fhir_home'}", "-jar", str(ROOT / "tools/validator/validator_cli.jar"),
            str(work / "in"), "-version", cfg["fhir_version"], "-tx", cfg["terminology_server"], "-output", str(out),
        ], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if not out.exists():
            raise RuntimeError("FHIR validator failed:\n" + (run.stdout + run.stderr)[-2000:])
        body = json.loads(out.read_text(encoding="utf-8"))
        outcomes = [e["resource"] for e in body["entry"]] if body["resourceType"] == "Bundle" else [body]
        for o in outcomes:
            name = next(e["valueString"] for e in o["extension"] if e["url"].endswith("operationoutcome-file"))
            results[int(Path(name.replace("\\", "/")).stem)] = [
                f"{(s.get('expression') or ['?'])[0]}: {s.get('details', {}).get('text', '')}"
                for s in o.get("issue", []) if s["severity"] in ("error", "fatal")]
        if any(r is None for r in results):
            raise RuntimeError("FHIR validator returned no result for some files")
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)
