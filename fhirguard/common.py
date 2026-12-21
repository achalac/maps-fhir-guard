"""Paths, configuration and small file helpers."""
import gzip
import hashlib
import json
import os
import subprocess
from functools import lru_cache, wraps
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
SAMPLE = os.environ.get("FG_SAMPLE", "sample")      # "pilot" = development records, "confirm" = confirmation study; results kept apart
RESULTS = ROOT / "results" / ("" if SAMPLE == "sample" else SAMPLE)


def load_yaml(rel):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


CONFIG = load_yaml("config.yaml")


def run_java(args, **kwargs):
    """Run a Java tool with few cores, limited memory and low priority, so a laptop stays usable."""
    cfg = CONFIG["java"]
    low = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)      # 0 on Linux and macOS
    return subprocess.run(["java", f"-Xmx{cfg['memory']}", f"-XX:ActiveProcessorCount={cfg['cores']}", *args],
                          cwd=ROOT, creationflags=low, **kwargs)


def cached(function):
    """Remember results of a pure function. Model output can hold lists, which cannot be remembered, so those are just computed."""
    remember = lru_cache(200_000, typed=True)(function)

    @wraps(function)
    def call(*args):
        try:
            return remember(*args)
        except TypeError:
            return function(*args)
    return call


def _open(path, mode):
    opener = gzip.open if str(path).endswith(".gz") else open
    return opener(path, mode + "t", encoding="utf-8")


def read_jsonl(path):
    with _open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def patient_split(patient_id):
    """Assign a patient to train / calibration / test with a stable hash."""
    digest = hashlib.sha256(f"{CONFIG['seed']}:{patient_id}".encode()).hexdigest()
    u = int(digest[:8], 16) / 2**32
    for name, share in CONFIG["sampling"]["splits"].items():
        if u < share:
            return name
        u -= share
    return "test"
