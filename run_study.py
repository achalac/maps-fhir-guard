"""Runs the whole study with one command. Nothing here changes the method: every step calls a script in scripts/.

On your own computer
  python run_study.py                     run every step this computer can; finished steps are skipped
  python run_study.py --status            what is finished and what is left
  python run_study.py --pack              make run_package/ for Kaggle or Colab
  python run_study.py --continue-from results.tar.gz    bring back the results of a Kaggle or Colab run
  python run_study.py --without-32b        leave out the 32B model, for a computer or Colab session with one 16 GB GPU

On Kaggle or Colab, run_study.ipynb calls this file.

The steps, in order:
  1. rules     B1, the rules baseline (CPU, seconds)
  2. GPU       column maps over 1,200 layouts, MAP, MAPR, HYBRID, B4, GUARD, B5, the LLM judge; Qwen 32B column maps;
               published schema matchers (Magneto, COMA) on the same layouts
  3. analysis  MAPS search, layout scores, MAPS conversions, HL7 validation, scoring, GUARD's risk control, every secondary analysis,
               then the tables, figures and numbers of the paper (results/paper). CPU only.
               It starts when every GPU step is done, so it scores the complete set of runs.

Every finished step is written to results/done.csv and skipped next time, so a run can stop anywhere
(time limit, disconnect) and continue later, on the same platform or another one.
"""
import argparse
import csv
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CONDITIONS = {"synthea": ["known", "drifted", "legacy", "headerless"],
              "mimic": ["known", "drifted", "legacy", "wide", "headerless"]}
MODELS = ["qwen7b", "llama8b"]          # the two study models; they check each other in the judge step
LARGE = "qwen32b"                       # column maps only
GPU_GB = {"qwen7b": 12, "llama8b": 12, LARGE: 30}   # GPU memory each needs with vLLM (4-bit AWQ weights)
VALIDATOR = "https://github.com/hapifhir/org.hl7.fhir.core/releases/download/7.0.10/validator_cli.jar"
VLLM = "vllm==0.35.0"                   # the version every earlier session of the study used
KAGGLE = os.environ.get("KAGGLE_USERNAME", "your-kaggle-name") + "/fhir-guard-study"   # dataset on Kaggle; the notebook is the same name + "-run"

CODE = ["fhirguard", "scripts", "prompts", "rules", "docs", "run_study.py", "run_study.ipynb",
        "config.yaml", "conftest.py", "requirements.txt", "README.md", "data/synthea_order.json.gz"]
DATA = ["sample.jsonl.gz", "patients.jsonl.gz", "encounters.jsonl.gz", "terminology.csv", "plausible_ranges.csv", "pilot.jsonl.gz", "omop.jsonl.gz", "small_dictionaries.jsonl.gz",
        "confirm.jsonl.gz"]


# Files that the analysis makes. Every other file in runs, judge, layouts, matchers, external and confirm is an answer of a model or a matcher.
ANALYSIS_FILE = re.compile(r"_MAPS_|MAGNETO\.jsonl$|/search\.jsonl$|/maps\.jsonl$|/ablations\.jsonl$|/table_")
MATCHERS = ["magneto-python==0.2.0", "valentine==0.3.0", "transformers==5.27.1", "sentence-transformers==6.3.0", "numpy==2.5.5", "pandas==2.2.3",
            "scipy==1.18.1", "pyyaml", "requests", "tqdm", "matplotlib", "json-repair==0.64.10"]


def where():
    """'kaggle', 'colab' or 'local'."""
    if Path("/kaggle/working").exists():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"
    return "local"


def gpus():
    """[(name, GB)] of the NVIDIA GPUs, empty when there are none."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [(n.strip(), round(int(m) / 1024, 1)) for n, m in (line.rsplit(",", 1) for line in out.strip().splitlines())]


def read_lines(path):
    """Records of a .jsonl file. A half-written last line (a save during a write) is dropped."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def write_lines(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def parallel(function, jobs):
    threads = [threading.Thread(target=function, args=job) for job in jobs]
    [t.start() for t in threads]
    [t.join() for t in threads]


def prefix(sample):
    return "" if sample == "sample" else sample + ": "


class Study:
    def __init__(self, work=ROOT, out=None, hours=None, with_large=True):
        self.with_large = with_large
        self.work, self.out = Path(work), Path(out) if out else None
        self.results = self.work / "results"
        self.start = time.time()
        self.end = self.start + hours * 3600 if hours else float("inf")
        self.place = where()
        self.lock = threading.Lock()
        self.servers, self.listing = [], None
        self.config = yaml.safe_load((self.work / "config.yaml").read_text(encoding="utf-8"))
        self.done_file = self.results / "done.csv"
        self.finished = set()
        if self.done_file.exists():
            self.finished = {r[0] for r in csv.reader(open(self.done_file, encoding="utf-8")) if len(r) > 2 and r[2] == "0"}
        os.environ["FG_SAMPLE"] = "sample"            # the locked study sample, never the pilot
        self.gpu = ", ".join(f"{n} {gb} GB" for n, gb in gpus()) or "no GPU"

    # ------------------------------------------------------------------ one step
    def step(self, *args, then=None, sample="sample", python=sys.executable):
        """Run one study script, unless it finished before. Returns True when it worked, now or earlier.
        then() runs after the script and before the step counts as finished. While listing (see left), it only notes the step."""
        key = prefix(sample) + " ".join(map(str, args))
        if self.listing is not None:
            with self.lock:
                self.listing.append(key)
            return True
        if key in self.finished:
            return True
        left = self.end - time.time()
        if left < 60:
            print("SKIPPED, out of time:", key, flush=True)
            return False
        t = time.time()
        try:
            r = subprocess.run([str(python), *map(str, args)], cwd=self.work, capture_output=True, text=True,
                               env={**os.environ, "FG_SAMPLE": sample},
                               timeout=None if left == float("inf") else left)
        except subprocess.TimeoutExpired:
            print("STOPPED, out of time (saved records are kept):", key, flush=True)
            return False
        seconds = round(time.time() - t, 1)
        print(f"[{(time.time() - self.start) / 60:.1f} min] exit {r.returncode}, {seconds} s: {key}", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-3000:], flush=True)
            return False
        with self.lock:                                # where and on what each step ran, for the paper
            if then:
                then()                                 # inside the lock, so no save can fall between the two
            self.results.mkdir(parents=True, exist_ok=True)
            with open(self.done_file, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([key, seconds, 0, self.place, self.gpu])
            self.finished.add(key)
        self.save()
        return True

    def steps(self, work):
        """The steps of work(), without running anything."""
        self.listing = []
        work()
        steps, self.listing = self.listing, None
        return steps

    def left(self, work):
        return [s for s in self.steps(work) if s not in self.finished]

    def save(self, force=False):
        """Kaggle and Colab: pack results/ into results.tar.gz (on Colab in Google Drive). Local: already in place."""
        if self.out is None:
            return
        with self.lock:
            if not force and time.time() - getattr(self, "saved", 0) < 600:
                return
            tmp = self.out / "results.tar.gz.part"
            with tarfile.open(tmp, "w:gz") as t:
                t.add(self.results, arcname="results")
            os.replace(tmp, self.out / "results.tar.gz")
            self.saved = time.time()
            print("saved to", self.out / "results.tar.gz", flush=True)

    # ------------------------------------------------------------------ the study
    def rules(self):
        for dataset, conditions in CONDITIONS.items():
            for condition in conditions:
                self.step("scripts/04_convert.py", "--setup", "B1", "--dataset", dataset, "--condition", condition)

    def llm(self, models):
        """Every step that needs the served models: column maps, MAP, MAPR, HYBRID, B4, GUARD, B5, judge."""
        def maps(model, dataset):
            for condition in CONDITIONS[dataset]:
                base = ["scripts/04_convert.py", "--dataset", dataset, "--condition", condition, "--model", model]
                self.step(*base, "--setup", "MAP")
                self.step(*base, "--setup", "MAPR")

        def hybrid(model, dataset):
            for condition in CONDITIONS[dataset]:
                self.step("scripts/04_convert.py", "--dataset", dataset, "--condition", condition, "--model", model,
                          "--setup", "HYBRID", "--split", "test")

        def chain(model, dataset):
            """The test split of every condition first, then the other splits for GUARD's risk control."""
            def run(condition, setup, split, then=None):
                return self.step("scripts/04_convert.py", "--dataset", dataset, "--condition", condition,
                                 "--model", model, "--split", split, "--setup", setup, then=then)
            for condition in CONDITIONS[dataset]:
                if run(condition, "B4", "test"):           # GUARD and B5 start from the finished B4 run
                    run(condition, "GUARD", "test")
                    run(condition, "B5", "test")
            for condition in ["known", "drifted"]:
                path = self.results / "runs" / f"{dataset}_{condition}_GUARD_{model}.jsonl"
                for split in ("calibration", "train"):
                    if run(condition, "B4", split):
                        before = read_lines(path) if self.listing is None and path.exists() else []
                        join = lambda: write_lines(path, list({r["id"]: r for r in before + read_lines(path)}.values()))
                        run(condition, "GUARD", split, then=join)     # GUARD writes one split: join it to the others

        def judges(judge):
            """Each model judges the GUARD runs of the other model family, once all of their splits are done."""
            model = next(m for m in MODELS if m != judge)
            for dataset in CONDITIONS:
                for condition in ["known", "drifted"]:
                    splits = [f"scripts/04_convert.py --dataset {dataset} --condition {condition} --model {model} "
                              f"--split {split} --setup GUARD" for split in ("test", "calibration", "train")]
                    if self.listing is not None or all(s in self.finished for s in splits):
                        self.step("scripts/04b_judge.py", "--run", f"{dataset}_{condition}_GUARD_{model}", "--model", judge)

        both = [(m, d) for m in models for d in CONDITIONS]
        for sample in ("sample", "confirm"):
            parallel(lambda m: self.step("scripts/04c_map_layouts.py", "--model", m, sample=sample), [(m,) for m in models])
        parallel(maps, both)
        parallel(hybrid, both)
        parallel(chain, both)
        parallel(judges, [(m,) for m in models])

    def matcher(self, *args, sample="sample"):
        """One step of the published matchers, in their own Python environment (they need older packages)."""
        return self.step("scripts/04d_matchers.py", *args, sample=sample, python=self.matcher_python)

    def matchers(self, models):
        """Magneto and COMA on the same layouts. Their settings are chosen on the pilot layouts, then used once on the study layouts."""
        script = "scripts/04d_matchers.py"
        ready = lambda: self.listing is not None or all(f"pilot: {script} --rerank {m}" in self.finished for m in MODELS)
        if self.listing is None and self.left(lambda: self.matchers(models)):
            self.matcher_environment()
        if self.matcher("--retrieve", sample="pilot"):
            parallel(lambda m: self.matcher("--rerank", m, sample="pilot"), [(m,) for m in models])
        if ready() and self.step(script, "--choose", sample="pilot"):
            self.matcher("--records")
            for sample in ("sample", "confirm"):
                if self.matcher("--retrieve", sample=sample):
                    parallel(lambda m: self.matcher("--rerank", m, sample=sample), [(m,) for m in models])

    def matcher_environment(self):
        folder = self.work / "tools/magneto_env"
        self.matcher_python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not (folder / "ready").exists():
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            uv = [sys.executable, "-m", "uv"]
            subprocess.run([*uv, "venv", "-q", "--clear", "--python", "3.12", str(folder)], check=True)
            for what in (["torch==2.16.0", "--index-url", "https://download.pytorch.org/whl/cpu"], MATCHERS):
                subprocess.run([*uv, "pip", "install", "-q", "--python", str(self.matcher_python), *what], check=True)
            (folder / "ready").write_text("ok")

    matcher_python = sys.executable

    def external(self, models):
        """Column maps for a table that the study did not make (OMOP)."""
        parallel(lambda m: self.step("scripts/04g_external_table.py", "--ask", m), [(m,) for m in models])

    def large(self):
        self.external([LARGE])
        for sample in ("sample", "confirm"):
            self.step("scripts/04c_map_layouts.py", "--model", LARGE, sample=sample)
            if self.listing is not None or prefix(sample) + "scripts/04d_matchers.py --retrieve" in self.finished:
                if self.listing is None and self.left(lambda: self.matcher("--rerank", LARGE, sample=sample)):
                    self.matcher_environment()
                self.matcher("--rerank", LARGE, sample=sample)

    def gpu_work(self):
        self.llm(MODELS)
        self.external(MODELS)
        self.matchers(MODELS)
        if self.with_large:
            self.large()

    def analysis(self):
        self.step("scripts/04c_map_layouts.py", "--search")
        self.step("scripts/04c_map_layouts.py", "--score")
        for model in MODELS:
            for dataset, conditions in CONDITIONS.items():
                for condition in conditions:
                    self.step("scripts/04_convert.py", "--setup", "MAPS", "--dataset", dataset, "--condition", condition, "--model", model)
        for setup in ("MAGNETO", "MAPS-MAGNETO"):
            for dataset, conditions in CONDITIONS.items():
                for condition in conditions:
                    self.step("scripts/04_convert.py", "--setup", setup, "--dataset", dataset, "--condition", condition, "--split", "test")
        self.step("scripts/05_score.py")
        self.step("scripts/04i_confirm.py", "--records")
        self.step("scripts/04d_matchers.py", "--search")
        self.step("scripts/04d_matchers.py", "--score")
        self.step("scripts/04f_dictionary.py")
        self.step("scripts/04f_dictionary.py", "--score")
        self.step("scripts/04g_external_table.py", "--score")
        for step in (["04c_map_layouts.py", "--search"], ["04d_matchers.py", "--search"], ["04i_confirm.py", "--ablate"], ["04i_confirm.py", "--score"]):
            self.step("scripts/" + step[0], step[1], sample="confirm")
        self.step("scripts/04h_question_load.py")
        self.step("scripts/04h_question_load.py", "--time")
        extra = "scripts/04j_secondary.py"                                   # secondary analyses added later
        self.step(extra, "--tables")
        self.step(extra, "--overlap")
        self.step(extra, "--overlap", sample="confirm")
        self.step(extra, "--overlap-tests")
        self.step(extra, "--questions")
        self.step(extra, "--dictionary")
        self.step(extra, "--dictionary-seeds")
        self.step(extra, "--assignment")
        self.step(extra, "--assignment", sample="confirm")
        self.step(extra, "--assignment-tests")
        self.step(extra, "--clusters")
        self.step(extra, "--closed-all", sample="confirm")                  # reuses the saved maps of the closed model
        self.step(extra, "--omop", python=self.matcher_python)
        self.step("scripts/04e_wrong_map_validity.py")
        for dataset in CONDITIONS:
            for model, other in (MODELS, MODELS[::-1]):
                run = f"{dataset}_{{}}_GUARD_{model}"
                self.step("scripts/06_guard.py", "--run", run.format("known"), "--second-model", model, other)
                self.step("scripts/06_guard.py", "--run", run.format("known"), "--test-run", run.format("drifted"), "--second-model", model, other)
        self.step("scripts/07_report.py")
        self.step("scripts/08_paper.py")

    # ------------------------------------------------------------------ this computer
    def prepare(self):
        """Java, the HL7 validator, and more parallel requests when vLLM serves the models."""
        print(f"Platform: {self.place}. GPU: {self.gpu}. CPUs: {os.cpu_count()}. Python {platform.python_version()}", flush=True)
        if not shutil.which("java"):
            if self.place == "local":
                raise SystemExit("Java 17 or later is needed for the HL7 validator. Install it (for example Eclipse Temurin) and rerun.")
            subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless", shell=True, check=True)
        jar = self.work / "tools/validator/validator_cli.jar"
        if not jar.exists():                           # downloaded under another name first, so a broken download leaves no jar
            jar.parent.mkdir(parents=True, exist_ok=True)
            part = jar.with_suffix(".part")
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(VALIDATOR, part)
                    break
                except OSError as e:
                    if attempt == 2:
                        raise SystemExit(f"Could not download the HL7 validator ({e}). Check the internet connection and run again.")
            part.replace(jar)
        if self.place != "local":                      # the working copy only; the frozen config.yaml stays as it is
            config = self.work / "config.yaml"
            config.write_text(config.read_text(encoding="utf-8").replace("workers: 1 ", "workers: 24 "), encoding="utf-8")
        check = "from fhirguard.validator import validate; print(validate([{'resourceType': 'Patient'}]))"
        r = subprocess.run([sys.executable, "-c", check], cwd=self.work, capture_output=True, text=True)
        print("HL7 validator check:", (r.stdout or r.stderr).strip()[-300:], flush=True)
        if r.returncode:
            raise SystemExit("The HL7 validator does not work here (see above).")

    def url(self, model):
        return self.config["models"][model]["base_url"]

    def alive(self, model):
        try:
            urllib.request.urlopen(f"{self.url(model)}/models", timeout=5)
            return True
        except OSError:
            return False

    def plan(self):
        """Which models run on which GPU. Prints the reason and returns None when this computer cannot serve them."""
        g = gpus()
        if all(self.alive(m) for m in MODELS):
            print("Model servers are already running at the addresses in config.yaml: using them.")
            self.placement = {}
            return {"phases": [MODELS], "large": "external" if self.alive(LARGE) else None, "external": True}
        if platform.system() != "Linux":
            print("vLLM runs only on Linux (or WSL2). On this computer, start an OpenAI-compatible server for each\n"
                  "model at the address in config.yaml (for example llama.cpp: llama-server -m <model.gguf> --port 8001),\n"
                  "then run again. Results with other servers or quantisations can differ slightly: say so if you report them.")
            return None
        big = [i for i, (_, gb) in enumerate(g) if gb >= GPU_GB["qwen7b"]]
        if len(big) >= 2:
            print(f"{len(big)} GPUs: both models at once, one per GPU.")
            phases, self.placement = [MODELS], {MODELS[0]: str(big[0]), MODELS[1]: str(big[1])}
        elif len(big) == 1:
            print("1 GPU: one model at a time (about half the speed of two GPUs).")
            phases, self.placement = [[m] for m in MODELS], {m: str(big[0]) for m in MODELS}
        else:
            print("Not enough GPU memory: each 7-8B model needs an NVIDIA GPU with at least 12 GB.\n"
                  "Use run_study.ipynb on Kaggle (2 x T4, free) or Colab (1 x T4), or start model servers yourself (see config.yaml).")
            return None
        large = None
        if len(g) >= 2 and sum(gb for _, gb in g) >= GPU_GB[LARGE]:
            large = ",".join(str(i) for i in range(len(g)))
        elif any(gb >= 40 for _, gb in g):
            large = str(next(i for i, (_, gb) in enumerate(g) if gb >= 40))
        return {"phases": phases, "large": large}

    def serve(self, placement):
        """Start one vLLM server per model ({model: 'gpu ids'}) and wait until each answers."""
        try:
            import vllm  # noqa: F401
        except ImportError:
            if self.place == "local":
                raise SystemExit("vLLM is not installed: pip install " + VLLM + " (Linux, NVIDIA GPU).")
            subprocess.run(f"{sys.executable} -m pip install -q {VLLM}", shell=True, check=True)
        logs = self.out or self.results
        for model, ids in placement.items():
            port = self.url(model).rsplit(":", 1)[1].split("/")[0]
            two = ["--tensor-parallel-size", str(ids.count(",") + 1), "--max-num-seqs", "16", "--enforce-eager"] if "," in ids else []
            share = "0.90" if list(placement.values()).count(ids) == 1 else "0.45"
            self.servers.append(subprocess.Popen(
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", self.config["models"][model]["name"],
                 "--port", port, "--dtype", "half", "--max-model-len", "8192", "--gpu-memory-utilization", share,
                 "--max-logprobs", "10", "--seed", "2026", *two],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ids}, stdout=open(logs / f"vllm_{model}.log", "w"),
                stderr=subprocess.STDOUT, start_new_session=True))
        for model in placement:
            for _ in range(240):
                if self.alive(model):
                    print(f"{model} ready after {(time.time() - self.start) / 60:.1f} min", flush=True)
                    break
                time.sleep(5)
            else:
                print((logs / f"vllm_{model}.log").read_text()[-6000:], flush=True)
                raise RuntimeError(f"{model} did not start")

    def stop(self):
        for s in self.servers:
            os.killpg(s.pid, signal.SIGKILL)
        self.servers = []
        time.sleep(30)

    def with_models(self, plan, models, work):
        """Serve the models (unless servers are already running), run work(), stop them."""
        if time.time() > self.end - 600:
            print("Out of time before", models, flush=True)
            return
        if not plan.get("external"):
            self.serve(models)
        work()
        if not plan.get("external"):
            self.stop()

    def gpu_stage(self, plan):
        # One GPU: one model at a time, twice round, so each model can judge the other's finished runs.
        rounds = plan["phases"] * 2 if len(plan["phases"]) > 1 else plan["phases"]
        if any("04d_matchers" in step for step in self.left(self.gpu_work)):
            self.matcher_environment()                 # before the models are loaded, so a failed install costs no GPU time
        for models in rounds:
            def work():
                self.llm(models)
                self.external(models)
                self.matchers(models)
            if self.left(work):                        # a model is only loaded when it has work left
                self.with_models(plan, {m: self.placement.get(m) for m in models}, work)
        if self.with_large and self.left(self.large):
            if plan["large"]:
                self.with_models(plan, {LARGE: plan["large"]}, self.large)
            else:
                print(f"The 32B model needs {GPU_GB[LARGE]} GB or more of GPU memory in total: its column maps wait for a bigger GPU.\n"
                      "To finish the study without this model, add --without-32b (in the notebook: WITHOUT_32B = True).")

    # ------------------------------------------------------------------ everything
    def go(self):
        try:
            self.rules()
            if self.left(self.gpu_work):
                plan = self.plan()
                if plan:
                    self.gpu_stage(plan)
            gpu_left = self.left(self.gpu_work)
            if gpu_left:
                print(f"{len(gpu_left)} GPU steps are left (python run_study.py --status lists them). "
                      "The analysis starts when they are done.", flush=True)
            elif self.place != "local" and gpus():
                print("Every GPU step is done. The analysis needs no GPU: run it on your own computer\n"
                      "(python run_study.py --continue-from results.tar.gz) or in a session without a GPU, to save GPU time.")
            else:
                self.analysis()
        finally:
            if self.servers:
                self.stop()
            self.save(force=True)
        left = self.left(self.gpu_work) + self.left(self.analysis)
        print(f"Stopped after {(time.time() - self.start) / 3600:.1f} h. {len(self.finished)} steps done, {len(left)} left.", flush=True)

    def status(self):
        for name, work in [("rules", self.rules), ("GPU", self.gpu_work), ("analysis", self.analysis)]:
            steps, left = self.steps(work), self.left(work)
            print(f"{name}: {len(steps) - len(left)} of {len(steps)} done")
            for s in left:
                print("   left:", s)


def run(work=ROOT, out=None, hours=None, with_large=True):
    """Everything this computer can do now. Used by run_study.ipynb and by the command line."""
    study = Study(work, out, hours, with_large)
    study.prepare()
    study.go()


# ---------------------------------------------------------------------- moving between computers
def count_done(text):
    return sum(1 for r in csv.reader(text.splitlines()) if len(r) > 2 and r[2] == "0")


def resume(work, places):
    """Continue from an earlier session: the newest results.tar.gz found in places (files or folders)
    replaces results/ when it has more finished steps."""
    work = Path(work)
    found = [p for f in places if f and Path(f).exists()
             for p in ([Path(f)] if Path(f).is_file() else Path(f).rglob("results.tar.gz"))]
    if not found:
        return
    newest = max(found, key=lambda p: p.stat().st_mtime)
    mine = work / "results/done.csv"
    with tarfile.open(newest) as t:
        try:
            saved = t.extractfile("results/done.csv").read().decode("utf-8")
        except KeyError:
            saved = ""
        if count_done(saved) <= (count_done(mine.read_text(encoding="utf-8")) if mine.exists() else -1):
            print("Already up to date with", newest, flush=True)
            return
        t.extractall(work)
    for path in (work / "results").rglob("*.jsonl"):     # a save can catch a record half-written: drop it
        rows = read_lines(path)
        if len(rows) != sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()):
            write_lines(path, rows)
    print("Continuing from", newest, flush=True)


def pack(fresh=False, model_outputs=False):
    """run_package/dataset: code, the locked sample and the results so far (fresh: none, model_outputs: only what the models
    and matchers answered), for Kaggle, Colab or an empty folder on this computer.
    run_package/kernel: the notebook, to push to Kaggle from the command line."""
    folder = ROOT / "run_package"
    (folder / "dataset").mkdir(parents=True, exist_ok=True)
    (folder / "kernel").mkdir(parents=True, exist_ok=True)
    to = folder / "dataset/project.dat"
    with tarfile.open(to, "w:gz") as t:
        for name in CODE:
            if (ROOT / name).exists():
                t.add(ROOT / name, arcname=name, filter=lambda i: None if "__pycache__" in i.name else i)
        for name in DATA:
            t.add(ROOT / "data/processed" / name, arcname=f"data/processed/{name}")
        closed = ["results/external/closed.jsonl", "results/external/omop_claude.jsonl", "results/confirm/external",
                  "results/secondary/closed_confirm_more.jsonl"]   # maps of the closed model, never asked again here
        everything = ["results/done.csv", "results/runs", "results/judge", "results/layouts", "results/matchers", "results/pilot/matchers", "results/external", "results/confirm", "results/secondary"]
        for name in closed if fresh else everything[1:-1] + closed[-1:] if model_outputs else everything:
            if (ROOT / name).exists():
                t.add(ROOT / name, arcname=name, filter=lambda i: None if model_outputs and ANALYSIS_FILE.search(i.name) else i)
        if model_outputs:                              # the same list of finished steps, without the analysis
            study = Study()
            analysis = set(study.steps(study.analysis))
            rows = [r for r in csv.reader(open(study.done_file, encoding="utf-8")) if r and r[0] not in analysis]
            with open(folder / "done.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            t.add(folder / "done.csv", arcname="results/done.csv")
    name = KAGGLE.split("/")[1]
    (folder / "dataset/dataset-metadata.json").write_text(json.dumps(
        {"title": name, "id": KAGGLE, "licenses": [{"name": "ODbL-1.0"}]}), encoding="utf-8")
    (folder / "kernel/kernel-metadata.json").write_text(json.dumps(
        {"id": KAGGLE + "-run", "title": name + "-run", "code_file": "run_study.ipynb", "language": "python", "kernel_type": "notebook",
         "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [KAGGLE],
         "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
    shutil.copy(ROOT / "run_study.ipynb", folder / "kernel/run_study.ipynb")
    print(f"{to}: {to.stat().st_size / 1e6:.1f} MB\n"
          f"Kaggle: upload {to.parent} as a dataset (first time: kaggle datasets create -p {to.parent}),\n"
          f"        then run {folder / 'kernel'} (kaggle kernels push -p {folder / 'kernel'}).\n"
          f"Colab:  put project.dat in My Drive/fhir-guard/ and open run_study.ipynb in Colab.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the FHIR-Guard study (see the top of this file).")
    p.add_argument("--status", action="store_true", help="list finished and remaining steps, run nothing")
    p.add_argument("--pack", action="store_true", help="make run_package/ for Kaggle or Colab")
    p.add_argument("--fresh", action="store_true", help="with --pack: start the study from the beginning (only the saved maps of the closed model are packed)")
    p.add_argument("--model-outputs", action="store_true", help="with --pack: only the saved answers of the models and matchers, to repeat the whole analysis")
    p.add_argument("--continue-from", metavar="RESULTS_TAR_GZ", help="bring back results.tar.gz from Kaggle or Colab, then stop")
    p.add_argument("--hours", type=float, help="no new step starts after this many hours (default: no limit)")
    p.add_argument("--without-32b", action="store_true", help="leave out the steps of Qwen2.5-32B, which needs 30 GB of GPU memory")
    a = p.parse_args()
    if a.pack:
        pack(a.fresh, a.model_outputs)
    elif a.continue_from:
        resume(ROOT, [a.continue_from])
    elif a.status:
        Study(with_large=not a.without_32b).status()
    else:
        run(hours=a.hours, with_large=not a.without_32b)
