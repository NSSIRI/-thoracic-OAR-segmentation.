#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - phase 8, control arm : SegResNet trained from scratch on the MR-Linac cases only (protocol in
PROTOCOLE_SCRATCH.md and scratch_mrlinac_kaggle.py). Derived from phase8_mrlinac/launch_ft.py (unchanged).

Notebook = [code archive of commit lo.REPO_COMMIT + ft_train.py + inference script of phase 6] (+ [resume cell] for a
resume job) + [scratch_mrlinac_kaggle.py]. Datasets : the two private DoseRAD sets of kaggle_account only (no weights set).
The account of each job is the column `compte` of runs_plan_scratch.csv (default kaggle_account) ; a resume job always runs
on the account of the job it resumes (its private output is mounted as kernel source).

DRY-RUN by default ; nothing is sent without --push --jobs <list>.
    python launch_scratch.py                                  # budget + plan + notebooks (dry run)
    python launch_scratch.py --check-access [--accounts a,b]  # read only : config view + datasets files per account
    python launch_scratch.py --jobs smoke --push              # push THESE jobs (after the checks below)
    python launch_scratch.py --status | --fetch [--jobs ...]
Before any push : check_account(account) AND the account can list both DoseRAD datasets (kaggle datasets files) ;
otherwise the push is refused. Token files are never read : only their path is given to the CLI (la.kenv).
"""
from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.dont_write_bytecode = True                  # no __pycache__ written next to the read-only modules loaded below

HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lf = _load("lf", P8 / "launch_ft.py")           # phase-8 launcher (read only) : paths, setv, lo, la
lo = lf.lo
la = lo.la

DATA_OWNER = "kaggle_account"
DEFAULT_ACCOUNT = "kaggle_account"                       # owner of the two DoseRAD sets
# Default account of each job (column `compte` of runs_plan_scratch.csv, editable ; a value already in the CSV wins).
# Access is checked again before every push (refusal otherwise).
FOLD_ACCOUNT = {0: "kaggle_account", 1: "kaggle_account", 2: "kaggle_account", 3: "kaggle_account", 4: "kaggle_account"}
DEFAULT_ACCOUNTS = {"smoke": "kaggle_account", "smoke-r": "kaggle_account",
                    **{f"{c}-f{k}": a for c in ("b1", "b2") for k, a in FOLD_ACCOUNT.items()},
                    **{f"b2-f{k}-r": a for k, a in FOLD_ACCOUNT.items()}}
DATASETS = [f"{DATA_OWNER}/doserad2026-thorax-mr", f"{DATA_OWNER}/doserad2026-thorax-label6"]
PLAN = HERE / "runs_plan_scratch.csv"
BUILD = HERE / "_build_kernels"
OUTPUTS = HERE / "kaggle_outputs"                 # fetched Kaggle outputs (git-ignored : DoseRAD, CC BY-NC 4.0)
CELL = HERE / "scratch_mrlinac_kaggle.py"
FT, INFER = lf.FT, lf.INFER                       # phase8_mrlinac/ft_train.py, phase 6 inference script (unchanged)
P8_RES = ROOT / "results" / "phase8_mrlinac"
P8_FT5 = P8_RES / "mrlinac-ft-ft5"
P8_SMOKE = P8_RES / "mrlinac-ft-smoke"
N_CASES = 39

# Two control arms, fixed on 28/11/2026 before any result (PROTOCOLE_SCRATCH.md). Both : random initial weights,
# training seed 42, same folds, final weights (one validation only, at the last epoch).
#   B1 (primary)     : the fine-tuning arm of phase 8 as is (launch_ft.FT_ARM : 200 epochs, lr 5e-5 -> 5e-7, no warm-up)
#                      -> the initialisation is the only difference with the adapted model ;
#   B2 (sensitivity) : arm ls of phase 6 as is (500 epochs, lr of the config 1e-4 -> 1e-6), the recipe that produced the
#                      starting models.
CTRL = {
    "b1": {"arm": {**lf.FT_ARM, "name": "scratch_b1"}, "tag": "scratch_b1_s42", "variant": "segresnet_6oar_scratch_b1",
           "epochs": 200, "label": "B1, fine-tuning recipe (200 epochs, lr 5e-5)"},
    "b2": {"arm": {**lo.ARMS["ls"], "name": "scratch_b2", "val_interval": 1000}, "tag": "scratch_b2_s42",
           "variant": "segresnet_6oar_scratch_b2", "epochs": 500, "label": "B2, 500-epoch recipe (lr 1e-4)"},
}
assert {k: v for k, v in CTRL["b1"]["arm"].items() if k != "name"} == {k: v for k, v in lf.FT_ARM.items() if k != "name"}
TAG = CTRL["b2"]["tag"]                            # smoke jobs (pipeline test with the B2 arm)
SCRATCH_ARM = CTRL["b2"]["arm"]
SMOKE_ARM = {**SCRATCH_ARM, "name": "scratch_smoke", "epochs": 2}
SMOKE_R_ARM = {**SMOKE_ARM, "epochs": 3}            # resume test : 1 more epoch from the last.pt of the smoke job
FIELDS = ["job", "plis", "compte", "kernel_id", "heures_estimees", "statut", "date_push", "date_fin", "source_reprise",
          "remarque"]


# ------------------------------------------------------------------ folds (must be those of phase 8)
def phase8_folds() -> dict:
    """fold -> held-out cases of the phase-8 run ft5 (results/phase8_mrlinac/mrlinac-ft-ft5/ft_summary.json)."""
    s = json.loads((P8_FT5 / "ft_summary.json").read_text(encoding="utf-8"))
    return {int(r["fold"]): sorted(r["held_out"]) for r in s}


def recompute_folds(cases) -> dict:
    """Folds recomputed with src/data/splits.py and the fold seed of the config, both read at the fixed commit."""
    show = lambda p: subprocess.run(["git", "show", f"{lo.REPO_COMMIT}:{p}"], cwd=ROOT, capture_output=True,  # noqa: E731
                                    text=True, encoding="utf-8", check=True).stdout
    ns: dict = {}
    exec(compile(show("src/data/splits.py"), "splits.py", "exec"), ns)
    cfg = yaml.safe_load(show("configs/phase4/segresnet_6oar.yaml"))
    items = [{"patient_id": c} for c in sorted(cases)]
    folds = ns["make_5fold_splits"](items, n_folds=cfg["splits"]["n_folds"], seed=cfg["splits"].get("seed", cfg["experiment"]["seed"]))
    return {f["fold"]: sorted(f["val"]) for f in folds}


def case_list() -> list:
    local = ROOT / "phase5_doserad" / "_dataset_kaggle_account"          # local copy of the MRI dataset, if present
    cases = sorted(p.name.split("_mr.nii")[0] for p in local.glob("1THB*_mr.nii*")) if local.exists() else []
    return cases or sorted(c for v in phase8_folds().values() for c in v)


def check_folds() -> dict:
    p8 = phase8_folds()
    cases = case_list()
    assert len(cases) == N_CASES, len(cases)
    assert sorted(c for v in p8.values() for c in v) == cases, "phase 8 cases != case list"
    new = recompute_folds(cases)
    assert new == p8, "recomputed folds != phase 8 folds"
    return p8


# ------------------------------------------------------------------ GPU budget from MEASURED durations
def _log_events(path: Path) -> list:
    return [(float(e["time"]), e["data"]) for e in json.loads(path.read_text(encoding="utf-8"))
            if e.get("stream_name") == "stdout"]


def measured_budget(epochs: int = 500) -> dict:
    """Estimated duration of one fold (and one session) of the control arm, from the phase-8 run ft5 (same data, same
    network, same grid and patch, 16 iterations / epoch, one T4) :
      train_epoch_s   mean over epochs of t_epoch_s - t_val_s (history.npz), slowest fold kept ;
      overhead_s      '[6] pli k' -> 'Modele segresnet' in the log (start of ft_train.py + loaders), max over folds ;
      val_s           median_val_s of status.json (the single validation), max over folds ;
      infer_s         '[6] pli k : inference' -> next fold / 'Total' in the log, max over folds ;
      setup_s         start of the notebook -> '[6] pli 0' (installation, data_mr, checkpoints), from the log."""
    tr, val, n_ep, worst_epoch = [], [], [], []
    for k in range(5):
        h = np.load(P8_FT5 / f"runs/ft_ls_s42_fold{k}/history.npz")
        t = h["t_epoch_s"] - h["t_val_s"]
        tr.append(float(t.mean()))
        worst_epoch.append(float(t.max()))
        n_ep.append(len(t))
        val.append(float(json.loads((P8_FT5 / f"runs/ft_ls_s42_fold{k}/status.json").read_text())["median_val_s"]))
    ev = _log_events(P8_FT5 / "mrlinac-ft-ft5.log")
    t_of = lambda pat, after=0.0: next(t for t, d in ev if t >= after and re.search(pat, d))  # noqa: E731
    setup = t_of(r"^\[6\] pli 0 :")
    over, inf = [], []
    for k in range(5):
        t_start = t_of(rf"^\[6\] pli {k} : adaptation")
        over.append(t_of(r"^Modele segresnet", t_start) - t_start)
        t_inf = t_of(rf"^\[6\] pli {k} : inference", t_start)
        t_next = t_of(rf"^\[6\] pli {k + 1} : adaptation|^Total :", t_inf)
        inf.append(t_next - t_inf)
    it = {int(m) for _, d in ev for m in re.findall(r"(\d+) iterations/epoque", d)}
    smoke = _log_events(P8_SMOKE / "mrlinac-ft-smoke.log")[-1][0]
    fold_s = max(over) + epochs * max(tr) + max(val) + max(inf)
    return {
        "source": "results/phase8_mrlinac/mrlinac-ft-ft5 (runs/ft_ls_s42_fold*/history.npz, status.json, mrlinac-ft-ft5.log)"
                  " ; smoke : results/phase8_mrlinac/mrlinac-ft-smoke/mrlinac-ft-smoke.log",
        "epochs_measured": n_ep, "iterations_per_epoch": sorted(it), "train_epoch_mean_s": [round(x, 2) for x in tr],
        "train_epoch_max_s": [round(x, 2) for x in worst_epoch], "val_s": [round(x, 1) for x in val],
        "overhead_s": [round(x, 1) for x in over], "infer_s": [round(x, 1) for x in inf], "setup_s": round(setup, 1),
        "smoke_session_s": round(smoke, 1), "s_per_iteration": round(max(tr) / max(it), 3), "epochs": epochs,
        "fold_s": round(fold_s), "job_1fold_h": math.ceil((setup + fold_s) / 360) / 10,
        "job_2folds_h": math.ceil((setup + 2 * fold_s) / 360) / 10,
        "fold_bound_slowest_epoch_h": round((max(over) + epochs * max(worst_epoch) + max(val) + max(inf)) / 3600, 2),
        "smoke_h": math.ceil(smoke / 360) / 10,
    }


# ------------------------------------------------------------------ plan
def job_specs(b: dict) -> dict:
    """b : {"b1": measured_budget(200), "b2": measured_budget(500)}."""
    b1, b = b["b1"], b["b2"]
    j = {"smoke": {"folds": [0], "arm": SMOKE_ARM, "max_train": 6, "max_val": 2, "hours": b["smoke_h"], "source": "",
                   "remarque": "fold 0, 6 training cases, 2 epochs : complete pipeline up to the inference"},
         "smoke-r": {"folds": [0], "arm": SMOKE_R_ARM, "max_train": 6, "max_val": 2, "hours": b["smoke_h"],
                     "source": "smoke", "remarque": "OPTIONAL : test of the resume across sessions (1 more epoch "
                                                    "from the last.pt of smoke) before it is needed"}}
    for k in range(5):
        j[f"b1-f{k}"] = {"folds": [k], "arm": CTRL["b1"]["arm"], "max_train": None, "max_val": None,
                         "hours": b1["job_1fold_h"], "source": "", "ctrl": "b1",
                         "remarque": f"B1 fold {k}, 200 epochs, lr 5e-5, random weights ; measured estimate "
                                     f"{b1['fold_s'] / 3600:.2f} h + installation"}
    for k in range(5):
        j[f"b2-f{k}"] = {"folds": [k], "arm": CTRL["b2"]["arm"], "max_train": None, "max_val": None,
                         "hours": b["job_1fold_h"], "source": "", "ctrl": "b2",
                         "remarque": f"B2 fold {k}, 500 epochs, lr 1e-4, random weights ; measured estimate "
                                     f"{b['fold_s'] / 3600:.2f} h + installation"}
    for k in range(5):
        j[f"b2-f{k}-r"] = {"folds": [k], "arm": CTRL["b2"]["arm"], "max_train": None, "max_val": None, "hours": 0.0,
                           "source": f"b2-f{k}", "ctrl": "b2",
                           "remarque": f"ONLY if b2-f{k} stopped in time_limit : resume from last.pt ; "
                                       f"duration = remaining epochs x {max(b['train_epoch_mean_s']):.1f} s + installation"}
    for v in j.values():
        v.setdefault("ctrl", "smoke")
    return j


def tag_of(spec: dict) -> tuple:
    c = CTRL.get(spec["ctrl"])
    return (c["tag"], c["variant"]) if c else (TAG, CTRL["b2"]["variant"])


def kernel_id(account: str, job: str) -> str:
    return f"{account}/mrlinac-scratch-{la.slug(job)}"


def budgets() -> dict:
    return {"b1": measured_budget(CTRL["b1"]["epochs"]), "b2": measured_budget(CTRL["b2"]["epochs"])}


def plan(b: dict | None = None) -> list[dict]:
    specs = job_specs(b or budgets())
    old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))} if PLAN.exists() else {}
    jobs = []
    for name, s in specs.items():
        o = old.get(name, {})
        acc = o.get("compte") or DEFAULT_ACCOUNTS.get(name, DEFAULT_ACCOUNT)
        if acc not in la.ACCOUNTS:
            sys.exit(f"{name} : unknown account {acc!r} (table ACCOUNTS of phase3_ablation/launch_ablation.py)")
        j = {"job": name, "plis": " ".join(map(str, s["folds"])), "compte": acc, "kernel_id": kernel_id(acc, name),
             "heures_estimees": s["hours"], "statut": "a_lancer", "date_push": "", "date_fin": "",
             "source_reprise": s["source"], "remarque": s["remarque"]}
        if o and o.get("statut", "a_lancer") != "a_lancer":
            for key in ("kernel_id", "statut", "date_push", "date_fin"):
                j[key] = o[key]
        jobs.append(j)
    by = {j["job"]: j for j in jobs}
    for j in jobs:                    # a resume job runs on the account of its source (private output as kernel source)
        src = by.get(j["source_reprise"])
        if src and j["statut"] == "a_lancer" and j["compte"] != src["compte"]:
            j["compte"], j["kernel_id"] = src["compte"], kernel_id(src["compte"], j["job"])
    return jobs


def save(jobs):
    with open(PLAN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)


# ------------------------------------------------------------------ notebooks
def code_cell() -> str:
    """Cell 0, as in launch_ft.build : ft_train.py + inference script + git archive of the fixed commit."""
    full, arc = lo.code_archive()
    ft_src, infer_src = FT.read_text(encoding="utf-8"), INFER.read_text(encoding="utf-8")
    return ("from pathlib import Path\nimport base64, gzip, hashlib, io, tarfile\n"
            f"_FT = {ft_src!r}\n"
            f"_INFER = {infer_src!r}\n"
            "Path('/kaggle/working/ft_train.py').write_text(_FT, encoding='utf-8')\n"
            "Path('/kaggle/working/infer_doserad.py').write_text(_INFER, encoding='utf-8')\n"
            "print('ft_train.py sha256', hashlib.sha256(_FT.encode('utf-8')).hexdigest(), '| infer sha256', "
            "hashlib.sha256(_INFER.encode('utf-8')).hexdigest())\n"
            "# project code : git archive of src/ and configs/ at the commit below (private GitHub repository : no cloning)\n"
            f"_COMMIT = {full!r}\n"
            f"_ARC = base64.b64decode({base64.b64encode(arc).decode('ascii')!r})\n"
            "_REPO = Path('/kaggle/working/mrgrt-seg')\n"
            "_REPO.mkdir(exist_ok=True)\n"
            "with tarfile.open(fileobj=io.BytesIO(gzip.decompress(_ARC))) as _t:\n"
            "    _t.extractall(_REPO, filter='data')\n"
            "(_REPO / 'SOURCE_COMMIT.txt').write_text(_COMMIT)\n"
            "print('project code : commit', _COMMIT, '|', len(_ARC), 'bytes')\n")


def resume_cell(source_kernel: str, names: list, arm: dict, ok_status: list, same_except: list) -> str:
    """Copies last.pt / history.npz / run_meta.json of the previous session (its output is mounted under /kaggle/input
    as a kernel source) into /kaggle/working/runs ; ft_train.py --resume (always passed by the cell) continues."""
    return ("# resume (cell added by launch_scratch.py) : outputs of the previous session\n"
            f"# source notebook : {source_kernel} (mounted under /kaggle/input)\n"
            "import json, shutil\nfrom pathlib import Path\n"
            "_IN, _RUNS = Path('/kaggle/input'), Path('/kaggle/working/runs')\n"
            f"_NAMES = {names!r}\n_ARM = {arm!r}\n_OK_STATUS = {ok_status!r}\n_SAME_EXCEPT = {same_except!r}\n"
            "for _n in _NAMES:\n"
            "    _f = sorted(_IN.rglob(f'{_n}/last.pt'))\n"
            "    if len(_f) != 1:\n"
            "        raise RuntimeError(f'resume : {_n}/last.pt missing or multiple under {_IN} : {_f}')\n"
            "    _src = _f[0].parent\n"
            "    _st = json.loads((_src / 'status.json').read_text(encoding='utf-8'))\n"
            "    _arm = json.loads((_src / 'run_meta.json').read_text(encoding='utf-8'))['arm']\n"
            "    _bad = [k for k in _ARM if k not in _SAME_EXCEPT and _arm.get(k) != _ARM[k]]\n"
            "    if _st.get('status') not in _OK_STATUS or _bad:\n"
            "        raise RuntimeError(f\"resume {_n} : status {_st.get('status')}, different options {_bad}\")\n"
            "    _dst = _RUNS / _n\n"
            "    _dst.mkdir(parents=True, exist_ok=True)\n"
            "    for _fn in ('last.pt', 'history.npz', 'run_meta.json'):\n"
            "        shutil.copy2(_src / _fn, _dst / _fn)\n"
            "    print(f\"resume {_n} : epoch {_st.get('last_epoch')}/{_st.get('epochs')} from {_src}\", flush=True)\n")


def build(job: dict, by: dict, specs: dict) -> Path:
    s = specs[job["job"]]
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    cells = [code_cell()]
    sources = []
    if job["source_reprise"]:
        src = by[job["source_reprise"]]
        sources = [src["kernel_id"]]
        smoke_test = job["job"] == "smoke-r"
        cells.append(resume_cell(src["kernel_id"], [f"{tag_of(s)[0]}_fold{k}" for k in s["folds"]], s["arm"],
                                 ["complete"] if smoke_test else ["time_limit"], ["epochs"] if smoke_test else []))
    c1 = CELL.read_text(encoding="utf-8")
    c1 = lf.setv(c1, "REPO_COMMIT", repr(lo.REPO_COMMIT))
    c1 = lf.setv(c1, "FOLDS", repr(s["folds"]))
    c1 = lf.setv(c1, "ARM", repr(s["arm"]))
    c1 = lf.setv(c1, "TAG", repr(tag_of(s)[0]))
    c1 = lf.setv(c1, "VARIANT", repr(tag_of(s)[1]))
    c1 = lf.setv(c1, "MAX_TRAIN", repr(s["max_train"]))
    c1 = lf.setv(c1, "MAX_VAL", repr(s["max_val"]))
    ns: dict = {}
    exec(re.search(r"(?m)^ARM = .*$", c1).group(0), ns)        # Python literal, not JSON (lesson of phase 6)
    assert ns["ARM"] == s["arm"]
    assert '"--init"' not in c1, "the training command of the control must not contain --init"
    cells.append(c1)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": sources}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


# ------------------------------------------------------------------ checks before a push (read-only CLI calls)
def data_access(account: str) -> tuple[bool, str]:
    """True if `account` can list the files of both DoseRAD datasets (kaggle datasets files, read only)."""
    bad = []
    for ds in DATASETS:
        code, out = la.kaggle(account, "datasets", "files", ds)
        out = "\n".join(l for l in out.splitlines() if "Page Token" not in l)   # random cursor : may contain "403"
        ok = code == 0 and re.search(r"(?m)^\s*1THB\d{3}_", out) is not None \
            and not re.search(r"\b40[34] Client Error|forbidden|not found|permission denied", out, re.I)
        if not ok:
            first = next((l for l in out.splitlines() if l.strip()), "")[:160]
            bad.append(f"{ds} (code {code} : {first})")
    return not bad, "; ".join(bad)


def account_ok(account: str) -> bool:
    try:
        la.check_account(account)
        return True
    except SystemExit as e:
        print(f"   {e}")
        return False


def summary_of(job: dict) -> list:
    p = OUTPUTS / job["kernel_id"].split("/", 1)[1] / "scratch_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def refuse_reason(j: dict, by: dict, allow_concurrent: bool) -> str:
    if j["statut"] != "a_lancer":
        return f"already pushed ({j['statut']})"
    if j["job"] != "smoke" and not j["source_reprise"] and by["smoke"]["statut"] != "complete":
        return "the short trial (smoke) must be finished (status complete) before the folds"
    if j["source_reprise"]:
        src = by[j["source_reprise"]]
        want = "complete" if j["job"] == "smoke-r" else "time_limit"
        st = [r.get("status") for r in summary_of(src)]
        if src["statut"] not in ("complete", "error") or want not in st:
            return (f"resume useless or impossible : {src['job']} status {src['statut']}, fold(s) {st or 'not fetched'} "
                    f"(expected {want} in {OUTPUTS.name}/.../scratch_summary.json, after --fetch)")
    busy = [o["job"] for o in by.values() if o["compte"] == j["compte"] and o["statut"] in ("pousse", "running", "queued")]
    if busy and not allow_concurrent:
        return f"{j['compte']} already has a job in progress {busy} (simultaneous GPU sessions not verified : --allow-concurrent)"
    return ""


SMALL = (r"^(runs/[^/]+\.(csv|json)$|runs/[^/]+/(run_meta\.json|history\.npz|status\.json)$|scratch_summary\.json$|"
         r"doserad_scratch/)")


def print_budget(bb: dict, jobs: list):
    for c in ("b1", "b2"):
        b = bb[c]
        print(f"   {CTRL[c]['label']} : per fold {b['fold_s'] / 3600:.2f} h ; one-fold job {b['job_1fold_h']} h")
    b = bb["b2"]
    print(f"GPU budget (measured durations ; {b['source']}) :")
    print(f"   {b['iterations_per_epoch']} iterations/epoch ; training epoch (mean per fold) "
          f"{b['train_epoch_mean_s']} s -> {b['s_per_iteration']} s/iteration (slowest fold)")
    print(f"   per fold : start-up {max(b['overhead_s'])} s + {b['epochs']} x {max(b['train_epoch_mean_s'])} s + "
          f"validation {max(b['val_s'])} s + inference {max(b['infer_s'])} s = {b['fold_s']} s "
          f"({b['fold_s'] / 3600:.2f} h) ; bound with the slowest epoch {b['fold_bound_slowest_epoch_h']} h")
    print(f"   session : installation {b['setup_s']} s ; 1 fold {b['job_1fold_h']} h, 2 folds {b['job_2folds_h']} h "
          f"(prudent bound 9 h ; clean stop MAX_TRAIN_HOURS of the cell) ; smoke {b['smoke_h']} h")
    for a in sorted({j["compte"] for j in jobs}):
        h = sum(float(j["heures_estimees"]) for j in jobs if j["compte"] == a and j["job"] != "smoke-r")
        print(f"   {a:<18} {h:5.1f} h estimated (without resume or smoke-r) ; weekly quota "
              f"{la.QUOTA_H:.0f} h not verified")
    print(f"   total {sum(float(j['heures_estimees']) for j in jobs if j['job'] != 'smoke-r'):.1f} h GPU "
          f"(smoke + 5 folds B1 + 5 folds B2, without resume)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--allow-concurrent", action="store_true", help="with --push : allows 2 jobs at a time per account")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--check-access", action="store_true", help="read only : account + access to the DoseRAD datasets")
    ap.add_argument("--accounts", default="", help="with --check-access (default : all the accounts of ACCOUNTS)")
    a = ap.parse_args()
    p8 = check_folds()
    b = budgets()
    specs = job_specs(b)
    jobs = plan(b)
    by = {j["job"]: j for j in jobs}
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if a.check_access:
        for acc in [x for x in a.accounts.split(",") if x] or list(la.ACCOUNTS):
            ok_a = account_ok(acc)
            ok_d, why = data_access(acc) if ok_a else (False, "authentication not verified")
            print(f"   {acc:<18} authentication {'OK' if ok_a else 'FAILED'} | DoseRAD datasets "
                  f"{'accessible' if ok_d else 'NOT accessible : ' + why}")
        return

    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<8} {j['kernel_id']:<40} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch:
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(OUTPUTS / j["kernel_id"].split("/", 1)[1]), SMALL], env=la.kenv(j["compte"]))
                    for r in summary_of(j):
                        print(f"     fold {r['fold']} : status {r.get('status')}, {r.get('hours')} h, inference "
                              f"{r.get('infer_code')}" + ("  -> resume : job b2-f%d-r" % r["fold"]
                                                         if r.get("status") == "time_limit" else ""))
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | commit {lo.REPO_COMMIT} | folds = phase 8 "
          f"({', '.join(str(len(v)) for v in p8.values())} held-out cases)")
    print_budget(b, jobs)
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j, by, specs)
        print(f"  {j['job']:<8} {j['kernel_id']:<40} folds {j['plis']:<4} {float(j['heures_estimees']):4.1f} h  "
              f"status={j['statut']}" + (f"  resume of {j['source_reprise']}" if j["source_reprise"] else ""))
        if not a.push:
            continue
        why = refuse_reason(j, by, a.allow_concurrent)
        if why:
            print(f"     REFUSED : {why}")
            continue
        la.check_account(j["compte"])                         # sys.exit if the token is not the expected account
        ok, why = data_access(j["compte"])
        if not ok:
            print(f"     REFUSED : {j['compte']} has no access to the DoseRAD datasets ({why}) ; add it as a collaborator "
                  f"from the Kaggle page of {DATA_OWNER}")
            continue
        code, out = la.kaggle(j["compte"], "kernels", "push", "-p", str(d))
        print("     " + out.replace("\n", "\n     "))
        j["statut"] = "pousse" if code == 0 and "error" not in out.lower() else "echec_push"
        j["date_push"] = time.strftime("%Y-%m-%d %H:%M")
    save(jobs)
    if not a.push:
        print(f"\nPlan : {PLAN}\n(DRY-RUN : nothing was sent ; --push --jobs <list> to launch)")


if __name__ == "__main__":
    main()
