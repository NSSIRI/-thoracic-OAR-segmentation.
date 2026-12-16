#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - experiment C, learning curve on the MR-Linac cases (protocol PROTOCOLE_COURBE.md, fixed on
29/11/2026 before any result). Reuses, read only, phase8_mrlinac/scratch_mrlinac/launch_scratch.py (folds, code cell,
access checks, Kaggle helpers) and phase8_mrlinac/launch_ft.py (FT_ARM).

Notebook = [code archive of commit lo.REPO_COMMIT + ft_train.py + inference script of phase 6] + [ft_train_subset.py]
+ [courbe_mrlinac_kaggle.py]. One notebook = one fold, one arm (pt = pre-trained, sc = from scratch) :
    <arm>-f<k>-a   draw 1 : 4, 8 and 16 cases ;     <arm>-f<k>-b   draws 2 and 3 : 4 and 8 cases ;
    smoke-pt, smoke-sc   fold 0, draw 1, 4 cases, 40 epochs : pipeline test + duration of an epoch at 2 iterations.
Datasets : the two DoseRAD sets of kaggle_account ; + the three phase-6 weights sets for the pt arm.

DRY-RUN by default ; nothing is sent without --push --jobs <list>.
    python launch_courbe.py                                  # budget + plan + notebooks (dry run)
    python launch_courbe.py --check-access [--accounts a,b]  # read only : config view + datasets files per account
    python launch_courbe.py --jobs smoke-pt,smoke-sc --push  # push THESE jobs (after the checks below)
    python launch_courbe.py --status | --fetch [--jobs ...]
Before any push : check_account(account), access to the DoseRAD sets and, for the pt arm, to the weights sets ; one GPU
session per account ; both smoke jobs complete before the curve jobs. Token files are never read (la.kenv).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ls = _load("launch_scratch", P8 / "scratch_mrlinac" / "launch_scratch.py")
lf, lo, la = ls.lf, ls.lo, ls.la

DATA_OWNER = "kaggle_account"
DOSERAD = ls.DATASETS
WEIGHTS = [f"{DATA_OWNER}/seg6-weights-base-opt", f"{DATA_OWNER}/seg6-weights-base-opt-b",
           f"{DATA_OWNER}/seg6-weights-base-opt-c"]
PLAN = HERE / "runs_plan_courbe.csv"
BUILD = HERE / "_build_kernels"
OUTPUTS = HERE / "kaggle_outputs"                 # fetched outputs (git-ignored : DoseRAD, CC BY-NC 4.0)
CELL = HERE / "courbe_mrlinac_kaggle.py"
WRAP = HERE / "ft_train_subset.py"
N_CASES = ls.N_CASES
SUBSET_SEED = 20261129                            # PROTOCOLE_COURBE.md, section 5
ITERATIONS = 3200                                 # 200 epochs x 16 iterations (31-32 cases, phase 8 and B1)
SIZES = {4: (1, 2, 3), 8: (1, 2, 3), 16: (1,)}    # n -> draws
JOB_DRAWS = {"a": [(4, 1), (8, 1), (16, 1)], "b": [(4, 2), (8, 2), (4, 3), (8, 3)]}
SMOKE_EPOCHS = 40
# Default accounts (column `compte` of the plan, editable ; a value already in the CSV wins).
SC_ACCOUNT = {0: "kaggle_account", 1: "kaggle_account", 2: "kaggle_account", 3: "kaggle_account", 4: "kaggle_account"}
PT_JOB_ACCOUNT = {"pt-f0-a": "kaggle_account", "pt-f0-b": "kaggle_account", "pt-f1-a": "kaggle_account", "pt-f1-b": "kaggle_account",
                  "pt-f2-a": "kaggle_account", "pt-f2-b": "kaggle_account", "pt-f3-a": "kaggle_account", "pt-f3-b": "kaggle_account",
                  "pt-f4-a": "kaggle_account", "pt-f4-b": "kaggle_account"}
FIELDS = ["job", "bras", "plis", "entrainements", "compte", "kernel_id", "heures_estimees", "statut", "date_push",
          "date_fin", "remarque"]


# ------------------------------------------------------------------ recipe
def batch_size() -> int:
    cfg = yaml.safe_load(subprocess.run(["git", "show", f"{lo.REPO_COMMIT}:configs/phase4/segresnet_6oar.yaml"],
                                        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert lf.FT_ARM.get("batch_size") is None
    return int(cfg["train"]["batch_size"])


def arm_for(key: str, n: int) -> dict:
    """FT_ARM of phase 8 ; only the name, the number of epochs (3 200 iterations), the single validation and the
    frequency of last.pt change."""
    ipe = math.ceil(n / batch_size())
    assert ITERATIONS % ipe == 0, (n, ipe)
    epochs = ITERATIONS // ipe
    return {**lf.FT_ARM, "name": f"courbe_{key}", "epochs": epochs, "val_interval": 10 ** 6,
            "save_every": max(1, epochs // 20)}


def tag(key: str, n: int, d: int, smoke: bool = False) -> str:
    return f"{'csmoke' if smoke else 'c'}_{key}_n{n}_d{d}_s42"


# ------------------------------------------------------------------ subsets
def train_cases(p8_folds: dict, k: int) -> list:
    held = set(p8_folds[k])
    return sorted(c for v in p8_folds.values() for c in v if c not in held)


def permutation(p8_folds: dict, k: int, d: int) -> list:
    tc = train_cases(p8_folds, k)
    return [tc[i] for i in np.random.default_rng([SUBSET_SEED, k, d]).permutation(len(tc))]


def subset(p8_folds: dict, k: int, n: int, d: int) -> list:
    return permutation(p8_folds, k, d)[:n]


def subsets_sha256(p8_folds: dict) -> str:
    allsub = {f"{k}-{n}-{d}": subset(p8_folds, k, n, d) for k in range(5) for n, ds in SIZES.items() for d in ds}
    return hashlib.sha256(json.dumps(allsub, sort_keys=True).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ budget (measured durations, linear in iterations)
def smoke_epoch_s() -> tuple[float, int, str]:
    """Duration of one training epoch at few iterations : the smoke of C if fetched (2 iterations), otherwise epoch 2 of
    the smoke of B (6 cases, 3 iterations)."""
    c = sorted(OUTPUTS.glob("mrlinac-courbe-smoke-*/runs/csmoke_*_fold0/history.npz"))
    if c:
        v = [float(np.median(np.load(p)["t_epoch_s"][1:] - np.load(p)["t_val_s"][1:])) for p in c]
        return max(v), 2, f"short trial of C ({len(c)} trainings, median of epochs 2 to {SMOKE_EPOCHS})"
    p = P8 / "scratch_mrlinac" / "kaggle_outputs" / "mrlinac-scratch-smoke" / "runs" / "scratch_b2_s42_fold0" / "history.npz"
    h = np.load(p)
    return float(h["t_epoch_s"][1] - h["t_val_s"][1]), 3, "short trial of B (epoch 2, 6 cases, 3 iterations) - PROVISIONAL"


def budget() -> dict:
    b = ls.measured_budget(200)
    t16 = max(b["train_epoch_mean_s"])                   # 16 iterations, slowest fold of ft5
    ts, its, src = smoke_epoch_s()
    slope = (t16 - ts) / (16 - its)
    fixed = ts - slope * its
    per_train = {}
    for n in SIZES:
        a = arm_for("sc", n)
        ipe = math.ceil(n / batch_size())
        per_train[n] = max(b["overhead_s"]) + a["epochs"] * (fixed + slope * ipe) + max(b["val_s"])
    return {"b": b, "fixed_s": round(fixed, 2), "slope_s": round(slope, 3), "source_small": src,
            "per_train_s": {n: round(v) for n, v in per_train.items()}}


def job_hours(bb: dict, draws: list, smoke: bool = False) -> float:
    b = bb["b"]
    if smoke:
        train = max(b["overhead_s"]) + SMOKE_EPOCHS * (bb["fixed_s"] + bb["slope_s"] * 2) + max(b["val_s"])
    else:
        train = sum(bb["per_train_s"][n] for n, _ in draws)
    return math.ceil((b["setup_s"] + train + len(draws) * max(b["infer_s"])) / 360) / 10


# ------------------------------------------------------------------ plan
def job_specs(bb: dict, p8_folds: dict) -> dict:
    j = {}
    for key in ("pt", "sc"):
        j[f"smoke-{key}"] = {"arm_key": key, "fold": 0, "smoke": True, "draws": [(4, 1)],
                             "hours": job_hours(bb, [(4, 1)], True),
                             "remarque": f"fold 0, 4 cases (draw 1), {SMOKE_EPOCHS} epochs : complete pipeline and duration "
                                         f"of an epoch at 2 iterations"}
    for key in ("pt", "sc"):
        for k in range(5):
            for part, draws in JOB_DRAWS.items():
                j[f"{key}-f{k}-{part}"] = {"arm_key": key, "fold": k, "smoke": False, "draws": draws,
                                          "hours": job_hours(bb, draws),
                                          "remarque": ("pre-trained" if key == "pt" else "from scratch") + ", draws "
                                          + ", ".join(f"{n} cases d{d}" for n, d in draws)}
    for s in j.values():
        s["trainings"] = trainings(s, p8_folds)
    return j


def trainings(s: dict, p8_folds: dict) -> list:
    out = []
    for n, d in s["draws"]:
        arm = arm_for(s["arm_key"], n)
        if s["smoke"]:
            arm = {**arm, "name": f"courbe_smoke_{s['arm_key']}", "epochs": SMOKE_EPOCHS, "save_every": 10}
        t = tag(s["arm_key"], n, d, s["smoke"])
        out.append({"tag": t, "variant": f"segresnet_6oar_{t.rsplit('_s', 1)[0]}", "arm": arm, "fold": s["fold"],
                    "n": n, "draw": d, "init": s["arm_key"] == "pt",
                    "train_cases": subset(p8_folds, s["fold"], n, d), "held_out": p8_folds[s["fold"]]})
    return out


def kernel_id(account: str, job: str) -> str:
    return f"{account}/mrlinac-courbe-{la.slug(job)}"


def default_account(name: str, s: dict) -> str:
    if s["smoke"]:
        return "kaggle_account" if s["arm_key"] == "pt" else SC_ACCOUNT[0]
    return PT_JOB_ACCOUNT[name] if s["arm_key"] == "pt" else SC_ACCOUNT[s["fold"]]


def plan(specs: dict) -> list[dict]:
    old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))} if PLAN.exists() else {}
    jobs = []
    for name, s in specs.items():
        o = old.get(name, {})
        acc = o.get("compte") or default_account(name, s)
        if acc not in la.ACCOUNTS:
            sys.exit(f"{name} : unknown account {acc!r} (table ACCOUNTS of phase3_ablation/launch_ablation.py)")
        j = {"job": name, "bras": s["arm_key"], "plis": str(s["fold"]),
             "entrainements": " ".join(f"n{n}d{d}" for n, d in s["draws"]), "compte": acc,
             "kernel_id": kernel_id(acc, name), "heures_estimees": s["hours"], "statut": "a_lancer", "date_push": "",
             "date_fin": "", "remarque": s["remarque"]}
        if o and o.get("statut", "a_lancer") != "a_lancer":
            for key in ("kernel_id", "statut", "date_push", "date_fin"):
                j[key] = o[key]
        jobs.append(j)
    return jobs


def save(jobs):
    with open(PLAN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)


# ------------------------------------------------------------------ notebooks
def wrapper_cell() -> str:
    src = WRAP.read_text(encoding="utf-8")
    return ("from pathlib import Path\nimport hashlib\n"
            f"_WRAP = {src!r}\n"
            "Path('/kaggle/working/ft_train_subset.py').write_text(_WRAP, encoding='utf-8')\n"
            "print('ft_train_subset.py sha256', hashlib.sha256(_WRAP.encode('utf-8')).hexdigest())\n")


def build(job: dict, s: dict) -> Path:
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    c1 = CELL.read_text(encoding="utf-8")
    c1 = lf.setv(c1, "REPO_COMMIT", repr(lo.REPO_COMMIT))
    c1 = lf.setv(c1, "FOLD", repr(s["fold"]))
    c1 = lf.setv(c1, "ARM_KEY", repr(s["arm_key"]))
    c1 = lf.setv(c1, "HELD_OUT", repr(s["trainings"][0]["held_out"]))
    c1 = lf.setv(c1, "TRAININGS", repr(s["trainings"]))
    ns: dict = {}
    exec(re.search(r"(?m)^TRAININGS = .*$", c1).group(0), ns)        # Python literal, not JSON (lesson of phase 6)
    assert ns["TRAININGS"] == s["trainings"]
    cells = [ls.code_cell(), wrapper_cell(), c1]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": DOSERAD + (WEIGHTS if s["arm_key"] == "pt" else []), "competition_sources": [],
            "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


# ------------------------------------------------------------------ checks before a push (read-only CLI calls)
def weights_access(account: str) -> tuple[bool, str]:
    bad = []
    for ds in WEIGHTS:
        code, out = la.kaggle(account, "datasets", "files", ds)
        out = "\n".join(l for l in out.splitlines() if "Page Token" not in l)
        ok = code == 0 and "opt_ls_s42_fold" in out \
            and not re.search(r"\b40[34] Client Error|forbidden|not found|permission denied", out, re.I)
        if not ok:
            bad.append(f"{ds} (code {code})")
    return not bad, "; ".join(bad)


def summary_of(job: dict) -> list:
    p = OUTPUTS / job["kernel_id"].split("/", 1)[1] / "courbe_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def refuse_reason(j: dict, by: dict, allow_concurrent: bool) -> str:
    if j["statut"] != "a_lancer":
        return f"already pushed ({j['statut']})"
    if not j["job"].startswith("smoke") and any(by[s]["statut"] != "complete" for s in ("smoke-pt", "smoke-sc")):
        return "both short trials (smoke-pt, smoke-sc) must be finished (status complete) before the curve"
    busy = [o["job"] for o in by.values() if o["compte"] == j["compte"] and o["statut"] in ("pousse", "running", "queued")]
    if busy and not allow_concurrent:
        return f"{j['compte']} already has a job in progress {busy} (simultaneous GPU sessions not verified : --allow-concurrent)"
    return ""


SMALL = (r"^(runs/[^/]+\.(csv|json)$|runs/[^/]+/(run_meta\.json|history\.npz|status\.json|subset\.json)$|"
         r"courbe_summary\.json$|doserad_courbe/)")


def print_budget(bb: dict, jobs: list):
    b = bb["b"]
    print(f"GPU budget (measured durations) : epoch = {bb['fixed_s']} s + {bb['slope_s']} s x iterations")
    print(f"   16 iterations : phase 8 ft5 (mean of the slowest fold {max(b['train_epoch_mean_s'])} s) ; "
          f"few iterations : {bb['source_small']}")
    for n, s in bb["per_train_s"].items():
        print(f"   {n:>2} cases : {arm_for('sc', n)['epochs']} epochs -> {s / 3600:.2f} h per training "
              f"(start-up {max(b['overhead_s'])} s and validation {max(b['val_s'])} s included)")
    print(f"   per notebook : installation {b['setup_s']} s + inference {max(b['infer_s'])} s per model")
    for a in sorted({j["compte"] for j in jobs}):
        h = sum(float(j["heures_estimees"]) for j in jobs if j["compte"] == a)
        print(f"   {a:<18} {h:5.1f} h estimated ; weekly quota {la.QUOTA_H:.0f} h not verified")
    print(f"   total {sum(float(j['heures_estimees']) for j in jobs):.1f} h GPU (2 short trials + 20 notebooks)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--allow-concurrent", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--check-access", action="store_true", help="read only : account + DoseRAD datasets + weights datasets")
    ap.add_argument("--accounts", default="")
    a = ap.parse_args()
    p8 = ls.check_folds()
    bb = budget()
    specs = job_specs(bb, p8)
    jobs = plan(specs)
    by = {j["job"]: j for j in jobs}
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if a.check_access:
        for acc in [x for x in a.accounts.split(",") if x] or list(la.ACCOUNTS):
            ok_a = ls.account_ok(acc)
            ok_d, why = ls.data_access(acc) if ok_a else (False, "authentication not verified")
            ok_w, why_w = weights_access(acc) if ok_a else (False, "")
            print(f"   {acc:<18} authentication {'OK' if ok_a else 'FAILED'} | DoseRAD "
                  f"{'yes' if ok_d else 'NO'} | starting weights {'yes' if ok_w else 'NO'}")
        return

    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<10} {j['kernel_id']:<44} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch:
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(OUTPUTS / j["kernel_id"].split("/", 1)[1]), SMALL], env=la.kenv(j["compte"]))
                    for r in summary_of(j):
                        print(f"     {r['tag']} : status {r.get('status')}, {r.get('hours')} h, median epoch "
                              f"{r.get('median_train_s')} s, inference {r.get('infer_code')}")
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | commit {lo.REPO_COMMIT} | folds = phase 8 "
          f"({', '.join(str(len(v)) for v in p8.values())} held-out cases) | subsets sha256 "
          f"{subsets_sha256(p8)[:16]}")
    print_budget(bb, jobs)
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j, specs[j["job"]])
        print(f"  {j['job']:<10} {j['kernel_id']:<44} {j['entrainements']:<18} {float(j['heures_estimees']):4.1f} h  "
              f"status={j['statut']}")
        if not a.push:
            continue
        why = refuse_reason(j, by, a.allow_concurrent)
        if why:
            print(f"     REFUSED : {why}")
            continue
        la.check_account(j["compte"])                         # sys.exit if the token is not the expected account
        ok, why = ls.data_access(j["compte"])
        if ok and j["bras"] == "pt":
            ok, why = weights_access(j["compte"])
        if not ok:
            print(f"     REFUSED : {j['compte']} has no access to the required datasets ({why}) ; sharing to be done by "
                  f"the owner from the Kaggle page of {DATA_OWNER}")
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
