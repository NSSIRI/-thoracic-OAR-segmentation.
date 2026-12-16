#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - experiment C-long : from-scratch arm of the learning curve with the long recipe (protocol
PROTOCOLE_COURBE_LONGUE.md, fixed on 04/12/2026 before any result). Reuses, read only, courbe_mrlinac/launch_courbe.py
(subsets, budget model, access checks), its Kaggle cell courbe_mrlinac_kaggle.py and ft_train_subset.py UNCHANGED, and
scratch_mrlinac/launch_scratch.py (arm of control B2 = S-long).

Only the arm differs from the from-scratch arm of experiment C : recipe of B2 (lr of the config 1e-4 -> 1e-6) and
8 000 iterations for each size, as B2 with 31-32 cases (500 epochs x 16 iterations). Same folds, same subsets (draw 1),
same seed, same inference and evaluation. No pre-trained arm is run : the existing one (experiment C) is the comparator.

One notebook = one fold, one size :  sl-f<k>-n<n>  (k = 0..4 ; n = 4, 8, 16 ; draw 1)  -> 15 notebooks ;
    smoke-sl   fold 0, 4 cases, 40 epochs : pipeline test with the long arm.
Datasets : the two DoseRAD sets of kaggle_account only (no starting weights).

DRY-RUN by default ; nothing is sent without --push --jobs <list>.
    python launch_courbe_longue.py                              # budget + plan + notebooks (dry run)
    python launch_courbe_longue.py --check-access [--accounts a,b]
    python launch_courbe_longue.py --jobs smoke-sl --push       # push THESE jobs (after the checks below)
    python launch_courbe_longue.py --status | --fetch [--jobs ...]
Before any push : check_account(account), access to the DoseRAD sets ; one GPU session per account ; the smoke job
complete before the others. Token files are never read (la.kenv).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lc = _load("launch_courbe", P8 / "courbe_mrlinac" / "launch_courbe.py")
ls, lf, lo, la = lc.ls, lc.lf, lc.lo, lc.la

PLAN = HERE / "runs_plan_courbe_longue.csv"
BUILD = HERE / "_build_kernels"
OUTPUTS = HERE / "kaggle_outputs"                 # fetched outputs (git-ignored : DoseRAD, CC BY-NC 4.0)
ITERATIONS = 8000                                 # 500 epochs x 16 iterations (31-32 cases, control B2)
SIZES = (4, 8, 16)
DRAW = 1                                          # reduced version : draw 1 only (PROTOCOLE_COURBE_LONGUE.md)
SMOKE_EPOCHS = 40
LONG_ARM = ls.CTRL["b2"]["arm"]                   # arm of control B2 (S-long), unchanged
# Default accounts (column `compte` of the plan, editable ; a value already in the CSV wins),
# as the from-scratch arm of experiment C.
ACCOUNT = dict(lc.SC_ACCOUNT)
FIELDS = lc.FIELDS


# ------------------------------------------------------------------ recipe
def arm_for(n: int) -> dict:
    """Arm of B2 ; only the name, the number of epochs (8 000 iterations), the single validation and the frequency of
    last.pt change."""
    ipe = math.ceil(n / lc.batch_size())
    assert ITERATIONS % ipe == 0, (n, ipe)
    epochs = ITERATIONS // ipe
    return {**LONG_ARM, "name": "courbe_longue_sc", "epochs": epochs, "val_interval": 10 ** 6,
            "save_every": max(1, epochs // 20)}


def tag(n: int, smoke: bool = False) -> str:
    return f"{'clsmoke' if smoke else 'cl'}_sc_n{n}_d{DRAW}_s42"


# ------------------------------------------------------------------ budget (model of experiment C : fixed + slope x it)
def train_s(bb: dict, n: int, epochs: int | None = None) -> float:
    b = bb["b"]
    ipe = math.ceil(n / lc.batch_size())
    ep = arm_for(n)["epochs"] if epochs is None else epochs
    return max(b["overhead_s"]) + ep * (bb["fixed_s"] + bb["slope_s"] * ipe) + max(b["val_s"])


def job_hours(bb: dict, n: int, smoke: bool = False) -> float:
    b = bb["b"]
    return math.ceil((b["setup_s"] + train_s(bb, n, SMOKE_EPOCHS if smoke else None) + max(b["infer_s"])) / 360) / 10


# ------------------------------------------------------------------ plan
def training(k: int, n: int, p8_folds: dict, smoke: bool = False) -> dict:
    arm = arm_for(n)
    if smoke:
        arm = {**arm, "name": "courbe_longue_smoke", "epochs": SMOKE_EPOCHS, "save_every": 10}
    t = tag(n, smoke)
    return {"tag": t, "variant": f"segresnet_6oar_{t.rsplit('_s', 1)[0]}", "arm": arm, "fold": k, "n": n, "draw": DRAW,
            "init": False, "train_cases": lc.subset(p8_folds, k, n, DRAW), "held_out": p8_folds[k]}


def job_specs(bb: dict, p8_folds: dict) -> dict:
    j = {"smoke-sl": {"fold": 0, "n": 4, "smoke": True, "hours": job_hours(bb, 4, True),
                      "remarque": f"fold 0, 4 cases (draw {DRAW}), {SMOKE_EPOCHS} epochs, long recipe : complete pipeline"}}
    for k in range(5):
        for n in SIZES:
            j[f"sl-f{k}-n{n}"] = {"fold": k, "n": n, "smoke": False, "hours": job_hours(bb, n),
                                  "remarque": f"from scratch, long recipe, {n} cases (draw {DRAW}), "
                                              f"{arm_for(n)['epochs']} epochs"}
    for s in j.values():
        s["trainings"] = [training(s["fold"], s["n"], p8_folds, s["smoke"])]
    return j


def kernel_id(account: str, job: str) -> str:
    return f"{account}/mrlinac-courbe-longue-{la.slug(job)}"


def plan(specs: dict) -> list[dict]:
    old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))} if PLAN.exists() else {}
    jobs = []
    for name, s in specs.items():
        o = old.get(name, {})
        acc = o.get("compte") or ACCOUNT[s["fold"]]
        if acc not in la.ACCOUNTS:
            sys.exit(f"{name} : unknown account {acc!r} (table ACCOUNTS of phase3_ablation/launch_ablation.py)")
        j = {"job": name, "bras": "sc", "plis": str(s["fold"]), "entrainements": f"n{s['n']}d{DRAW}", "compte": acc,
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


# ------------------------------------------------------------------ notebooks (cells of experiment C, unchanged)
def build(job: dict, s: dict) -> Path:
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    c1 = lc.CELL.read_text(encoding="utf-8")
    c1 = lf.setv(c1, "REPO_COMMIT", repr(lo.REPO_COMMIT))
    c1 = lf.setv(c1, "FOLD", repr(s["fold"]))
    c1 = lf.setv(c1, "ARM_KEY", repr("sc"))
    c1 = lf.setv(c1, "HELD_OUT", repr(s["trainings"][0]["held_out"]))
    c1 = lf.setv(c1, "TRAININGS", repr(s["trainings"]))
    ns: dict = {}
    exec(re.search(r"(?m)^TRAININGS = .*$", c1).group(0), ns)        # Python literal, not JSON (lesson of phase 6)
    assert ns["TRAININGS"] == s["trainings"]
    cells = [ls.code_cell(), lc.wrapper_cell(), c1]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": lc.DOSERAD, "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def summary_of(job: dict) -> list:
    p = OUTPUTS / job["kernel_id"].split("/", 1)[1] / "courbe_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def refuse_reason(j: dict, by: dict, allow_concurrent: bool) -> str:
    if j["statut"] != "a_lancer":
        return f"already pushed ({j['statut']})"
    if j["job"] != "smoke-sl" and by["smoke-sl"]["statut"] != "complete":
        return "the short trial (smoke-sl) must be finished (status complete) before the other jobs"
    busy = [o["job"] for o in by.values() if o["compte"] == j["compte"] and o["statut"] in ("pousse", "running", "queued")]
    if busy and not allow_concurrent:
        return f"{j['compte']} already has a job in progress {busy} (--allow-concurrent to override)"
    return ""


def print_budget(bb: dict, jobs: list):
    b = bb["b"]
    print(f"GPU budget (model of experiment C) : epoch = {bb['fixed_s']} s + {bb['slope_s']} s x iterations "
          f"({bb['source_small']})")
    for n in SIZES:
        print(f"   {n:>2} cases : {arm_for(n)['epochs']} epochs -> {train_s(bb, n) / 3600:.2f} h per training "
              f"(start-up and validation included) ; ceiling of the cell {lc_max_hours():.1f} h")
    print(f"   per notebook : installation {b['setup_s']} s + inference {max(b['infer_s'])} s")
    for a in sorted({j["compte"] for j in jobs}):
        h = sum(float(j["heures_estimees"]) for j in jobs if j["compte"] == a)
        print(f"   {a:<18} {h:5.1f} h estimated ; weekly quota {la.QUOTA_H:.0f} h not verified")
    print(f"   total {sum(float(j['heures_estimees']) for j in jobs):.1f} h GPU (1 short trial + {len(jobs) - 1} notebooks)")


def lc_max_hours() -> float:
    return float(re.search(r"(?m)^MAX_TRAIN_HOURS = (.*)$", lc.CELL.read_text(encoding="utf-8")).group(1))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--allow-concurrent", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--check-access", action="store_true", help="read only : account + DoseRAD datasets")
    ap.add_argument("--accounts", default="")
    a = ap.parse_args()
    p8 = ls.check_folds()
    bb = lc.budget()
    specs = job_specs(bb, p8)
    jobs = plan(specs)
    by = {j["job"]: j for j in jobs}
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if a.check_access:
        for acc in [x for x in a.accounts.split(",") if x] or sorted(set(ACCOUNT.values())):
            ok_a = ls.account_ok(acc)
            ok_d, _ = ls.data_access(acc) if ok_a else (False, "")
            print(f"   {acc:<18} authentication {'OK' if ok_a else 'FAILED'} | DoseRAD {'yes' if ok_d else 'NO'}")
        return

    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<10} {j['kernel_id']:<50} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch:
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(OUTPUTS / j["kernel_id"].split("/", 1)[1]), lc.SMALL], env=la.kenv(j["compte"]))
                    for r in summary_of(j):
                        print(f"     {r['tag']} : status {r.get('status')}, {r.get('hours')} h, median epoch "
                              f"{r.get('median_train_s')} s, inference {r.get('infer_code')}")
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | commit {lo.REPO_COMMIT} | folds = phase 8 | "
          f"subsets sha256 {lc.subsets_sha256(p8)[:16]} (those of experiment C)")
    print_budget(bb, jobs)
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j, specs[j["job"]])
        print(f"  {j['job']:<10} {j['kernel_id']:<50} {j['entrainements']:<6} {float(j['heures_estimees']):4.1f} h  "
              f"status={j['statut']}")
        if not a.push:
            continue
        why = refuse_reason(j, by, a.allow_concurrent)
        if why:
            print(f"     REFUSED : {why}")
            continue
        la.check_account(j["compte"])                         # sys.exit if the token is not the expected account
        ok, why = ls.data_access(j["compte"])
        if not ok:
            print(f"     REFUSED : {j['compte']} has no access to the DoseRAD datasets ({why})")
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
