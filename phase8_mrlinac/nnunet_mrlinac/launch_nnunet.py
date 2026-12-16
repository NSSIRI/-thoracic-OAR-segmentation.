#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - experiment N : nnU-Net from scratch on the MR-Linac cases (protocol PROTOCOLE_NNUNET.md, fixed on
05/12/2026 before any result). Reuses, read only, scratch_mrlinac/launch_scratch.py (phase-8 folds, access checks) and
the Kaggle helpers of phase3_ablation/launch_ablation.py.

Two notebooks per fold of phase 8 (250 epochs do not fit in one session ; protocol, rule of 05/12/2026) :
    nn-f<k>-p1  epochs 0..STOP_EPOCH-1, stopped after nnU-Net's checkpoint of epoch STOP_EPOCH ;
    nn-f<k>-p2  same account, output of p1 as kernel source, resume (--c) to the end, prediction ;
    smoke   fold 0, trainer SMOKE_TRAINER (5 epochs) : whole chain + duration of an epoch on a T4.
FULL_TRAINER stays None until the training length is fixed in the protocol (after the smoke job, before any full run) :
the launcher then refuses to build or push the full jobs.
Datasets : the two DoseRAD sets of kaggle_account. No starting weights.

DRY-RUN by default ; nothing is sent without --push --jobs <list>.
    python launch_nnunet.py                      # plan + notebooks (dry run)
    python launch_nnunet.py --jobs smoke --push
    python launch_nnunet.py --status | --fetch [--jobs ...]
Before any push : check_account(account), access to the DoseRAD sets. Token files are never read (la.kenv).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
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


ls = _load("launch_scratch", P8 / "scratch_mrlinac" / "launch_scratch.py")
lf, lo, la = ls.lf, ls.lo, ls.la

PLAN = HERE / "runs_plan_nnunet.csv"
BUILD = HERE / "_build_kernels"
OUTPUTS = HERE / "kaggle_outputs"                 # fetched outputs (git-ignored : DoseRAD, CC BY-NC 4.0)
CELL = HERE / "nnunet_mrlinac_kaggle.py"
NNUNET_VERSION = "2.8.1"                          # version installed with TotalSegmentator 2.18.0 (public-model run)
SMOKE_TRAINER = "nnUNetTrainer_5epochs"
FULL_TRAINER = "nnUNetTrainer_250epochs"          # chosen on 05/12/2026, before any result (protocol)
STOP_EPOCH = 150                                  # end of part 1 (nnU-Net saves checkpoint_latest every 50 epochs)
EPOCH_S = 181.5                                   # measured by the smoke job (T4, 05/12/2026)
FULL_HOURS = {1: round(STOP_EPOCH * EPOCH_S / 3600 + 0.1, 1), 2: round((250 - STOP_EPOCH) * EPOCH_S / 3600 + 0.1, 1)}
ACCOUNT = {"smoke": "kaggle_account", 0: "kaggle_account", 1: "kaggle_account", 2: "kaggle_account", 3: "kaggle_account", 4: "kaggle_account"}
FIELDS = ["job", "pli", "entraineur", "compte", "kernel_id", "heures_estimees", "statut", "date_push", "date_fin",
          "remarque"]
SMALL = r"^nnunet_out/|^log_(preprocess|train|predict)\.txt$"


def job_specs(p8_folds: dict) -> dict:
    cases = sorted(c for v in p8_folds.values() for c in v)
    j = {"smoke": {"fold": 0, "trainer": SMOKE_TRAINER, "hours": 0.7, "part": 0, "stop": 0,
                   "remarque": "pli 0, 5 epoques : chaine complete et duree d'une epoque"}}
    for k in range(5):
        for part in (1, 2):
            j[f"nn-f{k}-p{part}"] = {
                "fold": k, "trainer": FULL_TRAINER, "hours": FULL_HOURS[part], "part": part, "stop": STOP_EPOCH,
                "remarque": f"pli {k}, nnU-Net 3d_fullres depuis zero, mode all, " + (
                    f"epoques 0 a {STOP_EPOCH - 1}" if part == 1 else f"reprise a l'epoque {STOP_EPOCH}, poids finaux")}
    for s in j.values():
        s["held_out"] = p8_folds[s["fold"]]
        s["train"] = [c for c in cases if c not in set(s["held_out"])]
    return j


def kernel_id(account: str, job: str) -> str:
    return f"{account}/mrlinac-nnunet-{la.slug(job)}"


def plan(specs: dict) -> list[dict]:
    old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))} if PLAN.exists() else {}
    jobs = []
    for name, s in specs.items():
        o = old.get(name, {})
        acc = o.get("compte") or ACCOUNT["smoke" if name == "smoke" else s["fold"]]
        if acc not in la.ACCOUNTS:
            sys.exit(f"{name} : unknown account {acc!r}")
        j = {"job": name, "pli": str(s["fold"]), "entraineur": s["trainer"] or "NON FIXE", "compte": acc,
             "kernel_id": kernel_id(acc, name), "heures_estimees": s["hours"] if s["hours"] is not None else "",
             "statut": "a_lancer", "date_push": "", "date_fin": "", "remarque": s["remarque"]}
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


def build(job: dict, s: dict) -> Path:
    if not s["trainer"]:
        raise SystemExit(f"{job['job']} : training length not fixed (FULL_TRAINER) ; see PROTOCOLE_NNUNET.md")
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    c = CELL.read_text(encoding="utf-8")
    for name, val in (("NNUNET_VERSION", NNUNET_VERSION), ("FOLD", s["fold"]), ("TRAINER", s["trainer"]),
                      ("TRAIN", s["train"]), ("HELD_OUT", s["held_out"]), ("N_CASES", ls.N_CASES),
                      ("PART", s["part"]), ("STOP_EPOCH", s["stop"])):
        c = lf.setv(c, name, repr(val))
    ns: dict = {}
    for name in ("TRAIN", "HELD_OUT"):
        exec(re.search(rf"(?m)^{name} = .*$", c).group(0), ns)      # Python literal, not JSON
    assert ns["TRAIN"] == s["train"] and ns["HELD_OUT"] == s["held_out"]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ls.DATASETS, "competition_sources": [],
            "kernel_sources": [job["kernel_id"][:-1] + "1"] if s["part"] == 2 else []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def summary_of(job: dict) -> dict:
    p = OUTPUTS / job["kernel_id"].split("/", 1)[1] / "nnunet_out" / "nnunet_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def refuse_reason(j: dict, by: dict, allow_concurrent: bool) -> str:
    if j["statut"] != "a_lancer":
        return f"already pushed ({j['statut']})"
    if j["job"] != "smoke" and by["smoke"]["statut"] != "complete":
        return "the short trial (smoke) must be finished (status complete) before the other jobs"
    if j["job"].endswith("-p2"):
        p1 = by[j["job"][:-1] + "1"]
        r = summary_of(p1)
        if p1["statut"] != "complete" or r.get("status") != "part1_complete" or r.get("epochs_done") != STOP_EPOCH:
            return (f"part 1 must be finished and fetched (status {p1['statut']}, summary "
                    f"{r.get('status')}, {r.get('epochs_done')} epochs)")
        if p1["compte"] != j["compte"]:
            return "part 2 must be on the account of part 1 (private output)"
    busy = [o["job"] for o in by.values() if o["compte"] == j["compte"] and o["statut"] in ("pousse", "running", "queued")]
    if busy and not allow_concurrent:
        return f"{j['compte']} already has a job in progress {busy} (--allow-concurrent to override)"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--allow-concurrent", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    p8 = ls.check_folds()
    specs = job_specs(p8)
    jobs = plan(specs)
    by = {j["job"]: j for j in jobs}
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<8} {j['kernel_id']:<40} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch and not (st == "complete" and summary_of(j)):
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(OUTPUTS / j["kernel_id"].split("/", 1)[1]), SMALL], env=la.kenv(j["compte"]))
                    r = summary_of(j)
                    if r:
                        print(f"     {r.get('trainer')} : status {r.get('status')}, {r.get('epochs_done')} epochs, median "
                              f"epoch {r.get('epoch_s_median')} s, training {r.get('train_s')} s, "
                              f"{r.get('n_preds')} predictions, total {r.get('total_s')} s")
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | nnunetv2 {NNUNET_VERSION} | folds = phase 8 "
          f"({', '.join(str(len(v)) for v in p8.values())} held-out cases) | full trainer : "
          f"{FULL_TRAINER or 'NOT FIXED'}")
    for j in ([by[s] for s in sel] if sel else jobs):
        s = specs[j["job"]]
        print(f"  {j['job']:<8} {j['kernel_id']:<40} {j['entraineur']:<26} {j['heures_estimees'] or '?':>5} h  "
              f"status={j['statut']}")
        if not s["trainer"]:
            if a.push:
                print("     REFUSED : training length not fixed")
            continue
        d = build(j, s)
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
