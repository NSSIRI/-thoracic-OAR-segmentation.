#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - phase 8, seed replicates (PROTOCOLE_GRAINES.md, fixed on 02/12/2026 before any run) :
the adapted model (phase8_mrlinac/launch_ft.py, arm FT_ARM) and the long from-scratch control (scratch_mrlinac, arm B2)
are trained again with training seeds 43 and 44. Nothing else changes : the cells are the existing ones
(ft_mrlinac_kaggle.py, scratch_mrlinac_kaggle.py, read only) in which only --seed, TAG and FOLDS are replaced.

DRY-RUN by default ; nothing is sent without --push --jobs <list>.
    python launch_graines.py                                  # budget + plan + notebooks (dry run)
    python launch_graines.py --check-access [--accounts a,b]  # read only
    python launch_graines.py --jobs smoke --push              # push THESE jobs
    python launch_graines.py --status | --fetch [--jobs ...]
Token files are never read : only their path is given to the CLI (la.kenv).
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


ls = _load("ls", P8 / "scratch_mrlinac" / "launch_scratch.py")     # read only : folds, budget, code cell, access checks
lf, lo, la = ls.lf, ls.lo, ls.la

SEEDS = [43, 44]                                  # fixed in PROTOCOLE_GRAINES.md ; seed 42 = existing runs, not repeated
PLAN = HERE / "runs_plan_graines.csv"
BUILD = HERE / "_build_kernels"
OUTPUTS = HERE / "kaggle_outputs"                 # git-ignored (DoseRAD, CC BY-NC 4.0)
WEIGHTS = [d for d in lf.DATASETS if "seg6-weights" in d]
ARMS = {
    "ft": {"cell": lf.CELL, "arm": lf.FT_ARM, "tag": "ft_ls_s{seed}", "datasets": lf.DATASETS, "epochs": 200,
           "summary": "ft_summary.json", "init": True, "label": "adapted model (200 epochs, lr 5e-5)"},
    "b2": {"cell": ls.CELL, "arm": ls.CTRL["b2"]["arm"], "tag": "scratch_b2_s{seed}", "datasets": ls.DATASETS, "epochs": 500,
           "summary": "scratch_summary.json", "init": False, "label": "long control (500 epochs, lr 1e-4, random weights)"},
}
SMOKE_ARM = {**lf.FT_ARM, "name": "ft_smoke", "epochs": 2}
FIELDS = ["job", "bras", "graine", "plis", "compte", "kernel_id", "heures_estimees", "statut", "date_push", "date_fin", "remarque"]
SMALL = (r"^(runs/[^/]+\.(csv|json)$|runs/[^/]+/(run_meta\.json|history\.npz|status\.json)$|(ft|scratch)_summary\.json$|"
         r"doserad_(ft|scratch)/)")


def job_specs(b: dict) -> dict:
    j = {"smoke": {"armkey": "ft", "seed": SEEDS[0], "folds": [0], "arm": SMOKE_ARM, "max_train": 6, "max_val": 2,
                   "hours": b["b2"]["smoke_h"], "account": "kaggle_account",
                   "remarque": "adapted arm, seed 43, fold 0, 6 cases, 2 epochs : complete pipeline + seed in run_meta.json"}}
    for seed in SEEDS:
        for key in ("ft", "b2"):
            for k in range(5):
                j[f"{key}-s{seed}-f{k}"] = {"armkey": key, "seed": seed, "folds": [k], "arm": ARMS[key]["arm"], "max_train": None,
                                            "max_val": None, "hours": b[key]["job_1fold_h"], "account": ls.FOLD_ACCOUNT[k],
                                            "remarque": f"{ARMS[key]['label']}, seed {seed}, fold {k}"}
    return j


def kernel_id(account: str, job: str) -> str:
    return f"{account}/mrlinac-seed-{la.slug(job)}"


def plan(specs: dict) -> list[dict]:
    old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))} if PLAN.exists() else {}
    jobs = []
    for name, s in specs.items():
        o = old.get(name, {})
        acc = o.get("compte") or s["account"]
        if acc not in la.ACCOUNTS:
            sys.exit(f"{name} : unknown account {acc!r}")
        j = {"job": name, "bras": s["armkey"], "graine": s["seed"], "plis": " ".join(map(str, s["folds"])), "compte": acc,
             "kernel_id": kernel_id(acc, name), "heures_estimees": s["hours"], "statut": "a_lancer", "date_push": "", "date_fin": "",
             "remarque": s["remarque"]}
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


def cell_for(s: dict) -> str:
    """Existing cell of the arm with --seed, TAG, FOLDS, ARM, MAX_TRAIN, MAX_VAL replaced ; everything else as is."""
    a = ARMS[s["armkey"]]
    tag = a["tag"].format(seed=s["seed"])
    c = a["cell"].read_text(encoding="utf-8")
    assert c.count('"--seed", 42,') == 1, a["cell"]
    c = c.replace('"--seed", 42,', f'"--seed", {int(s["seed"])},')
    for name, value in (("REPO_COMMIT", lo.REPO_COMMIT), ("FOLDS", s["folds"]), ("ARM", s["arm"]), ("TAG", tag),
                        ("MAX_TRAIN", s["max_train"]), ("MAX_VAL", s["max_val"])):
        c = lf.setv(c, name, repr(value))
    ns: dict = {}
    exec(re.search(r"(?m)^ARM = .*$", c).group(0), ns)
    assert ns["ARM"] == s["arm"]
    assert '"--seed", 42' not in c and f'"--seed", {s["seed"]},' in c and s["seed"] != 42
    assert ('"--init"' in c) == a["init"], "adapted arm : --init expected ; control : no --init"
    assert re.search(rf'(?m)^TAG = {re.escape(repr(tag))}$', c) and tag.rsplit("_s", 1)[0] in ("ft_ls", "scratch_b2")
    # the only lines that differ from the original cell are the assignments above and the training command
    orig = a["cell"].read_text(encoding="utf-8").splitlines()
    diff = [new for o, new in zip(orig, c.splitlines()) if o != new]
    assert len(orig) == len(c.splitlines()) and all(re.match(r"(REPO_COMMIT|FOLDS|ARM|TAG|MAX_TRAIN|MAX_VAL) = |\s+\"--seed\", ", l)
                                                    for l in diff), diff
    return c


SEED_FILTER = 'int(meta.get("train_seed", -1)) != 42'       # the inference script of phase 6 keeps checkpoints of seed 42 only


def code_cell_for(seed: int) -> str:
    """Code cell of launch_scratch (ft_train.py, inference script, code archive), where the inference script accepts the
    checkpoints of training seed `seed` instead of 42. Nothing else changes in it (checked)."""
    src = ls.INFER.read_text(encoding="utf-8")
    assert src.count(SEED_FILTER) == 1 and src.count("42") == src.count("seed 42") + 1, "seed filter not found or ambiguous"
    new = src.replace(SEED_FILTER, SEED_FILTER.replace("42", str(int(seed))))
    assert [a for a, b in zip(src.splitlines(), new.splitlines()) if a != b] == [l for l in src.splitlines() if SEED_FILTER in l]
    c0 = ls.code_cell()
    assert c0.count(repr(src)) == 1
    return c0.replace(repr(src), repr(new))


def build(job: dict, specs: dict) -> Path:
    s = specs[job["job"]]
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    cells = [code_cell_for(s["seed"]), cell_for(s)]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ARMS[s["armkey"]]["datasets"], "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def weights_access(account: str) -> tuple[bool, str]:
    """True if `account` can list the three sets of starting weights (read only)."""
    bad = []
    for ds in WEIGHTS:
        code, out = la.kaggle(account, "datasets", "files", ds)
        out = "\n".join(l for l in out.splitlines() if "Page Token" not in l)
        if code != 0 or "best.pt" not in out or re.search(r"\b40[34] Client Error|forbidden|not found|permission denied", out, re.I):
            bad.append(ds)
    return not bad, "; ".join(bad)


def access(account: str, armkey: str) -> tuple[bool, str]:
    ok, why = ls.data_access(account)
    if ok and ARMS[armkey]["init"]:
        ok, why = weights_access(account)
    return ok, why


def refuse_reason(j: dict, by: dict, allow_concurrent: bool) -> str:
    if j["statut"] != "a_lancer":
        return f"already pushed ({j['statut']})"
    if j["job"] != "smoke" and by["smoke"]["statut"] != "complete":
        return "the short trial (smoke) must be finished (status complete) before the folds"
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
    ap.add_argument("--check-access", action="store_true")
    ap.add_argument("--accounts", default="")
    a = ap.parse_args()
    p8 = ls.check_folds()                                           # folds recomputed == folds of phase 8
    assert {k: v for k, v in ARMS["ft"]["arm"].items()} == lf.FT_ARM and ARMS["b2"]["arm"] == ls.CTRL["b2"]["arm"]
    b = {"ft": ls.measured_budget(200), "b2": ls.measured_budget(500)}
    specs = job_specs(b)
    jobs = plan(specs)
    by = {j["job"]: j for j in jobs}
    existing = {r["kernel_id"] for p in (P8 / "runs_plan_ft.csv", ls.PLAN) for r in csv.DictReader(open(p, encoding="utf-8"))}
    assert not existing & {j["kernel_id"] for j in jobs}, "an existing notebook would be overwritten"
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if a.check_access:
        for acc in [x for x in a.accounts.split(",") if x] or sorted({j["compte"] for j in jobs}):
            ok_a = ls.account_ok(acc)
            ok_d, why_d = ls.data_access(acc) if ok_a else (False, "authentication not verified")
            ok_w, why_w = weights_access(acc) if ok_a else (False, "")
            print(f"   {acc:<14} authentication {'OK' if ok_a else 'FAILED'} | DoseRAD {'OK' if ok_d else 'NO : ' + why_d} | "
                  f"starting weights {'OK' if ok_w else 'NO : ' + why_w}")
        return

    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<12} {j['kernel_id']:<40} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch:
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(OUTPUTS / j["kernel_id"].split("/", 1)[1]), SMALL], env=la.kenv(j["compte"]))
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | commit {lo.REPO_COMMIT} | seeds {SEEDS} | folds = phase 8 "
          f"({', '.join(str(len(v)) for v in p8.values())} held-out cases)")
    for key in ("ft", "b2"):
        print(f"   {ARMS[key]['label']} : {b[key]['fold_s'] / 3600:.2f} h per fold ; one-fold job {b[key]['job_1fold_h']} h")
    for acc in sorted({j["compte"] for j in jobs}):
        print(f"   {acc:<14} {sum(float(j['heures_estimees']) for j in jobs if j['compte'] == acc):5.1f} h estimated "
              f"(weekly quota {la.QUOTA_H:.0f} h not verified)")
    print(f"   total {sum(float(j['heures_estimees']) for j in jobs):.1f} h GPU")
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j, specs)
        print(f"  {j['job']:<12} {j['kernel_id']:<40} fold {j['plis']} {float(j['heures_estimees']):4.1f} h  status={j['statut']}")
        if not a.push:
            continue
        why = refuse_reason(j, by, a.allow_concurrent)
        if why:
            print(f"     REFUSED : {why}")
            continue
        la.check_account(j["compte"])
        ok, why = access(j["compte"], j["bras"])
        if not ok:
            print(f"     REFUSED : {j['compte']} has no access to the necessary datasets ({why})")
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
