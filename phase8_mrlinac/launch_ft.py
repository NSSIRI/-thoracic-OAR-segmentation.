#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - phase 8 : adaptation of the converged SegResNet to MR-Linac images (protocol in ft_mrlinac_kaggle.py).
All jobs on kaggle_account, owner of the private datasets : doserad2026-thorax-mr (MRI), doserad2026-thorax-label6 (silver
reference) and seg6-weights-base-opt[-b,-c] (phase-6 checkpoints). Notebook = [code archive + ft_train.py + inference
script of phase 6] + [ft_mrlinac_kaggle.py]. DRY-RUN by default.

    python phase8_mrlinac/launch_ft.py                          # plan + notebooks
    python phase8_mrlinac/launch_ft.py --jobs smoke --push      # push THESE jobs
    python phase8_mrlinac/launch_ft.py --status | --fetch [--jobs ...]
"""
from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_spec = importlib.util.spec_from_file_location("lo", ROOT / "phase6_segresnet_opt/launch_opt.py")
lo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lo)
la = lo.la

OWNER = "kaggle_account"
DATASETS = [f"{OWNER}/doserad2026-thorax-mr", f"{OWNER}/doserad2026-thorax-label6", f"{OWNER}/seg6-weights-base-opt",
            f"{OWNER}/seg6-weights-base-opt-b", f"{OWNER}/seg6-weights-base-opt-c"]
PLAN = HERE / "runs_plan_ft.csv"
BUILD = HERE / "_build_kernels"
RESULTS = ROOT / "results" / "phase8_mrlinac"
CELL = HERE / "ft_mrlinac_kaggle.py"
FT = HERE / "ft_train.py"
INFER = ROOT / "phase6_segresnet_opt/doserad/infer_doserad_opt_kaggle.py"
# fine-tuning arm : arm ls of phase 6 + learning rate 5e-5, 200 epochs, a single validation at the last epoch
FT_ARM = {**lo.ARMS["ls"], "name": "ft", "epochs": 200, "val_interval": 1000, "lr": 5e-5, "warmup_epochs": 0,
          "save_every": 10}
SMOKE_ARM = {**FT_ARM, "name": "ft_smoke", "epochs": 2}
JOBS = {
    "smoke": {"folds": [0], "arm": SMOKE_ARM, "max_train": 6, "max_val": 2, "hours": 0.3,
              "remarque": "fold 0, 6 training cases, 2 epochs : full chain up to the inference"},
    "ft5": {"folds": [0, 1, 2, 3, 4], "arm": FT_ARM, "max_train": None, "max_val": None, "hours": 6.5,
            "remarque": "5 folds one after the other ; estimate : 3 200 iterations x 1.2 s + inference, per fold"},
}
FIELDS = ["job", "plis", "compte", "kernel_id", "heures_estimees", "statut", "date_push", "date_fin", "remarque"]


def plan() -> list[dict]:
    jobs = [{"job": k, "plis": " ".join(map(str, v["folds"])), "compte": OWNER,
             "kernel_id": f"{OWNER}/mrlinac-ft-{la.slug(k)}", "heures_estimees": v["hours"], "statut": "a_lancer",
             "date_push": "", "date_fin": "", "remarque": v["remarque"]} for k, v in JOBS.items()]
    if PLAN.exists():
        old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))}
        for j in jobs:
            o = old.get(j["job"])
            if o and o["statut"] != "a_lancer":
                for key in ("statut", "date_push", "date_fin"):
                    j[key] = o[key]
    return jobs


def save(jobs):
    with open(PLAN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)


def setv(code: str, name: str, value: str) -> str:
    code, n = re.subn(rf"(?m)^{name} = .*$", lambda _: f"{name} = {value}", code, count=1)
    assert n == 1, name
    return code


def build(job) -> Path:
    spec = JOBS[job["job"]]
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    full, arc = lo.code_archive()
    ft_src, infer_src = FT.read_text(encoding="utf-8"), INFER.read_text(encoding="utf-8")
    c0 = ("from pathlib import Path\nimport base64, gzip, hashlib, io, tarfile\n"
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
    c1 = CELL.read_text(encoding="utf-8")
    c1 = setv(c1, "REPO_COMMIT", repr(lo.REPO_COMMIT))
    c1 = setv(c1, "FOLDS", repr(spec["folds"]))
    c1 = setv(c1, "ARM", repr(spec["arm"]))
    c1 = setv(c1, "MAX_TRAIN", repr(spec["max_train"]))
    c1 = setv(c1, "MAX_VAL", repr(spec["max_val"]))
    ns: dict = {}
    exec(re.search(r"(?m)^ARM = .*$", c1).group(0), ns)        # Python literal, not JSON (lesson of phase 6)
    assert ns["ARM"] == spec["arm"]
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in (c0, c1)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


SMALL = r"^(runs/[^/]+\.(csv|json)$|runs/[^/]+/(run_meta\.json|history\.npz|status\.json)$|ft_summary\.json$|doserad_ft/)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    jobs = plan()
    by = {j["job"]: j for j in jobs}
    sel = [s for s in a.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")
    if a.status or a.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = lo.status_of(j)
            print(f"{j['job']:<8} {j['kernel_id']:<36} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                j["statut"], j["date_fin"] = st, j["date_fin"] or time.strftime("%Y-%m-%d %H:%M")
                if a.fetch:
                    subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                                    str(RESULTS / j["kernel_id"].split("/", 1)[1]), SMALL], env=la.kenv(OWNER))
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return
    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if a.push else 'DRY-RUN'} | commit {lo.REPO_COMMIT} | account {OWNER}")
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j)
        print(f"  {j['job']:<8} {j['kernel_id']:<36} folds {j['plis']:<10} {float(j['heures_estimees']):4.1f} h  status={j['statut']}")
        if a.push and j["statut"] == "a_lancer":
            la.check_account(OWNER)
            code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
            print("     " + out.replace("\n", "\n     "))
            j["statut"] = "pousse" if code == 0 and "error" not in out.lower() else "echec_push"
            j["date_push"] = time.strftime("%Y-%m-%d %H:%M")
    save(jobs)


if __name__ == "__main__":
    main()
