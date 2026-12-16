#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - phase 8, forgetting on D115 (protocol in oubli_kaggle.py). Model : phase8_mrlinac/launch_ft.py.
One job, account kaggle_account : owner of the private notebook kaggle_account/mrlinac-ft-ft5 (adapted weights, kernel source), of
kaggle_account/mrgrt-6oar-labels-d115 and kaggle_account/seg6-weights-base-opt[-b,-c] (start weights), and already used with
abdelhalimnssiri/mrgrt-oar-thorax-clean-v2 (D187 images) for kaggle_account/seg6opt-ls-f2.
Notebook = [code archive of the commit + eval_ablation.py, unchanged] + [oubli_kaggle.py]. DRY-RUN by default : the
notebook and kernel-metadata.json are written to _build_kernels/, nothing is sent ; no Kaggle call without --push,
--status or --fetch.

    python phase8_mrlinac/oubli_d115/launch_oubli.py                         # plan + notebook (dry run)
    python phase8_mrlinac/oubli_d115/launch_oubli.py --jobs oubli5 --push    # push (GPU quota : ask first)
    python phase8_mrlinac/oubli_d115/launch_oubli.py --status | --fetch [--with-zip]
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("lo", ROOT / "phase6_segresnet_opt/launch_opt.py")
lo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lo)
la = lo.la

OWNER = "kaggle_account"
FT_KERNEL = f"{OWNER}/mrlinac-ft-ft5"                       # phase 8 : runs/ft_ls_s42_fold<j>/best.pt
DATASETS = [la.DATASET_SLUG, f"{OWNER}/{lo.LABELS_SLUG}", f"{OWNER}/seg6-weights-base-opt",
            f"{OWNER}/seg6-weights-base-opt-b", f"{OWNER}/seg6-weights-base-opt-c"]
KERNELS = [FT_KERNEL]
PLAN = HERE / "runs_plan_oubli.csv"
BUILD = HERE / "_build_kernels"
DEST = HERE / "kaggle_output"                               # outputs fetched here (new folder, nothing overwritten)
CELL = HERE / "oubli_kaggle.py"
EVAL = ROOT / "phase3_ablation/eval_ablation.py"             # D115 evaluation of phase 6, embedded unchanged
FT5_LOCAL = ROOT / "results/phase8_mrlinac/mrlinac-ft-ft5/runs"   # local copy of the phase-8 run files (status.json)
# measured (phase 6, results/phase6_segresnet_opt/*/seg6opt-ls-f*/ablation_eval) : 4.1 to 5.9 min per run of 23
# patients (25.3 min for the 5 folds) ; installation 3.5 min, data6 1.3 min (log of kaggle_account/seg6opt-ls-f2)
JOBS = {"oubli5": {"folds": [0, 1, 2, 3, 4], "max_patients": None, "hours": 1.0,
                   "remarque": "5 folds x 2 models (start, adapted) x 23 patients ; 2 x 25.3 min measured + ~5 min"}}
FIELDS = ["job", "plis", "compte", "kernel_id", "heures_estimees", "statut", "date_push", "date_fin", "remarque"]


def plan() -> list[dict]:
    jobs = [{"job": k, "plis": " ".join(map(str, v["folds"])), "compte": OWNER,
             "kernel_id": f"{OWNER}/mrlinac-oubli-d115" if k == "oubli5" else f"{OWNER}/mrlinac-oubli-{la.slug(k)}",
             "heures_estimees": v["hours"], "statut": "a_lancer", "date_push": "", "date_fin": "",
             "remarque": v["remarque"]} for k, v in JOBS.items()]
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


def cells(job) -> tuple[str, str]:
    spec = JOBS[job["job"]]
    full, arc = lo.code_archive()
    ev = EVAL.read_text(encoding="utf-8")
    c0 = ("from pathlib import Path\nimport base64, gzip, hashlib, io, tarfile\n"
          f"_EVAL = {ev!r}\n"
          "Path('/kaggle/working/eval_ablation.py').write_text(_EVAL, encoding='utf-8')\n"
          "print('eval_ablation.py sha256', hashlib.sha256(_EVAL.encode('utf-8')).hexdigest())\n"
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
    c1 = setv(c1, "KAGGLE_INPUT_DATASET", repr(la.DATASET_MOUNT))
    c1 = setv(c1, "LABELS_6OAR", repr(f"/kaggle/input/datasets/{OWNER}/{lo.LABELS_SLUG}"))
    c1 = setv(c1, "ORGANS6", repr(lo.ORGANS6))
    c1 = setv(c1, "N_PATIENTS", repr(lo.N_PATIENTS))
    c1 = setv(c1, "FOLDS", repr(spec["folds"]))
    c1 = setv(c1, "MAX_PATIENTS", repr(spec["max_patients"]))
    exp = expected_best_val_dsc(spec["folds"])
    c1 = setv(c1, "EXPECTED_FT_BEST_VAL_DSC", repr(exp))
    ns: dict = {}
    exec(re.search(r"(?m)^FOLDS = .*$", c1).group(0), ns)        # Python literal, not JSON (lesson of phase 6)
    exec(re.search(r"(?m)^EXPECTED_FT_BEST_VAL_DSC = .*$", c1).group(0), ns)
    assert ns["FOLDS"] == spec["folds"] and ns["EXPECTED_FT_BEST_VAL_DSC"] == exp
    return c0, c1


def expected_best_val_dsc(folds) -> dict:
    """best_val_dsc of the local copies of the phase-8 status.json (version guard of the mrlinac-ft-ft5 output)."""
    out = {}
    for j in folds:
        st = json.loads((FT5_LOCAL / f"ft_ls_s42_fold{j}" / "status.json").read_text(encoding="utf-8"))
        assert st["status"] == "complete" and int(st["best_epoch"]) == int(st["epochs"]), (j, st)
        out[int(j)] = float(st["best_val_dsc"])
    return out


def build(job) -> Path:
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells(job)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": job["kernel_id"], "title": job["kernel_id"].split("/", 1)[1], "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": KERNELS}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


SMALL = r"^(metrics_long_oubli\.csv$|run_info\.json$|oubli_eval/(?!predictions)|runs_oubli/[^/]+/run_meta\.json$)"
ZIP = r"^oubli_eval/predictions\.zip$"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--with-zip", action="store_true")
    a = ap.parse_args(argv)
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
                    dest = DEST / j["kernel_id"].split("/", 1)[1]
                    for pat in [SMALL] + ([ZIP] if a.with_zip and st == "complete" else []):
                        subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"),
                                        j["kernel_id"], str(dest), pat], env=la.kenv(OWNER))
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return
    if a.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} job | {'PUSH' if a.push else 'DRY-RUN (nothing is sent)'} | commit {lo.REPO_COMMIT} | account {OWNER}")
    print(f"   kernel_sources {KERNELS}\n   dataset_sources {DATASETS}")
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j)
        nb = (d / "notebook.ipynb").read_bytes()
        print(f"  {j['job']:<8} {j['kernel_id']:<32} folds {j['plis']:<10} {float(j['heures_estimees']):4.1f} h  "
              f"status={j['statut']}  notebook {len(nb) / 1e6:.2f} MB sha256 {hashlib.sha256(nb).hexdigest()[:12]}")
        if a.push and j["statut"] == "a_lancer":
            la.check_account(OWNER)
            code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
            print("     " + out.replace("\n", "\n     "))
            j["statut"] = "pousse" if code == 0 and "error" not in out.lower() else "echec_push"
            j["date_push"] = time.strftime("%Y-%m-%d %H:%M")
    save(jobs)


if __name__ == "__main__":
    main()
