#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - silver-standard 6-OAR reference (TotalSegmentator CT) for the DoseRAD2026 thoracic MR-Linac MRIs.
DRY-RUN by default. Job ~1 h GPU estimated, to be confirmed.

    python phase5_doserad/prepare_ct_dataset.py kaggle_account      # local NIfTI conversion (done)
    python phase5_doserad/launch_totalseg_ct.py             # DRY-RUN
    python phase5_doserad/launch_totalseg_ct.py --create-dataset
    python phase5_doserad/launch_totalseg_ct.py --push
    python phase5_doserad/launch_totalseg_ct.py --status | --fetch
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("la", ROOT / "phase3_ablation/launch_ablation.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

OWNER = "kaggle_account"
SLUG = "doserad2026-thorax-ct"
KERNEL = f"{OWNER}/abl18m-doserad-totalseg-ct"
BUILD = HERE / "_build_kernel_ct"
DATASET_DIR = HERE / f"_dataset_ct_{OWNER}"
RESULTS = ROOT / "results" / "phase5_doserad" / "totalseg_ct"


def build():
    BUILD.mkdir(exist_ok=True)
    src = (HERE / "totalseg_ct_kaggle.py").read_text(encoding="utf-8")
    cell = ("import os\nos.environ['TS_INPUT_ROOT'] = '/kaggle/input'\nos.environ['TS_OUT'] = '/kaggle/working/totalseg_ct'\n"
            f"exec(compile({src!r}, 'totalseg_ct_kaggle.py', 'exec'))\n")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (BUILD / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": KERNEL, "title": KERNEL.split("/", 1)[1], "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/{SLUG}"], "competition_sources": [], "kernel_sources": []}
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return BUILD


def main():
    ap = argparse.ArgumentParser()
    for a in ("--create-dataset", "--push", "--status", "--fetch"):
        ap.add_argument(a, action="store_true")
    a = ap.parse_args()
    d = build()
    print(f"notebook {d}\n  kernel {KERNEL}\n  dataset {OWNER}/{SLUG} ({DATASET_DIR})")
    if a.create_dataset:
        n = len(list(DATASET_DIR.glob("1THB*_ct.nii.gz")))
        assert n == 39, f"{n} CT scans (39 expected)"
        la.check_account(OWNER)
        code, out = la.kaggle(OWNER, "datasets", "create", "-p", str(DATASET_DIR))
        print(f"  dataset : code {code}\n  " + out.replace("\n", "\n  ")[-600:])
    if a.push:
        la.check_account(OWNER)
        code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
        print("  " + out.replace("\n", "\n  "))
    if a.status or a.fetch:
        code, out = la.kaggle(OWNER, "kernels", "status", KERNEL)
        st = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
        st = st.group(1).lower() if st else "unknown"
        print("  status:", st)
        if a.fetch and st == "complete":
            subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), KERNEL,
                            str(RESULTS), r"^totalseg_ct/(labels/|volumes\.csv|run_info\.json|errors\.log)"],
                           env=la.kenv(OWNER))
    if not (a.create_dataset or a.push or a.status or a.fetch):
        print("(DRY-RUN: nothing was sent)")


if __name__ == "__main__":
    main()
