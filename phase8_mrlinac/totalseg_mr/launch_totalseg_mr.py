#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - public TotalSegmentator MRI model on the 39 DoseRAD2026 MR-Linac MRIs (PROTOCOLE_TOTALSEG_MR.md).
DRY-RUN by default. Account kaggle_account (owner of the private MRI dataset). Inference only, about 1 h GPU estimated.

    python phase8_mrlinac/totalseg_mr/launch_totalseg_mr.py             # DRY-RUN
    python phase8_mrlinac/totalseg_mr/launch_totalseg_mr.py --push
    python phase8_mrlinac/totalseg_mr/launch_totalseg_mr.py --status | --fetch
Token files are never read here (la.kenv gives the path to the Kaggle CLI).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("la", ROOT / "phase3_ablation/launch_ablation.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

OWNER = "kaggle_account"
DATASET = f"{OWNER}/doserad2026-thorax-mr"
KERNEL = f"{OWNER}/doserad-totalseg-mr-public"
BUILD = HERE / "_build_kernel"
OUTPUTS = HERE / "kaggle_outputs"


def build():
    BUILD.mkdir(exist_ok=True)
    src = (HERE / "totalseg_mr_kaggle.py").read_text(encoding="utf-8")
    cell = ("import os\nos.environ['TS_INPUT_ROOT'] = '/kaggle/input'\nos.environ['TS_OUT'] = '/kaggle/working/totalseg_mr'\n"
            f"exec(compile({src!r}, 'totalseg_mr_kaggle.py', 'exec'))\n")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (BUILD / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": KERNEL, "title": KERNEL.split("/", 1)[1], "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return BUILD


def main():
    ap = argparse.ArgumentParser()
    for a in ("--push", "--status", "--fetch"):
        ap.add_argument(a, action="store_true")
    a = ap.parse_args()
    d = build()
    print(f"notebook {d}\n  kernel {KERNEL}\n  dataset {DATASET}")
    if a.push:
        la.check_account(OWNER)                              # exits if the token is not the expected account
        code, out = la.kaggle(OWNER, "datasets", "files", DATASET)
        n = len(re.findall(r"1THB\d{3}_mr\.nii", out))
        assert code == 0 and n >= 1, f"dataset {DATASET} inaccessible (code {code})"
        print(f"  dataset accessible ({n} MRI files on the first page)")
        code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
        print("  " + out.replace("\n", "\n  "))
    if a.status or a.fetch:
        code, out = la.kaggle(OWNER, "kernels", "status", KERNEL)
        st = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
        st = st.group(1).lower() if st else "unknown"
        print("  status :", st)
        if a.fetch and st in ("complete", "error"):
            subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), KERNEL,
                            str(OUTPUTS), r"^totalseg_mr/(preds/|volumes\.csv|run_info\.json|errors\.log)"],
                           env=la.kenv(OWNER))
    if not (a.push or a.status or a.fetch):
        print("(DRY-RUN : nothing was sent)")


if __name__ == "__main__":
    main()
