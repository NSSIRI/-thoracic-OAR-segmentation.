#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - summed photon dose per thoracic case of DoseRAD2026 (PROTOCOLE_DOSE_OAR.md). DRY-RUN by default.
CPU notebook with Internet, no GPU, no private dataset : the data come from the public Hugging Face repository.

    python phase8_mrlinac/dose_oar/launch_dose_sum.py             # DRY-RUN
    python phase8_mrlinac/dose_oar/launch_dose_sum.py --push
    python phase8_mrlinac/dose_oar/launch_dose_sum.py --status | --fetch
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
KERNEL = f"{OWNER}/doserad-dose-sum-thorax"
BUILD = HERE / "_build_kernel"
OUTPUTS = HERE / "kaggle_outputs"


def build():
    BUILD.mkdir(exist_ok=True)
    src = (HERE / "dose_sum_kaggle.py").read_text(encoding="utf-8")
    cell = f"exec(compile({src!r}, 'dose_sum_kaggle.py', 'exec'))\n"
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (BUILD / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": KERNEL, "title": KERNEL.split("/", 1)[1], "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return BUILD


def main():
    ap = argparse.ArgumentParser()
    for a in ("--push", "--status", "--fetch"):
        ap.add_argument(a, action="store_true")
    a = ap.parse_args()
    d = build()
    print(f"notebook {d}\n  kernel {KERNEL} (CPU, Internet, private)")
    if a.push:
        la.check_account(OWNER)                              # exits if the token is not the expected account
        code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
        print("  " + out.replace("\n", "\n  "))
    if a.status or a.fetch:
        code, out = la.kaggle(OWNER, "kernels", "status", KERNEL)
        st = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
        st = st.group(1).lower() if st else "unknown"
        print("  status :", st)
        if a.fetch and st in ("complete", "error"):
            subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), KERNEL,
                            str(OUTPUTS), r"^dose_oar/(sums/|dose_info\.csv|run_info\.json|errors\.log)"],
                           env=la.kenv(OWNER))
    if not (a.push or a.status or a.fetch):
        print("(DRY-RUN : nothing was sent)")


if __name__ == "__main__":
    main()
