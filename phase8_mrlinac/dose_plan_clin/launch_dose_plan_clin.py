#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md ; copy of dose_plan_ptv/launch_dose_plan_ptv.py, jobs pilot and full
only, no dataset creation : the PTV masks are downloaded by the notebook). DRY-RUN by default. CPU notebooks with Internet, no GPU.

Jobs : pilot (the three first cases : check of the weights a and b on the target criterion only), full (39 cases).
Datasets : kaggle_account/doserad2026-thorax-label6 (reference) and the private contours dataset made by prepare_contours.py.
    python launch_dose_plan.py                          # dry run : builds the notebooks
    python launch_dose_plan.py --create-dataset         # uploads _contours_dataset as a PRIVATE dataset
    python launch_dose_plan.py --push --job pilot|full
    python launch_dose_plan.py --status | --fetch [--job ...]
Token files are never read here (la.kenv gives the path to the Kaggle CLI).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("la", ROOT / "phase3_ablation/launch_ablation.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

OWNER = "kaggle_account"
CONTOURS = f"{OWNER}/doserad2026-thorax-contours-plan"
DATASETS = [f"{OWNER}/doserad2026-thorax-label6", CONTOURS]
BUILD, OUTPUTS, SRC = HERE / "_build_kernel", HERE / "kaggle_outputs", HERE.parent / "dose_plan/_contours_dataset"
A_NORMAL, B_OAR = 0.05, 0.25            # values retained in experiment P ; NOT re-tuned here (protocol P2)
REFD = ROOT / "results/phase5_doserad/totalseg_ct/totalseg_ct/labels"
PICKS = ROOT / "paper/dlas_6oar_v4/figures/Fig_qualitative_MRLinac_cases_per_case_DoseRAD.json"   # the three cases of Fig. 2


def cases():
    c = sorted(p.name.split("_label6")[0] for p in REFD.glob("1THB*_label6.nii.gz"))
    assert len(c) == 39, len(c)
    return c


def build(job: str) -> Path:
    d = BUILD / job
    d.mkdir(parents=True, exist_ok=True)
    c = (HERE / "dose_plan_clin_kaggle.py").read_text(encoding="utf-8")
    picks = [x["case"] for x in json.loads((HERE.parent / "dose_plan/figures_cases_per_case.json").read_text(encoding="utf-8"))] \
        if job == "maps" else []           # P3 figures : the three cases of Fig. 10 (protocol P3, section 7)
    if job == "maps-best":                 # protocol P3, section 8 : the three best-aligned cases
        picks = list(json.loads((HERE / "figures/cas_mieux_alignes_per_case.json").read_text(encoding="utf-8")).values())
        assert len(picks) == 3 and set(picks) <= set(cases())
    if job == "maps2":                  # protocol, section 11 : replacement cases only (choisir_cas_figures.py)
        picks = [x["case"] for x in json.loads((HERE / "figures_cases_per_case.json").read_text(encoding="utf-8")) if x["replaced"]]
        assert picks and set(picks) <= set(cases())
    assert job != "maps" or (len(picks) == 3 and set(picks) <= set(cases())), picks
    for name, val in (("A_NORMAL", A_NORMAL), ("B_OAR", B_OAR), ("MAPS", picks),
                      ("CASES", cases()[:3] if job == "pilot" else picks)):
        c, n = re.subn(rf"(?m)^{name} = .*$", lambda _: f"{name} = {val!r}", c, count=1)
        assert n == 1, name
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    kid = f"{OWNER}/doserad-dose-plan-clin-{job}"
    meta = {"id": kid, "title": kid.split("/", 1)[1], "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def main():
    ap = argparse.ArgumentParser()
    for a in ("--push", "--status", "--fetch", "--create-dataset"):
        ap.add_argument(a, action="store_true")
    ap.add_argument("--job", default="", choices=["", "pilot", "full", "maps", "maps-best"])
    a = ap.parse_args()
    jobs = [a.job] if a.job else ["pilot", "full"]
    for j in jobs:
        print(f"notebook {build(j)} : {OWNER}/doserad-dose-plan-clin-{j} (CPU, Internet, private ; a = {A_NORMAL}, b = {B_OAR})")
    if a.create_dataset:
        sys.exit("no dataset to create for P3")
    if False:
        la.check_account(OWNER)
        meta = json.loads((SRC / "dataset-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == CONTOURS and len(list(SRC.glob("*.nii.gz"))) == 78
        code, out = la.kaggle(OWNER, "datasets", "create", "-p", str(SRC))        # private by default (no --public)
        print("  " + out.replace("\n", "\n  "))
    if a.push:
        if not a.job:
            sys.exit("--push requires --job pilot|full|maps")
        la.check_account(OWNER)
        code, out = la.kaggle(OWNER, "datasets", "files", CONTOURS)
        if code != 0 or "_adapted" not in out:
            sys.exit(f"REFUSED : contours dataset {CONTOURS} missing or unreadable")
        code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(BUILD / a.job))
        print("  " + out.replace("\n", "\n  "))
    if a.status or a.fetch:
        for j in jobs:
            kid = f"{OWNER}/doserad-dose-plan-clin-{j}"
            code, out = la.kaggle(OWNER, "kernels", "status", kid)
            st = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
            st = st.group(1).lower() if st else "unknown"
            print(f"  {j} : {st}")
            if a.fetch and st in ("complete", "error"):
                subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), kid,
                                str(OUTPUTS / j), r"^dose_plan_clin/"], env=la.kenv(OWNER))
    if not (a.push or a.status or a.fetch or a.create_dataset):
        print("(DRY-RUN : nothing was sent)")


if __name__ == "__main__":
    main()
