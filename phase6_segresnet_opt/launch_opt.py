#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - phase 6 (optimised 6-OAR SegResNet). Reuses phase3_ablation/launch_ablation.py (authentication,
kaggle CLI) ; notebooks = [write opt_train.py] + [train_opt_kaggle.py] + [eval_ablation.py, one cell per run].

Protocol (fixed before any result, 14/11/2026)
  Baseline          : SegResNet 6 OAR of phase 4 (seg6, seed 42), 150 epochs, 18 796 167 parameters.
  Pilot (fold 0)    : 5 arms, same network, same seed, same number of epochs (EPOCHS_LONG) :
      l     baseline recipe, long schedule only (validation every 10 epochs, no early stopping) ;
      ls    l + class-balanced patch centres (background 2, each organ 1), batch Dice, no in-plane rot90 ;
      lsr   ls + grid 1.2 x 1.2 x 3.0 mm, patch 160 x 160 x 64 (same field of view as 128 x 128 x 64 at 1.5 mm),
            1 patch per volume instead of 2 (memory of the T4) ;
      lsa   ls + stronger augmentation (affine p 0.5 / scale 0.15, thick-slice simulation, blur, noise,
            intensity scale / shift) ;
      lsra  lsr + the same stronger augmentation.
  Criterion         : mean over the 23 patients of fold 0 of the patient-mean DSC over the 6 OAR (native grid,
                      eval_ablation.py, best.pt), as in phases 3-4.
  Decision rule     : a component (s, r, a) is kept if it raises the criterion by >= 0.005 against the arm without it ;
                      otherwise the simpler arm is kept. The retained arm is then trained on folds 1-4 (fold 0 reused).
  External test     : DoseRAD MR-Linac cases are NOT used for any choice ; only the final model is evaluated on them.

DRY-RUN by default:
    python phase6_segresnet_opt/launch_opt.py                         # plan + notebooks
    python phase6_segresnet_opt/launch_opt.py --jobs smoke --push     # push THESE jobs
    python phase6_segresnet_opt/launch_opt.py --status
    python phase6_segresnet_opt/launch_opt.py --fetch [--with-zip] [--jobs ...]
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import importlib.util
import json
import pprint
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("la", ROOT / "phase3_ablation/launch_ablation.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

PLAN = HERE / "runs_plan_opt.csv"
BUILD = HERE / "_build_kernels"
RESULTS = ROOT / "results" / "phase6_segresnet_opt"
CELL_TRAIN = HERE / "train_opt_kaggle.py"
OPT_TRAIN = HERE / "opt_train.py"
CELL_EVAL = ROOT / "phase3_ablation/eval_ablation.py"
REPO_COMMIT = "e3f1ee7"                          # pushed commit : src/ and configs/phase4 of the 6-OAR runs
LABELS_SLUG = "mrgrt-6oar-labels-d115"
ORGANS6 = "poumon_g,poumon_d,coeur,oesophage,moelle,aorte"
N_PATIENTS = 115
BASE_SPACING, BASE_PATCH = (1.5, 1.5, 3.0), (128, 128, 64)

# Settings fixed from the smoke test of 15/11/2026 (abdelhalimnssiri/seg6opt-smoke4), before any pilot result :
#   - one GPU : torch.nn.DataParallel on the 2 T4 was slower (1.43-1.51 s/iteration against 1.17-1.27 s on one GPU ;
#     validation 6.7-7.0 s/patient against 2.6-3.0 s) ;
#   - cudnn.benchmark off, as in the baseline (peak memory 14.3 GB with it, for 15 GB on a T4) ;
#   - 500 epochs (23 000 iterations, 3.3 x the baseline) : about 8 h per run, under the 10.3 h training deadline ;
#   - 1.2 mm arms : 2 volumes x 1 patch of 160 x 160 x 64 per iteration (4 such patches need about 22 GB) ; same
#     number of iterations and of volumes per iteration as the other arms, half the patches per iteration.
EPOCHS_LONG = 500                                # same for every arm
LONG = {"epochs": EPOCHS_LONG, "val_interval": 10, "patience": None, "cache_rate": 1.0, "data_parallel": False,
        "cudnn_benchmark": False}
S = {"sampler": "classes", "class_ratios": [2, 1, 1, 1, 1, 1, 1], "rot90": False, "batch_dice": True}
R = {"spacing": [1.2, 1.2, 3.0], "patch_size": [160, 160, 64], "num_samples": 1}
A = {"aug": "strong"}
ARMS = {
    "l": {**LONG},
    "ls": {**LONG, **S},
    "lsr": {**LONG, **S, **R},
    "lsa": {**LONG, **S, **A},
    "lsra": {**LONG, **S, **R, **A},
}
# arm -> estimated hours of a full run (smoke test : about 1.0-1.2 s/iteration for 4 patches of 128 x 128 x 64,
# validation 45-65 s at 1.5 mm ; estimates, to be replaced by the measured times of the pilot)
HOURS: dict = {"l": 8.0, "ls": 8.0, "lsa": 8.3, "lsr": 7.0, "lsra": 7.3}
# Pilot result (16/11/2026, fold 0, 23 patients, analyse/tables/P1-P4, verified by analyse/verify_metrics.py) :
#   criterion  base 0.8398 | l 0.8929 | ls 0.9008 | lsr 0.8959 | lsa 0.8999 | lsra 0.8962
#   ls - l = +0.0078 (kept) ; lsr - ls = -0.0049 and lsa - ls = -0.0009 (not kept)  ->  retained arm : ls.
# Measured duration of a run : 7.3 to 8.4 h of training + 6 to 8 min of evaluation.
FINAL_ARMS: list = ["ls"]                        # arm retained after the pilot (decision rule above)
# fold -> account ; fold 0 = pilot run ls-f0
FINAL_ACCOUNTS: dict = {1: "kaggle_account", 2: "kaggle_account", 3: "kaggle_account", 4: "abdelhalimnssiri"}
SMOKE = {"epochs": 4, "val_interval": 2, "patience": None, "cache_rate": 1.0, "save_every": 2}
FIELDS = ["job", "bloc", "bras", "pli", "graine", "epoques", "compte", "kernel_id", "heures_estimees", "statut",
          "date_push", "date_fin", "remarque"]


def variant(arm_name: str) -> str:
    return f"segresnet_6oar_opt_{arm_name}"


def plan() -> list[dict]:
    jobs = [{"job": "smoke", "bloc": "controle", "bras": "l+l1gpu+lsra", "pli": 0, "graine": 42, "epoques": 4,
             "compte": "abdelhalimnssiri", "heures_estimees": 0.5,
             "remarque": "24 training patients, 4 validation patients : time per iteration (1 and 2 GPU), memory, "
                         "full chain up to the evaluation"}]
    jobs.append({**jobs[0], "job": "smoke2", "compte": "kaggle_account",
                 "remarque": "same test on a 2nd account (the 1st stayed in the queue for more than 40 min)"})
    # smoke and smoke2 (14/11/2026) : failed in 20 s, NameError 'null' (JOBS list written as JSON) ; fixed in build()
    jobs.append({**jobs[0], "job": "smoke3", "remarque": "short test after fixing the launcher (JOBS in Python)"})
    # smoke3 (15/11/2026) : failed at cloning, the GitHub repository is no longer public ; code shipped in the notebook since then
    jobs.append({**jobs[0], "job": "smoke4", "remarque": "short test, code of the commit shipped (no cloning)"})
    pilot_acc = {"l": "kaggle_account", "ls": "kaggle_account", "lsr": "abdelhalimnssiri", "lsa": "kaggle_account", "lsra": "kaggle_account"}
    for a in ARMS:
        jobs.append({"job": f"{a}-f0", "bloc": "pilote", "bras": a, "pli": 0, "graine": 42, "epoques": EPOCHS_LONG,
                     "compte": pilot_acc[a], "heures_estimees": HOURS.get(a, 9.0), "remarque": "pilot fold 0"})
    for a in FINAL_ARMS:
        for k, acc in FINAL_ACCOUNTS.items():
            jobs.append({"job": f"{a}-f{k}", "bloc": "final", "bras": a, "pli": k, "graine": 42,
                         "epoques": EPOCHS_LONG, "compte": acc, "heures_estimees": HOURS.get(a, 9.0),
                         "remarque": "retained recipe, folds 1-4"})
    for j in jobs:
        j["kernel_id"] = f"{j['compte']}/seg6opt-{la.slug(j['job'])}"
        j.update(statut="a_lancer", date_push="", date_fin="")
    if PLAN.exists():
        old = {r["job"]: r for r in csv.DictReader(open(PLAN, encoding="utf-8"))}
        for j in jobs:
            o = old.get(j["job"])
            if o and o["statut"] != "a_lancer":
                for k in ("compte", "kernel_id", "statut", "date_push", "date_fin", "epoques", "heures_estimees"):
                    j[k] = o[k]
    return jobs


def save(jobs):
    with open(PLAN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)


def job_list(job) -> list[dict]:
    """Runs of one session (one per arm ; the smoke test chains three short runs)."""
    if job["job"].startswith("smoke"):
        sub = {"max_train": 24, "max_val": 4}
        return [
            {"arm": {**ARMS["l"], **SMOKE, "name": "smoke_l"}, "tag": "smoke_l_s42", **sub},
            {"arm": {**ARMS["l"], **SMOKE, "name": "smoke_l1gpu", "data_parallel": False}, "tag": "smoke_l1gpu_s42", **sub},
            {"arm": {**ARMS["lsra"], **SMOKE, "name": "smoke_lsra"}, "tag": "smoke_lsra_s42", **sub},
        ]
    return [{"arm": {**ARMS[job["bras"]], "name": job["bras"], "epochs": int(job["epoques"])},
             "tag": f"opt_{job['bras']}_s{job['graine']}"}]


def setv(code: str, name: str, value: str) -> str:
    return la.setv(code, name, value)


def eval_cell(run: dict, out_dir: str, max_patients=None) -> str:
    """phase3_ablation/eval_ablation.py, unchanged except the grid constants of the run and the variant filter."""
    src = CELL_EVAL.read_text(encoding="utf-8")
    arm = run["arm"]
    for old, new in [
        (f"SPACING = {BASE_SPACING!r}", f"SPACING = {tuple(float(v) for v in arm.get('spacing') or BASE_SPACING)!r}"),
        (f"PATCH = {BASE_PATCH!r}", f"PATCH = {tuple(int(v) for v in arm.get('patch_size') or BASE_PATCH)!r}"),
        ("ONLY_VARIANTS = None", f"ONLY_VARIANTS = [{run['variant']!r}]"),
    ]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    env = {"P3_RUNS_ROOT": "/kaggle/working/runs", "P2_OUT": out_dir, "P2_REPO_DIR": "/kaggle/working/mrgrt-seg",
           "P3_REPO_COMMIT": REPO_COMMIT, "P2_INPUT_ROOT": "/kaggle/working/mrgrt-seg/data6", "P3_ORGANS": ORGANS6,
           "P3_N_PATIENTS": str(N_PATIENTS)}
    if max_patients:
        env["P2_MAX_PATIENTS"] = str(max_patients)
    head = "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
    return head + f"exec(compile({src!r}, 'eval_ablation.py', 'exec'))\n"


def code_archive() -> tuple[str, bytes]:
    """(full commit hash, gzip of `git archive REPO_COMMIT src configs`). The GitHub repository became private in
    November 2026 (anonymous clone refused on Kaggle, 15/11/2026) : the committed code is shipped inside the private
    notebook instead of being cloned. Deterministic for a given commit."""
    full = subprocess.run(["git", "rev-parse", REPO_COMMIT], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    tar = subprocess.run(["git", "archive", "--format=tar", full, "src", "configs"], cwd=ROOT, capture_output=True,
                         check=True).stdout
    return full, gzip.compress(tar, mtime=0)


def build(job) -> Path:
    d = BUILD / job["job"]
    d.mkdir(parents=True, exist_ok=True)
    owner = job["compte"]
    runs = []
    for r in job_list(job):
        runs.append({**r, "fold": int(job["pli"]), "seed": int(job["graine"]), "variant": variant(r["arm"]["name"])})
    src = OPT_TRAIN.read_text(encoding="utf-8")
    full, arc = code_archive()
    c0 = ("from pathlib import Path\nimport base64, gzip, hashlib, io, tarfile\n"
          f"_SRC = {src!r}\n"
          "Path('/kaggle/working/opt_train.py').write_text(_SRC, encoding='utf-8')\n"
          "print('opt_train.py :', len(_SRC), 'characters, sha256', hashlib.sha256(_SRC.encode('utf-8')).hexdigest())\n"
          "# project code : git archive of src/ and configs/ at the commit below (private GitHub repository : no cloning)\n"
          f"_COMMIT = {full!r}\n"
          f"_ARC = base64.b64decode({base64.b64encode(arc).decode('ascii')!r})\n"
          "_REPO = Path('/kaggle/working/mrgrt-seg')\n"
          "_REPO.mkdir(exist_ok=True)\n"
          "with tarfile.open(fileobj=io.BytesIO(gzip.decompress(_ARC))) as _t:\n"
          "    _t.extractall(_REPO, filter='data')\n"
          "(_REPO / 'SOURCE_COMMIT.txt').write_text(_COMMIT)\n"
          "print('project code : commit', _COMMIT, '|', len(_ARC), 'bytes, sha256', hashlib.sha256(_ARC).hexdigest())\n"
          "print(sorted(str(f.relative_to(_REPO)) for f in _REPO.rglob('*') if f.is_file()))\n")
    c1 = CELL_TRAIN.read_text(encoding="utf-8")
    c1 = setv(c1, "REPO_COMMIT", repr(REPO_COMMIT))
    c1 = setv(c1, "KAGGLE_INPUT_DATASET", repr(la.DATASET_MOUNT))
    c1 = setv(c1, "LABELS_6OAR", repr(f"/kaggle/input/datasets/{owner}/{LABELS_SLUG}"))
    # Python literal, not JSON : null / true / false are not Python names (cause of the two failed smoke tests)
    c1, n = re.subn(r"(?ms)^JOBS = \[\n.*?^\]\n",
                    lambda _: "JOBS = " + pprint.pformat(runs, indent=1, width=110, sort_dicts=False) + "\n",
                    c1, count=1)
    assert n == 1
    ns: dict = {}
    exec(re.search(r"(?ms)^JOBS = .*?^(?=# ====)", c1).group(0), ns)      # the block must be valid Python
    assert ns["JOBS"] == runs
    smoke = job["job"].startswith("smoke")
    cells = [c0, c1]
    for r in runs:
        out = "/kaggle/working/ablation_eval" + (f"_{r['arm']['name']}" if smoke else "")
        cells.append(eval_cell(r, out, max_patients=r.get("max_val")))
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    sl = job["kernel_id"].split("/", 1)[1]
    meta = {"id": job["kernel_id"], "title": sl, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [la.DATASET_SLUG, f"{owner}/{LABELS_SLUG}"], "competition_sources": [],
            "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


SMALL = (r"^(ablation_eval[^/]*/(?!predictions)|runs/[^/]+\.(csv|json)$|runs/TIME_LIMIT$|"
         r"runs/[^/]+/(run_meta\.json|history\.npz|status\.json)$)")
ZIP = r"^ablation_eval[^/]*/predictions\.zip$"


def status_of(j) -> str:
    code, out = la.kaggle(j["compte"], "kernels", "status", j["kernel_id"])
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return m.group(1).lower() if m else "inconnu"


def fetch(j, with_zip=False):
    dest = RESULTS / j["compte"] / j["kernel_id"].split("/", 1)[1]
    for pat in [SMALL] + ([ZIP] if with_zip else []):
        subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), j["kernel_id"],
                        str(dest), pat], env=la.kenv(j["compte"]))
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--with-zip", action="store_true")
    args = ap.parse_args()
    jobs = plan()
    by = {j["job"]: j for j in jobs}
    sel = [s for s in args.jobs.split(",") if s]
    if any(s not in by for s in sel):
        sys.exit(f"unknown jobs : {[s for s in sel if s not in by]}")

    if args.status or args.fetch:
        for j in jobs:
            if j["statut"] == "a_lancer" or (sel and j["job"] not in sel):
                continue
            st = status_of(j)
            print(f"{j['job']:<10} {j['kernel_id']:<40} {st}", flush=True)
            if st in ("complete", "error", "cancel_acknowledged", "cancelled"):
                if not j["date_fin"]:
                    j["date_fin"] = time.strftime("%Y-%m-%d %H:%M")
                j["statut"] = st
                if args.fetch:
                    fetch(j, args.with_zip and st == "complete")
            elif st in ("running", "queued"):
                j["statut"] = st
        save(jobs)
        return

    if args.push and not sel:
        sys.exit("--push requires --jobs <list>")
    print(f"{len(jobs)} jobs | {'PUSH' if args.push else 'DRY-RUN'} | commit {REPO_COMMIT} | {EPOCHS_LONG} epochs")
    checked = set()
    for j in ([by[s] for s in sel] if sel else jobs):
        d = build(j)
        print(f"  [{j['bloc']:<8}] {j['job']:<10} {j['kernel_id']:<40} {float(j['heures_estimees']):5.2f} h  "
              f"status={j['statut']}")
        if not args.push or j["statut"] != "a_lancer":
            continue
        if j["compte"] not in checked:
            la.check_account(j["compte"])
            checked.add(j["compte"])
        code, out = la.kaggle(j["compte"], "kernels", "push", "-p", str(d))
        print("     " + out.replace("\n", "\n     "))
        j["statut"] = "pousse" if code == 0 and "error" not in out.lower() else "echec_push"
        j["date_push"] = time.strftime("%Y-%m-%d %H:%M")
    save(jobs)


if __name__ == "__main__":
    main()
