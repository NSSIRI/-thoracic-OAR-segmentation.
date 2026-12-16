#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle launcher - external test of the optimised SegResNet on the 39 DoseRAD2026 thoracic MR-Linac MRIs.
DRY-RUN by default. One GPU job on kaggle_account (owner of the private dataset doserad2026-thorax-mr).

Weights : best.pt + run_meta.json of the baseline (seg6, phase 4) and of the optimised model (opt_ls, phase 6) are
downloaded from the private training notebooks and uploaded as private datasets, in disjoint
batches as the trainings finish (flat files <tag>_fold<k>__best.pt / __run_meta.json ; upload about 0.2 MB/s).
Code : src/ and configs/ of commit e3f1ee7 shipped in the notebook (the GitHub repository is private).

Analysis plan, fixed on 16/11/2026 before any external result of the optimised model :
  primary    patient-mean DSC over the 6 OAR, opt_ls against seg6, ensemble of the 5 folds of each, paired on the
             39 cases (silver-standard reference of phase 5) ;
  secondary  each OAR (Holm over 6), HD95, ensemble of folds 0 + 2 (members of the phase-5 evaluation), each fold
             alone, and the same without the 3 atypical anatomies (case names in atypical_cases.txt, not distributed) ;
  no choice of phase 6 depends on these cases ; the first run (fold 0 only, 16/11/2026) is a preview, not the result.

    python phase6_segresnet_opt/doserad/launch_doserad_opt.py                         # DRY-RUN : notebook + state
    python phase6_segresnet_opt/doserad/launch_doserad_opt.py --download-weights      # finished folds only
    python phase6_segresnet_opt/doserad/launch_doserad_opt.py --create-dataset <slug>
    python phase6_segresnet_opt/doserad/launch_doserad_opt.py [--attach a,b,c] --push
    python phase6_segresnet_opt/doserad/launch_doserad_opt.py --status | --fetch [--dest name]
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("lo", ROOT / "phase6_segresnet_opt/launch_opt.py")
lo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lo)
la = lo.la

OWNER = "kaggle_account"
MR_SLUG = "doserad2026-thorax-mr"
KERNEL = f"{OWNER}/seg6opt-doserad-infer"
BUILD = HERE / "_build_kernel"
DL = HERE / "_weights"
RESULTS = ROOT / "results" / "phase6_segresnet_opt"
# run name -> training notebook (owner/slug) ; outputs runs/<name>/{best.pt,run_meta.json}
RUNS = {
    "seg6_s42_fold0": "kaggle_account/abl18m-seg6-s42-f0", "seg6_s42_fold1": "kaggle_account/abl18m-seg6-s42-f1",
    "seg6_s42_fold2": "kaggle_account/abl18m-seg6-s42-f2", "seg6_s42_fold3": "kaggle_account/abl18m-seg6-s42-f3",
    "seg6_s42_fold4": "kaggle_account/abl18m-seg6-s42-f4",
    "opt_ls_s42_fold0": "kaggle_account/seg6opt-ls-f0", "opt_ls_s42_fold1": "kaggle_account/seg6opt-ls-f1",
    "opt_ls_s42_fold2": "kaggle_account/seg6opt-ls-f2", "opt_ls_s42_fold3": "kaggle_account/seg6opt-ls-f3",
    "opt_ls_s42_fold4": "abdelhalimnssiri/seg6opt-ls-f4",
}
# private weight datasets of kaggle_account (disjoint batches)
W_DATASETS = {
    "seg6-weights-base-opt": ["seg6_s42_fold0", "opt_ls_s42_fold0"],                       # 16/11, preview
    "seg6-weights-base-opt-b": ["seg6_s42_fold1", "seg6_s42_fold2", "seg6_s42_fold3", "seg6_s42_fold4",
                                "opt_ls_s42_fold1", "opt_ls_s42_fold2"],
    "seg6-weights-base-opt-c": ["opt_ls_s42_fold3", "opt_ls_s42_fold4"],
}
assert sorted(r for v in W_DATASETS.values() for r in v) == sorted(RUNS)


def ds_dir(slug: str) -> Path:
    return HERE / f"_dataset_{slug}"


def status(kernel: str) -> str:
    code, out = la.kaggle(kernel.split("/")[0], "kernels", "status", kernel)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return m.group(1).lower() if m else "inconnu"


def downloaded(name: str) -> Path | None:
    src = DL / f"_dl_{name}" / "runs" / name
    return src if (src / "best.pt").exists() and (src / "run_meta.json").exists() else None


def download_weights(parallel: bool = False):
    """One download per run ; with parallel=True all runs at once (each run writes its own files ; the retrieval
    script resumes partial files with HTTP Range)."""
    procs = []
    for name, kernel in RUNS.items():
        if downloaded(name):
            print(f"   {name} : already present")
            continue
        st = status(kernel)
        if st != "complete":
            print(f"   {name} : notebook {kernel} = {st}, skipped")
            continue
        cmd = [la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), kernel,
               str(DL / f"_dl_{name}"), rf"^runs/{name}/(best\.pt|run_meta\.json)$"]
        if parallel:
            procs.append((name, subprocess.Popen(cmd, env=la.kenv(kernel.split("/")[0]), stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT, text=True, errors="replace")))
        else:
            subprocess.run(cmd, env=la.kenv(kernel.split("/")[0]))
    for name, p in procs:
        out = p.communicate()[0]
        print(f"   {name} : code {p.returncode} | " + " / ".join(l.strip() for l in out.splitlines()
                                                                if "Bilan" in l or "echec" in l)[-300:], flush=True)


def assemble(slug: str) -> tuple[list, list]:
    """Flat dataset folder of one batch ; returns (runs present, runs missing)."""
    d = ds_dir(slug)
    d.mkdir(exist_ok=True)
    present, missing = [], []
    for name in W_DATASETS[slug]:
        src = downloaded(name)
        if not src:
            missing.append(name)
            continue
        for fn in ("best.pt", "run_meta.json"):
            dst = d / f"{name}__{fn}"
            if not dst.exists() or dst.stat().st_size != (src / fn).stat().st_size:
                shutil.copy2(src / fn, dst)
        present.append(name)
    meta = {"title": slug, "id": f"{OWNER}/{slug}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
            "description": "Private weights of the 6-OAR SegResNet (baseline seg6 and optimised opt_ls, seed 42), "
                           "one best.pt + run_meta.json per fold, for the external test on DoseRAD MR-Linac MRIs."}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return present, missing


def build(attach: list[str]) -> Path:
    BUILD.mkdir(exist_ok=True)
    full, arc = lo.code_archive()
    c0 = ("from pathlib import Path\nimport base64, gzip, hashlib, io, tarfile\n"
          "# project code : git archive of src/ and configs/ at the commit below (private GitHub repository : no cloning)\n"
          f"_COMMIT = {full!r}\n"
          f"_ARC = base64.b64decode({base64.b64encode(arc).decode('ascii')!r})\n"
          "_REPO = Path('/kaggle/working/mrgrt-seg')\n"
          "_REPO.mkdir(exist_ok=True)\n"
          "with tarfile.open(fileobj=io.BytesIO(gzip.decompress(_ARC))) as _t:\n"
          "    _t.extractall(_REPO, filter='data')\n"
          "(_REPO / 'SOURCE_COMMIT.txt').write_text(_COMMIT)\n"
          "print('project code : commit', _COMMIT, '|', len(_ARC), 'bytes, sha256', hashlib.sha256(_ARC).hexdigest())\n")
    env = {"DO_INPUT_ROOT": "/kaggle/input", "DO_OUT": "/kaggle/working/doserad_opt",
           "DO_REPO_DIR": "/kaggle/working/mrgrt-seg"}
    src = (HERE / "infer_doserad_opt_kaggle.py").read_text(encoding="utf-8")
    c1 = (la.TORCH_PIN + "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
          + f"exec(compile({src!r}, 'infer_doserad_opt_kaggle.py', 'exec'))\n")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in (c0, c1)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (BUILD / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": KERNEL, "title": KERNEL.split("/", 1)[1], "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/{MR_SLUG}"] + [f"{OWNER}/{s}" for s in attach], "competition_sources": [],
            "kernel_sources": []}
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return BUILD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-weights", action="store_true")
    ap.add_argument("--parallel", action="store_true", help="with --download-weights : all runs at once")
    ap.add_argument("--create-dataset", default=None, help="slug of one batch of W_DATASETS")
    ap.add_argument("--attach", default=",".join(W_DATASETS), help="weight datasets mounted by the notebook")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--dest", default="doserad_full5", help="results/phase6_segresnet_opt/<dest>")
    a = ap.parse_args()
    attach = [s for s in a.attach.split(",") if s]
    assert all(s in W_DATASETS for s in attach), attach
    if a.download_weights:
        download_weights(a.parallel)
    for slug in W_DATASETS:
        present, missing = assemble(slug)
        size = sum(f.stat().st_size for f in ds_dir(slug).glob("*__best.pt")) / 2**20
        print(f"   {slug:<26} {len(present)}/{len(W_DATASETS[slug])} runs, {size:4.0f} MB"
              + (f" | missing : {', '.join(missing)}" if missing else ""))
    d = build(attach)
    print(f"notebook : {d} | kernel {KERNEL} | mounted datasets : {', '.join(attach)}")
    if a.create_dataset:
        present, missing = assemble(a.create_dataset)
        assert not missing, f"missing weights for {a.create_dataset} : {missing}"
        la.check_account(OWNER)
        code, out = la.kaggle(OWNER, "datasets", "create", "-p", str(ds_dir(a.create_dataset)))
        print(f"  dataset {a.create_dataset} : code {code}\n  " + "\n  ".join(
            l for l in out.splitlines() if "%|" not in l and l.strip())[-1500:])
    if a.push:
        for slug in attach:
            _, missing = assemble(slug)
            assert not missing, f"{slug} incomplete : {missing}"
        la.check_account(OWNER)
        code, out = la.kaggle(OWNER, "kernels", "push", "-p", str(d))
        print("  " + out.replace("\n", "\n  "))
    if a.status or a.fetch:
        st = status(KERNEL)
        print("  status :", st)
        if a.fetch and st in ("complete", "error"):
            subprocess.run([la.PY_KAGGLE, str(ROOT / "phase2_kaggle_eval/17_recuperer_sorties.py"), KERNEL,
                            str(RESULTS / a.dest), r"^doserad_opt/"], env=la.kenv(OWNER))
    if not (a.download_weights or a.create_dataset or a.push or a.status or a.fetch):
        print("(DRY-RUN : nothing was sent)")


if __name__ == "__main__":
    main()
