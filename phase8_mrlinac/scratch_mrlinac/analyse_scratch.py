# -*- coding: utf-8 -*-
"""Local analysis of the control arm trained from scratch (PROTOCOLE_SCRATCH.md, fixed on 28/11/2026 before any
result). Reuses, without rewriting them : phase8_mrlinac/analyse_ft.py (merge_zips, pairs_rows), the evaluation of
phase 6 through eval_scratch.py (= eval_ft.py with another output folder) and the statistics of
phase6_segresnet_opt/doserad/stats_doserad_opt.py (paired_row, holm, ATYP, ORG) imported by analyse_ft.

  1. fetched outputs (launch_scratch.py --fetch -> kaggle_outputs/<notebook>/) : one complete run per fold, checked
     (random start : init_checkpoint None ; arm = SCRATCH_ARM ; 500 epochs ; seed 42 ; held-out cases = phase 8) ;
     a missing fold -> no primary analysis (exit code 2) ;
  2. the 5 predictions.zip merged (analyse_ft.merge_zips) and evaluated -> tables/scratch_per_case_metrics_long.csv ;
  3. four predictions per case : "from scratch" + the three of phase 8 (tables/ft5_three_predictions_long.csv) ;
     checks : 39 cases, 6 OAR, same cases and same folds (mr_fold) as the phase-8 long table ;
  4. primary : patient-mean DSC over the 6 OAR, "adapted (phase 8) - from scratch", 39 cases (mean paired difference,
     bootstrap 95 % CI, Wilcoxon) ; secondary : per OAR DSC and HD95 (Holm), Surface-DSC 2 mm per OAR (Holm),
     "from scratch - not adapted, same start", without the 3 atypical anatomies, per fold.
Outputs : aggregated tables in <out>/tables/ (scratch_paired.csv, scratch_descriptive.csv, scratch_patient_mean.csv) ;
per-case tables only in files whose name contains "per_case" (DoseRAD2026, CC BY-NC 4.0 ; git-ignored).

    .venv\\Scripts\\python.exe phase8_mrlinac/scratch_mrlinac/analyse_scratch.py <kaggle_outputs dir> [n_proc]
        [--out DIR] [--metrics <scratch metrics_long csv, skips the evaluation>]
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True                  # no __pycache__ written next to the read-only modules loaded below
HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


af = _load("analyse_ft", P8 / "analyse_ft.py")        # phase-8 analysis (read only) ; imports stats_doserad_opt as s6
s6 = af.s6
ls = _load("launch_scratch", HERE / "launch_scratch.py")
ORG, ATYP = s6.ORG, s6.ATYP
LAB = {**af.LAB, "scratch": "from scratch"}
P8_LONG = P8 / "tables" / "ft5_three_predictions_long.csv"
N_PARAMS = 18_796_167
ARM_KEY = "b1"                                        # set by main() from --arm (b1 = primary, b2 = sensitivity)


def ctrl():
    return ls.CTRL[ARM_KEY]


def find_folds(outputs: Path, p8_folds: dict) -> tuple[dict, list]:
    """fold -> notebook output dir holding the complete, checked run of that fold (arm ARM_KEY) ; plus the notes."""
    found, notes = {}, []
    TAG, ARM, EPOCHS = ctrl()["tag"], ctrl()["arm"], ctrl()["epochs"]
    for sp in sorted(outputs.glob("*/scratch_summary.json")):
        nb = sp.parent
        for r in json.loads(sp.read_text(encoding="utf-8")):
            k = int(r["fold"])
            rd = nb / "runs" / f"{TAG}_fold{k}"
            meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8")) if (rd / "run_meta.json").exists() else {}
            arm = meta.get("arm") or {}
            if arm.get("name") != ARM["name"]:
                notes.append(f"{nb.name} fold {k} : arm {arm.get('name')} (short trial or other) ignored")
                continue
            if r.get("status") != "complete" or r.get("infer_code") != 0:
                notes.append(f"{nb.name} fold {k} : status {r.get('status')}, inference {r.get('infer_code')} : ignored")
                continue
            errors = []
            if meta.get("init_checkpoint") is not None:
                errors.append(f"init_checkpoint {meta.get('init_checkpoint')}")
            bad = [key for key in ARM if arm.get(key) != ARM[key]]
            if bad:
                errors.append(f"different arm options {bad}")
            if meta.get("epochs") != EPOCHS or int(meta.get("train_seed", -1)) != 42 or meta.get("n_params") != N_PARAMS:
                errors.append(f"epochs {meta.get('epochs')}, seed {meta.get('train_seed')}, parameters {meta.get('n_params')}")
            if sorted(meta.get("val_patients", [])) != p8_folds[k] or sorted(r.get("held_out", [])) != p8_folds[k]:
                errors.append("held-out cases different from phase 8")
            if meta.get("n_train") != ls.N_CASES - len(p8_folds[k]):
                errors.append(f"n_train {meta.get('n_train')}")
            hist = rd / "history.npz"
            if not hist.exists() or len(np.load(hist)["train_loss"]) != EPOCHS:
                errors.append("history.npz missing or incomplete")
            zp = nb / "doserad_scratch" / f"fold{k}" / "predictions.zip"
            if not zp.exists():
                errors.append("predictions.zip missing")
            if errors:
                raise SystemExit(f"{nb.name} fold {k} : " + " ; ".join(errors))
            if k in found:
                raise SystemExit(f"fold {k} complete in two notebooks : {found[k].name} and {nb.name}")
            found[k] = nb
    return found, notes


def sdsc_rows(d, a, b, member, subset):
    """Surface-DSC 2 mm per OAR, B - A (median of the paired differences), Holm over the 6 OAR : same functions and
    same layout as analyse_ft.pairs_rows (which covers the patient-mean DSC, DSC and HD95)."""
    s6.BASE, s6.OPT = a, b
    rows = [s6.paired_row(d[(d.model == b) & (d.organ == o)].set_index("case")["sdsc_2mm"],
                          d[(d.model == a) & (d.organ == o)].set_index("case")["sdsc_2mm"],
                          f"Surface-DSC 2 mm {o}", member, subset, np.median, True) for o in ORG]
    for r, ph in zip(rows, s6.holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = float(ph)
    for r in rows:
        r["A"], r["B"], r["A_value"], r["B_value"] = a, b, r.pop(a), r.pop(b)
    return rows


def evaluate(found: dict, out: Path, nproc: str) -> Path:
    stage = out / "_merge"                                # git-ignored working copy (per-case predictions)
    for k, nb in found.items():
        dst = stage / "doserad_ft" / f"fold{k}"           # layout read by analyse_ft.merge_zips
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nb / "doserad_scratch" / f"fold{k}" / "predictions.zip", dst / "predictions.zip")
    zp = af.merge_zips(stage)
    r = subprocess.run([sys.executable, str(HERE / "eval_scratch.py"), str(zp), f"scratch_{ARM_KEY}_per_case", nproc],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "SCRATCH_EVAL_HOME": str(out), "PYTHONUTF8": "1"})
    if r.returncode:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    return out / "tables" / f"scratch_{ARM_KEY}_per_case_metrics_long.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", help="kaggle_outputs directory (one sub-folder per fetched notebook)")
    ap.add_argument("nproc", nargs="?", default="4")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--metrics", default=None, help="scratch metrics_long csv already computed (skips the evaluation)")
    ap.add_argument("--p8-long", default=str(P8_LONG))
    ap.add_argument("--arm", choices=["b1", "b2"], required=True, help="b1 = primary, b2 = sensitivity analysis")
    a = ap.parse_args()
    global ARM_KEY
    ARM_KEY = a.arm
    out = Path(a.out).resolve() / a.arm
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)

    p8_folds = ls.check_folds()                           # recomputed folds == phase-8 folds (assert)
    p8 = pd.read_csv(a.p8_long)
    fold_of = p8.drop_duplicates("case").set_index("case").mr_fold.astype(int).to_dict()
    assert {k: sorted(c for c, f in fold_of.items() if f == k) for k in range(5)} == p8_folds, "mr_fold != phase 8 folds"

    found, notes = find_folds(Path(a.outputs).resolve(), p8_folds)
    for n in notes:
        print("   " + n)
    missing = sorted(set(range(5)) - set(found))
    if missing:
        print(f"MISSING FOLDS {missing} : no primary analysis (protocol).")
        sys.exit(2)
    print("folds : " + ", ".join(f"{k} <- {found[k].name}" for k in sorted(found)))

    mpath = Path(a.metrics) if a.metrics else evaluate(found, out, a.nproc)
    m = pd.read_csv(mpath)
    sc = m[(m.model == ctrl()["tag"].rsplit("_s", 1)[0]) & (m.member == "ensall")].assign(model=LAB["scratch"])
    assert len(sc) == ls.N_CASES * len(ORG) and sc.case.nunique() == ls.N_CASES, (len(sc), sc.case.nunique())
    assert (sc.groupby("case").organ.apply(lambda s: sorted(s) == sorted(ORG))).all(), "6 OAR per case expected"
    assert set(sc.case) == set(fold_of) == set(p8.case), "cases different from the phase-8 long table"
    sc = sc.assign(mr_fold=sc.case.map(fold_of))
    for model, g in p8.groupby("model"):
        assert len(g) == ls.N_CASES * len(ORG), (model, len(g))
    d = pd.concat([p8, sc[p8.columns]], ignore_index=True)
    d.to_csv(tab / "scratch_four_predictions_long_per_case.csv", index=False)

    rows = []
    for a_, b_ in ((LAB["scratch"], LAB["ft"]), (LAB["same"], LAB["scratch"])):
        for subset, keep in (("all", sorted(fold_of)), ("without atypical", [c for c in sorted(fold_of) if c not in ATYP])):
            x = d[d.model.isin([a_, b_]) & d.case.isin(keep)]
            rows += af.pairs_rows(x, a_, b_, "cv5", subset) + sdsc_rows(x, a_, b_, "cv5", subset)
        for k in range(5):
            x = d[d.model.isin([a_, b_]) & (d.mr_fold == k)]
            rows += af.pairs_rows(x, a_, b_, f"mr_fold{k}", "all")
    res = pd.DataFrame(rows)
    res.insert(0, "role", "secondary")
    prim = (res.A == LAB["scratch"]) & (res.B == LAB["ft"]) & (res.member == "cv5") & (res.subset == "all") \
        & (res.scope == "patient-mean DSC (6 OAR)")
    assert prim.sum() == 1
    res.loc[prim, "role"] = "primary"
    res.to_csv(tab / "scratch_paired.csv", index=False)
    desc = (d.groupby(["model", "organ"]).agg(dsc_median=("dsc", "median"), hd95_median=("hd95_mm", "median"),
                                              sdsc_median=("sdsc_2mm", "median"), recall_median=("recall", "median"),
                                              precision_median=("precision", "median")).reset_index())
    desc.to_csv(tab / "scratch_descriptive.csv", index=False)
    pm = d.groupby(["model", "case"]).dsc.mean().groupby("model").agg(["mean", "median", "count"]).reset_index()
    pm.to_csv(tab / "scratch_patient_mean.csv", index=False)

    pd.set_option("display.width", 230)
    print(pm.round(4).to_string(index=False))
    p = res[(res.member == "cv5") & (res.scope == "patient-mean DSC (6 OAR)")]
    print(p[["role", "A", "B", "subset", "n", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon",
             "n_better", "n_worse"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
