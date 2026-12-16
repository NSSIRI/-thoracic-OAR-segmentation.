# -*- coding: utf-8 -*-
"""Seed replicates of the adapted model and of the long from-scratch control (PROTOCOLE_GRAINES.md). Written on
02/12/2026 while the runs were in progress, before any of their outputs was fetched or read.

Seed 42 : existing tables (phase 8 and scratch_mrlinac/b2), not recomputed. Seeds 43 and 44 : fetched notebooks
(launch_graines.py --fetch), one checked run per fold, evaluated with the phase-6 code through scratch_mrlinac/eval_scratch.py
(unchanged). Indicator : patient-mean DSC over the six OAR, 39 cases.
Outputs (aggregates) : tables/G_seeds_summary.json, tables/G_seeds_per_arm.csv ; per-case tables are git-ignored.

    .venv\\Scripts\\python.exe phase8_mrlinac/graines_mrlinac/analyse_graines.py [n_proc]
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent
sys.path.insert(0, str(HERE))
import launch_graines as lg  # noqa: E402

ls, lf = lg.ls, lg.lf
asc = ls._load("analyse_scratch", P8 / "scratch_mrlinac" / "analyse_scratch.py")
af, s6 = asc.af, asc.s6
ORG = s6.ORG
OUT = HERE / "kaggle_outputs"
TAB = HERE / "tables"
S42 = {"ft": (P8 / "tables" / "ft5_three_predictions_long.csv", af.LAB["ft"]),
       "b2": (P8 / "scratch_mrlinac" / "b2" / "tables" / "scratch_four_predictions_long_per_case.csv", "from scratch")}
SRC_DIR = {"ft": "doserad_ft", "b2": "doserad_scratch"}
N_PARAMS = 18_796_167


def checked_run(key: str, seed: int, k: int, p8_folds: dict) -> Path:
    a = lg.ARMS[key]
    nb = OUT / f"mrlinac-seed-{key}-s{seed}-f{k}"
    tag = a["tag"].format(seed=seed)
    rec = [r for r in json.loads((nb / a["summary"]).read_text(encoding="utf-8")) if int(r["fold"]) == k]
    meta = json.loads((nb / "runs" / f"{tag}_fold{k}" / "run_meta.json").read_text(encoding="utf-8"))
    arm = meta.get("arm") or {}
    err = []
    if len(rec) != 1 or rec[0].get("status") != "complete" or rec[0].get("infer_code") != 0:
        err.append(f"summary {rec}")
    if [x for x in a["arm"] if arm.get(x) != a["arm"][x]]:
        err.append("different arm options")
    if int(meta.get("train_seed", -1)) != seed or int(meta.get("split_seed", -1)) != 42 or meta.get("epochs") != a["epochs"] \
            or meta.get("n_params") != N_PARAMS:
        err.append(f"seed {meta.get('train_seed')}/{meta.get('split_seed')}, epochs {meta.get('epochs')}, parameters {meta.get('n_params')}")
    if (meta.get("init_checkpoint") is not None) != a["init"]:
        err.append(f"init_checkpoint {meta.get('init_checkpoint')}")
    if sorted(meta.get("val_patients", [])) != p8_folds[k] or meta.get("n_train") != ls.N_CASES - len(p8_folds[k]):
        err.append("held-out cases or n_train different from phase 8")
    if len(np.load(nb / "runs" / f"{tag}_fold{k}" / "history.npz")["train_loss"]) != a["epochs"]:
        err.append("history.npz incomplete")
    zp = nb / SRC_DIR[key] / f"fold{k}" / "predictions.zip"
    if not zp.exists():
        err.append("predictions.zip missing")
    if err:
        raise SystemExit(f"{nb.name} : " + " ; ".join(err))
    return zp


def evaluate(key: str, seed: int, p8_folds: dict, nproc: str) -> pd.DataFrame:
    name = f"{key}_s{seed}"
    mpath = TAB / "per_case" / name / "tables" / f"{name}_per_case_metrics_long.csv"
    if not mpath.exists():
        stage = HERE / "_merge" / name
        for k in range(5):
            dst = stage / "doserad_ft" / f"fold{k}"                 # layout read by analyse_ft.merge_zips
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(checked_run(key, seed, k, p8_folds), dst / "predictions.zip")
        zp = af.merge_zips(stage)
        mpath.parents[1].mkdir(parents=True, exist_ok=True)         # 03/12/2026 : output folder missing (path fix only)
        r = subprocess.run([sys.executable, str(P8 / "scratch_mrlinac" / "eval_scratch.py"), str(zp), f"{name}_per_case", nproc],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "SCRATCH_EVAL_HOME": str(mpath.parents[1]), "PYTHONUTF8": "1"})
        if r.returncode:
            raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    m = pd.read_csv(mpath)
    m = m[(m.model == lg.ARMS[key]["tag"].format(seed=seed).rsplit("_s", 1)[0]) & (m.member == "ensall")]
    return m


def main():
    nproc = sys.argv[1] if len(sys.argv) > 1 else "4"
    p8_folds = ls.check_folds()
    long = []
    for key, (path, label) in S42.items():
        d = pd.read_csv(path)
        long.append(d[d.model == label].assign(arm=key, seed=42))
    missing = []
    for key in ("ft", "b2"):
        for seed in lg.SEEDS:
            if all((OUT / f"mrlinac-seed-{key}-s{seed}-f{k}" / lg.ARMS[key]["summary"]).exists() for k in range(5)):
                long.append(evaluate(key, seed, p8_folds, nproc).assign(arm=key, seed=seed))
            else:
                missing.append(f"{key}-s{seed}")
    d = pd.concat(long, ignore_index=True)[["arm", "seed", "case", "organ", "dsc", "hd95_mm"]]
    for (arm, seed), g in d.groupby(["arm", "seed"]):
        assert len(g) == ls.N_CASES * len(ORG) and g.case.nunique() == ls.N_CASES, (arm, seed, len(g))
    pm = d.groupby(["arm", "seed", "case"]).dsc.mean().unstack(["arm", "seed"])            # case x (arm, seed)
    per = d.groupby(["arm", "seed"]).apply(lambda g: pd.Series({
        "dsc_patient_mean": g.groupby("case").dsc.mean().mean(), "hd95_median_mm": g.hd95_mm.median(),
        **{f"dsc_median_{o}": g[g.organ == o].dsc.median() for o in ORG}})).reset_index()
    TAB.mkdir(exist_ok=True)
    per.to_csv(TAB / "G_seeds_per_arm.csv", index=False)
    pd.set_option("display.width", 250)
    print(per.round(4).to_string(index=False))
    if missing:
        print(f"MISSING SEEDS {missing} : no analysis (protocol).")
        sys.exit(2)
    seeds = [42] + lg.SEEDS
    out = {"n_cases": ls.N_CASES, "seeds": seeds, "arms": {}}
    for arm in ("ft", "b2"):
        v = [float(pm[arm][s].mean()) for s in seeds]
        out["arms"][arm] = {"per_seed": dict(zip(map(str, seeds), v)), "mean": float(np.mean(v)), "range": float(max(v) - min(v)),
                            "sd": float(np.std(v, ddof=1))}
    per_seed = {str(s): float((pm["ft"][s] - pm["b2"][s]).mean()) for s in seeds}
    diff = (pm["ft"].mean(axis=1) - pm["b2"].mean(axis=1)).values                           # mean over seeds, per case
    lo, hi = s6.boot_ci(diff, np.mean)
    p, meth = s6.wil(diff)
    signs = {np.sign(x) for x in per_seed.values()}
    rng = max(out["arms"]["ft"]["range"], out["arms"]["b2"]["range"])
    out["adapted_minus_long_control"] = {
        "per_seed": per_seed, "mean_over_seeds": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi), "p_wilcoxon": float(p),
        "p_method": meth, "n_adapted_better": int((diff > 1e-9).sum()), "n_adapted_worse": int((diff < -1e-9).sum()),
        "sign_changes_between_seeds": len(signs) > 1, "largest_range_between_seeds": float(rng),
        "rule": "not distinguishable" if len(signs) > 1 or rng >= abs(float(diff.mean())) else "difference reported with its interval"}
    (TAB / "G_seeds_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
