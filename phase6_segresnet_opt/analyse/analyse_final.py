# -*- coding: utf-8 -*-
"""Phase 6 - final internal analysis : optimised SegResNet 6 OAR (recipe LS, 500 epochs) against the baseline SegResNet
6 OAR of phase 4 (150 epochs). 5-fold cross-validation on D115 : each patient is evaluated by the model of the fold in
which it is in validation (same folds, same network, same evaluation : phase3_ablation/eval_ablation.py, native grid).
Statistical unit = patient. Runs on the folds available for both models (all 5 at the end).

Primary : patient-mean DSC over the 6 OAR (mean paired difference, percentile-bootstrap 95 % CI, 10 000 resamples,
fixed seed ; Wilcoxon signed-rank test, exact when <= 50 non-zero differences without ties, else normal approximation).
Secondary : per OAR, DSC, HD95 and Surface-DSC 2 mm (medians, median paired difference with bootstrap CI, Wilcoxon,
Holm over the 6 OAR within each metric) ; failures (DSC < 0.7, < 0.5 for the oesophagus, or empty prediction ; exact
McNemar test) ; thoracic-region metrics (slices containing lung in the reference, phase4_6oar/thorax/metrics_thorax.py) ;
every analysis repeated without fold 0, which was used to choose the recipe (selection bias).
Writes tables/F0_control.csv, F1_per_fold.csv, F2_paired.csv, F3_failures.csv, F4_thorax_paired.csv,
F_thorax_opt_long.csv (cache), figures/F_scatter_per_organ.png|pdf, F_patient_mean_by_fold.png|pdf, F_point_counts.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/analyse/analyse_final.py [n_processes]
"""
import glob
import importlib.util
import json
import re
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB, FIG = HERE / "tables", HERE / "figures"
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
NAMES = {"poumon_g": "Left lung", "poumon_d": "Right lung", "coeur": "Heart", "oesophage": "Oesophagus",
         "moelle": "Spinal cord", "aorte": "Aorta"}
PAT = {"base": "results/phase3_ablation/*/abl18m-seg6-s42-f{k}/ablation_eval",
       "opt": "results/phase6_segresnet_opt/*/seg6opt-ls-f{k}/ablation_eval"}
SEED, NBOOT = 20261117, 10_000
FAIL = {"oesophage": 0.5}          # other organs : 0.7

spec = importlib.util.spec_from_file_location("mt", ROOT / "phase4_6oar/thorax/metrics_thorax.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def run_dirs(kind):
    out = {}
    for k in range(5):
        g = glob.glob(str(ROOT / PAT[kind].format(k=k)))
        if len(g) == 1 and (Path(g[0]) / "metrics_long.csv").exists():
            out[k] = Path(g[0])
    return out


def boot_ci(x, stat):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    b = stat(x[rng.integers(0, len(x), size=(NBOOT, len(x)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wil(d):
    d = np.round(np.asarray(d, float), 9)
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, "all ties"
    exact = len(nz) <= 50 and len(nz) == len(d) and len(np.unique(np.abs(nz))) == len(nz)
    return float(wilcoxon(d, method="exact" if exact else "approx", zero_method="wilcox").pvalue), \
        "exact" if exact else "normal approx."


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(a, b, stat, higher_is_better=True):
    """a = optimised, b = baseline (Series indexed by patient). stat = np.mean (criterion) or np.median (organs)."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = (j.a - j.b).values
    lo, hi = boot_ci(d, stat)
    p, meth = wil(d)
    s = 1 if higher_is_better else -1
    return {"n": len(d), "baseline": stat(j.b.values), "optimised": stat(j.a.values), "paired_diff": stat(d),
            "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p, "p_method": meth,
            "n_better": int((s * d > 1e-9).sum()), "n_worse": int((s * d < -1e-9).sum()),
            "n_tied": int((np.abs(d) <= 1e-9).sum())}


def thorax_one(t):                       # module-level wrapper : picklable for the worker processes (Windows spawn)
    return mt.one_patient(t)


def thorax_opt(dirs, nproc):
    """Thoracic-region metrics of the optimised predictions (cached per fold)."""
    cache = TAB / "F_thorax_opt_long.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["fold"])
    todo = [k for k in dirs if k not in set(old.fold.astype(int))]
    tasks = []
    for k in todo:
        with zipfile.ZipFile(dirs[k] / "predictions.zip") as z:
            tasks += [(str(dirs[k]), m, "segresnet_6oar_opt_ls", k) for m in z.namelist() if m.endswith("_pred.nii.gz")]
    if tasks:
        print(f"   thoracic metrics : {len(tasks)} predictions (folds {todo})", flush=True)
        with Pool(nproc) as pool:
            rows = [r for rr in pool.imap_unordered(thorax_one, tasks, chunksize=2) for r in rr]
        old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
        old.sort_values(["fold", "patient_id", "organ", "region"]).to_csv(cache, index=False)
    return old[old.fold.astype(int).isin(list(dirs))]


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    bd, od = run_dirs("base"), run_dirs("opt")
    assert len(bd) == 5, f"baseline model : folds {sorted(bd)}"
    folds = sorted(set(bd) & set(od))
    print(f"folds available for both models : {folds}", flush=True)
    splits = json.loads((bd[0] / "splits.json").read_text(encoding="utf-8"))

    # ---- metrics, checks
    B, O, ctrl = [], [], []
    for k in folds:
        for kind, dirs, acc in (("base", bd, B), ("opt", od, O)):
            m = pd.read_csv(dirs[k] / "metrics_long.csv")
            m = m[m.space == "native"].copy()
            assert json.loads((dirs[k] / "splits.json").read_text(encoding="utf-8")) == splits, (kind, k)
            assert sorted(m.patient_id.unique()) == sorted(splits[k]["val"]), (kind, k)
            assert m.groupby("patient_id").organ.nunique().eq(6).all() and len(m) == 6 * len(splits[k]["val"])
            m["fold"] = k
            acc.append(m)
        rs = pd.read_csv(od[k] / "runs_summary.csv")
        ctrl.append({"fold": k, "n_patients": len(splits[k]["val"]), "opt_eval_status": rs.status.iloc[0],
                     "opt_n_params": int(rs.n_params.iloc[0]), "opt_best_epoch": int(rs.best_epoch.iloc[0]),
                     "opt_errors_log": (od[k] / "errors.log").exists(),
                     "base_errors_log": (bd[k] / "errors.log").exists()})
    B, O = pd.concat(B), pd.concat(O)
    F0 = pd.DataFrame(ctrl)
    F0.to_csv(TAB / "F0_control.csv", index=False)
    assert (F0.opt_eval_status == "ok").all() and (F0.opt_n_params == 18_796_167).all() and not F0.opt_errors_log.any()

    subsets = {"all folds": folds, "without fold 0 (recipe chosen on it)": [k for k in folds if k != 0]}
    pmB = B.groupby("patient_id").dsc.mean()
    pmO = O.groupby("patient_id").dsc.mean()
    fold_of = B.drop_duplicates("patient_id").set_index("patient_id").fold

    # ---- per fold
    rows = []
    for k in folds:
        ids = fold_of[fold_of == k].index
        d = pmO[ids] - pmB[ids]
        rows.append({"fold": k, "n": len(ids), "baseline_mean_patient_dsc": pmB[ids].mean(),
                     "optimised_mean_patient_dsc": pmO[ids].mean(), "diff": d.mean(),
                     "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum()),
                     "role": "pilot (recipe chosen on it)" if k == 0 else "confirmation"})
    F1 = pd.DataFrame(rows)
    F1.to_csv(TAB / "F1_per_fold.csv", index=False)

    # ---- paired comparisons
    rows = []
    for sname, fl in subsets.items():
        if not fl:
            continue
        ids = fold_of[fold_of.isin(fl)].index
        rows.append({"subset": sname, "metric": "patient-mean DSC (6 OAR)", "organ": "all", "statistic": "mean",
                     **paired(pmO[ids], pmB[ids], np.mean), "p_holm": np.nan})
        for metric, col, hib in (("DSC", "dsc", True), ("HD95 mm", "hd95_mm", False), ("Surface-DSC 2 mm", "sdsc_2mm", True)):
            block = []
            for o in ORG:
                a = O[(O.organ == o) & O.patient_id.isin(ids)].set_index("patient_id")[col]
                b = B[(B.organ == o) & B.patient_id.isin(ids)].set_index("patient_id")[col]
                block.append({"subset": sname, "metric": metric, "organ": o, "statistic": "median",
                              **paired(a, b, np.median, hib)})
            for r, ph in zip(block, holm([r["p_wilcoxon"] for r in block])):
                r["p_holm"] = float(ph)
            rows += block
    F2 = pd.DataFrame(rows)
    F2.to_csv(TAB / "F2_paired.csv", index=False)

    # ---- failures
    rows = []
    for sname, fl in subsets.items():
        if not fl:
            continue
        ids = fold_of[fold_of.isin(fl)].index
        for o in ORG:
            thr = FAIL.get(o, 0.7)
            fb = B[(B.organ == o) & B.patient_id.isin(ids)].set_index("patient_id")
            fo = O[(O.organ == o) & O.patient_id.isin(ids)].set_index("patient_id")
            xb = (fb.dsc < thr) | (fb.empty_pred == 1)
            xo = (fo.dsc < thr) | (fo.empty_pred == 1)
            xo = xo[xb.index]
            only_b, only_o = int((xb & ~xo).sum()), int((~xb & xo).sum())
            p = binomtest(min(only_b, only_o), only_b + only_o, 0.5).pvalue if only_b + only_o else 1.0
            rows.append({"subset": sname, "organ": o, "threshold": thr, "n": len(xb),
                         "failures_baseline": int(xb.sum()), "failures_optimised": int(xo.sum()),
                         "only_baseline": only_b, "only_optimised": only_o, "p_mcnemar_exact": float(p),
                         "empty_baseline": int(fb.empty_pred.sum()), "empty_optimised": int(fo.empty_pred.sum())})
    F3 = pd.DataFrame(rows)
    F3.to_csv(TAB / "F3_failures.csv", index=False)

    # ---- thoracic region
    tho = thorax_opt(od, nproc)
    tb = pd.read_csv(ROOT / "phase4_6oar/thorax/metrics_thorax_long.csv")
    tb = tb[(tb.variant == "segresnet_6oar") & tb.fold.isin(folds)]
    full = tho[tho.region == "complet"].merge(O, on=["patient_id", "organ"], suffixes=("", "_ref"))
    F0.loc[:, "thorax_control_max_abs_dsc"] = float((full.dsc - full.dsc_ref).abs().max())
    F0.loc[:, "thorax_control_max_abs_hd95"] = float(np.nanmax((full.hd95_mm - full.hd95_mm_ref).abs()))
    F0.to_csv(TAB / "F0_control.csv", index=False)
    rows = []
    for sname, fl in subsets.items():
        if not fl:
            continue
        ids = fold_of[fold_of.isin(fl)].index
        block = []
        for o in ORG:
            a = tho[(tho.region == "thorax") & (tho.organ == o) & tho.patient_id.isin(ids)].set_index("patient_id").dsc
            b = tb[(tb.region == "thorax") & (tb.organ == o) & tb.patient_id.isin(ids)].set_index("patient_id").dsc
            block.append({"subset": sname, "metric": "DSC, thoracic region", "organ": o, "statistic": "median",
                          **paired(a, b, np.median)})
        for r, ph in zip(block, holm([r["p_wilcoxon"] for r in block])):
            r["p_holm"] = float(ph)
        rows += block
    F4 = pd.DataFrame(rows)
    F4.to_csv(TAB / "F4_thorax_paired.csv", index=False)

    # ---- figures (raw points ; axis limits from the data, no point hidden)
    counts = []
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    for ax, o in zip(axs.ravel(), ORG):
        x = B[B.organ == o].set_index("patient_id").dsc
        y = O[O.organ == o].set_index("patient_id").dsc[x.index]
        lo_ = max(0.0, min(x.min(), y.min()) - 0.02)
        ax.plot([lo_, 1], [lo_, 1], color="grey", lw=1, ls="--")
        ax.scatter(x, y, s=16, alpha=0.75, color="#1f77b4", edgecolor="none")
        ax.set(xlim=(lo_, 1.0), ylim=(lo_, 1.0), xlabel="DSC, baseline (150 epochs)", ylabel="DSC, optimised (LS, 500 epochs)",
               title=f"{NAMES[o]} : {int((y > x + 1e-9).sum())} above, {int((y < x - 1e-9).sum())} below the diagonal")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        counts.append({"figure": "F_scatter_per_organ", "panel": o, "n_points": len(x), "outside_axes": 0})
    fig.suptitle(f"SegResNet 6 OAR, cross-validation (n = {len(pmB)} patients, folds {folds}) : one point per patient",
                 fontsize=13)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F_scatter_per_organ.{ext}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for k in folds:
        ids = fold_of[fold_of == k].index
        for pid in ids:
            ax.plot([k - 0.15, k + 0.15], [pmB[pid], pmO[pid]], color="grey", lw=0.6, alpha=0.5)
        ax.scatter(np.full(len(ids), k - 0.15), pmB[ids], s=18, color="#444444", label="Baseline" if k == folds[0] else None)
        ax.scatter(np.full(len(ids), k + 0.15), pmO[ids], s=18, color="#2ca02c", label="Optimised (LS)" if k == folds[0] else None)
        counts.append({"figure": "F_patient_mean_by_fold", "panel": f"fold {k}", "n_points": 2 * len(ids), "outside_axes": 0})
    ax.set(xticks=folds, xticklabels=[f"fold {k}" + (" (pilot)" if k == 0 else "") for k in folds],
           ylabel="Patient-mean DSC over the 6 OAR (native grid)",
           title="Patient-mean DSC per fold : baseline (left) and optimised model (right), lines join the same patient")
    ax.set_ylim(min(pmB.min(), pmO.min()) - 0.02, 1.0)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F_patient_mean_by_fold.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(counts).to_csv(FIG / "F_point_counts.csv", index=False)

    # ---- print
    pd.set_option("display.width", 250)
    print("\nF0 control\n" + F0.round(6).to_string(index=False))
    print("\nF1 per fold\n" + F1.round(4).to_string(index=False))
    for sname in F2.subset.unique():
        s = F2[F2.subset == sname]
        print(f"\nF2 {sname}\n" + s.drop(columns=["subset", "statistic"]).round(4).to_string(index=False))
    print("\nF3 failures\n" + F3.round(4).to_string(index=False))
    print("\nF4 thoracic region\n" + F4.drop(columns=["statistic"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
