# -*- coding: utf-8 -*-
"""Phase 8 analysis : SegResNet adapted to MR-Linac images (5-fold cross-validation over the 39 DoseRAD cases) against
the same SegResNet not adapted. Plan fixed on 17/11/2026 before any result (see ft_mrlinac_kaggle.py).

  1. the predictions.zip of the 5 folds (each case predicted once, by the model of its fold, which never saw it) are
     merged and evaluated with phase6_segresnet_opt/doserad/eval_doserad_opt.py, unchanged (same silver reference,
     resampling and metrics) -> tables/ft5_metrics_long.csv ;
  2. three predictions per case : "adapted" (ft_ls), "not adapted, same start" (opt_ls of the internal fold used as
     starting point, from phase6 full5_metrics_long.csv), "not adapted, ensemble" (opt_ls ensall of phase 6) ;
  3. paired statistics with the functions of phase6_segresnet_opt/doserad/stats_doserad_opt.py (unit = case) :
     primary = patient-mean DSC over the 6 OAR, adapted vs not adapted same start (mean paired difference, bootstrap
     95 % CI, Wilcoxon) ; per OAR DSC and HD95 (median of paired differences, Holm over 6) ; same against the ensemble ;
     all cases and without the 3 atypical anatomies ; per fold.
  4. figure : DSC per case, not adapted (same start) vs adapted, one panel per OAR (raw points, counts written).

    .venv\\Scripts\\python.exe phase8_mrlinac/analyse_ft.py <results dir of the ft5 notebook> [n_proc]
"""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
import stats_doserad_opt as s6  # noqa: E402

ORG, ATYP = s6.ORG, s6.ATYP
LAB = {"ft": "adapted", "same": "not adapted, same start", "ens": "not adapted, 5-model ensemble"}


def merge_zips(res: Path) -> Path:
    out = res / "predictions_all_folds.zip"
    seen = set()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zo:
        for zp in sorted(res.glob("doserad_ft/fold*/predictions.zip")):
            with zipfile.ZipFile(zp) as zi:
                for n in zi.namelist():
                    if n.endswith(".nii.gz"):
                        assert n not in seen, f"case predicted twice : {n}"
                        seen.add(n)
                        zo.writestr(n, zi.read(n))
    return out


def pairs_rows(d, a, b, member, subset):
    s6.BASE, s6.OPT = a, b
    pm = d.groupby(["model", "case"]).dsc.mean().unstack(0)
    rows = [s6.paired_row(pm[b], pm[a], "patient-mean DSC (6 OAR)", member, subset, np.mean)]
    for metric, col, pos in (("DSC", "dsc", True), ("HD95 mm", "hd95_mm", False)):
        block = [s6.paired_row(d[(d.model == b) & (d.organ == o)].set_index("case")[col],
                               d[(d.model == a) & (d.organ == o)].set_index("case")[col],
                               f"{metric} {o}", member, subset, np.median, pos) for o in ORG]
        for r, ph in zip(block, s6.holm([r["p_wilcoxon"] for r in block])):
            r["p_holm"] = float(ph)
        rows += block
    for r in rows:
        r["A"], r["B"], r["A_value"], r["B_value"] = a, b, r.pop(a), r.pop(b)
    return rows


def main():
    res = Path(sys.argv[1]).resolve()
    nproc = sys.argv[2] if len(sys.argv) > 2 else "4"
    summary = json.loads((res / "ft_summary.json").read_text(encoding="utf-8"))
    fold_of = {c: r["fold"] for r in summary for c in r["held_out"]}
    assert len(fold_of) == 39 and all(r["status"] == "complete" for r in summary), (len(fold_of), summary)
    tab = HERE / "tables"
    tab.mkdir(exist_ok=True)
    zp = merge_zips(res)
    r = subprocess.run([sys.executable, str(HERE / "eval_ft.py"), str(zp), "ft5", nproc],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    ft = pd.read_csv(tab / "ft5_metrics_long.csv")
    ft = ft[(ft.model == "ft_ls") & (ft.member == "ensall")].assign(model=LAB["ft"])
    assert ft.case.nunique() == 39
    p6 = pd.read_csv(ROOT / "phase6_segresnet_opt/doserad/tables/full5_metrics_long.csv")
    p6 = p6[p6.model == "opt_ls"]
    same = pd.concat([p6[(p6.case == c) & (p6.member == f"fold{k}")] for c, k in fold_of.items()]).assign(model=LAB["same"])
    ens = p6[p6.member == "ensall"].assign(model=LAB["ens"])
    d = pd.concat([ft, same, ens], ignore_index=True)
    d["mr_fold"] = d.case.map(fold_of)
    d.to_csv(tab / "ft5_three_predictions_long.csv", index=False)

    rows = []
    for a in (LAB["same"], LAB["ens"]):
        for subset, keep in (("all", sorted(fold_of)), ("without atypical", [c for c in sorted(fold_of) if c not in ATYP])):
            x = d[d.model.isin([a, LAB["ft"]]) & d.case.isin(keep)]
            rows += pairs_rows(x, a, LAB["ft"], "cv5", subset)
        for k in range(5):
            x = d[d.model.isin([a, LAB["ft"]]) & (d.mr_fold == k)]
            rows += pairs_rows(x, a, LAB["ft"], f"mr_fold{k}", "all")
    out = pd.DataFrame(rows)
    out.to_csv(tab / "ft5_paired.csv", index=False)
    desc = (d.groupby(["model", "organ"]).agg(dsc_median=("dsc", "median"), hd95_median=("hd95_mm", "median"),
                                              recall_median=("recall", "median"), precision_median=("precision", "median"),
                                              vol_rel_err_median=("vol_rel_err", "median"))
            .reset_index())
    pm = d.groupby(["model", "case"]).dsc.mean().groupby("model").agg(["mean", "median", "count"]).reset_index()
    desc.to_csv(tab / "ft5_descriptive.csv", index=False)
    pm.to_csv(tab / "ft5_patient_mean.csv", index=False)

    fig, axs = plt.subplots(2, 3, figsize=(13, 8.6))
    cnt = []
    for ax, o in zip(axs.ravel(), ORG):
        x = d[(d.model == LAB["same"]) & (d.organ == o)].set_index("case").dsc
        y = d[(d.model == LAB["ft"]) & (d.organ == o)].set_index("case").dsc.loc[x.index]
        lo_, hi_ = max(0.0, min(x.min(), y.min()) - 0.02), min(1.0, max(x.max(), y.max()) + 0.02)
        ax.plot([lo_, hi_], [lo_, hi_], color="grey", lw=0.8, ls="--")
        ax.scatter(x, y, s=16, color="#eb6834", linewidths=0)
        ax.set(xlim=(lo_, hi_), ylim=(lo_, hi_), xlabel="DSC, not adapted (same start)", ylabel="DSC, adapted")
        ax.set_aspect("equal")
        ax.set_title(f"{o} : {int((y > x + 1e-9).sum())} above, {int((y < x - 1e-9).sum())} below", fontsize=9)
        cnt.append({"panel": o, "n_points": len(x), "outside_axes": 0})
    fig.suptitle("MR-Linac (39 cases, 5-fold cross-validation) : silver-standard reference from the registered CT", fontsize=10)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "figures" / f"FT_scatter_per_organ.{ext}", dpi=200)
    pd.DataFrame(cnt).to_csv(HERE / "figures" / "FT_scatter_per_organ_point_counts.csv", index=False)

    pd.set_option("display.width", 230)
    print(pm.round(4).to_string(index=False))
    p = out[(out.member == "cv5") & (out.scope == "patient-mean DSC (6 OAR)")]
    print(p[["A", "B", "subset", "n", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon", "n_better",
             "n_worse"]].round(4).to_string(index=False))
    q = out[(out.member == "cv5") & (out.subset == "all") & (out.A == LAB["same"]) & out.scope.str.startswith("DSC ")]
    print(q[["scope", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_holm", "n_better", "n_worse"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
