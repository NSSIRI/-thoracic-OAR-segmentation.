# -*- coding: utf-8 -*-
"""Phase 6 - pilot on fold 0 : baseline SegResNet 6 OAR (phase 4, 150 epochs) against the optimisation arms.

Same patients (23, fold 0), same metrics (native grid, eval_ablation.py). Statistical unit = patient.
Criterion fixed before the runs (launch_opt.py) : mean over patients of the patient-mean DSC over the 6 OAR ;
a component is kept if it raises the criterion by >= 0.005 against the arm without it.
Writes tables/P1_pilot_descriptive.csv, P2_pilot_paired.csv, P3_pilot_runs.csv, P4_pilot_decision.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/analyse/analyse_pilot.py [fold]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB = HERE / "tables"
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
ARMS = ["l", "ls", "lsr", "lsa", "lsra"]
PAIRS = [("l", "base", "long schedule"), ("ls", "l", "sampling + batch Dice + no rot90"),
         ("lsr", "ls", "1.2 mm grid"), ("lsa", "ls", "strong augmentation"),
         ("lsra", "lsr", "strong augmentation (1.2 mm)"), ("lsra", "lsa", "1.2 mm grid (strong aug.)")]
SEED, NBOOT, THRESH = 20261114, 10_000, 0.005


def load(fold):
    out = {}
    b = glob.glob(str(ROOT / f"results/phase3_ablation/*/abl18m-seg6-s42-f{fold}/ablation_eval/metrics_long.csv"))
    assert len(b) == 1, b
    out["base"] = pd.read_csv(b[0])
    for a in ARMS:
        f = glob.glob(str(ROOT / f"results/phase6_segresnet_opt/*/seg6opt-{a}-f{fold}/ablation_eval/metrics_long.csv"))
        if len(f) == 1:
            out[a] = pd.read_csv(f[0])
    for k, d in out.items():
        d = d[d.space == "native"].copy()
        assert d.groupby("organ").patient_id.nunique().eq(d.patient_id.nunique()).all() and set(d.organ) == set(ORG), k
        out[k] = d.sort_values(["patient_id", "organ"]).reset_index(drop=True)
    ids = [tuple(sorted(d.patient_id.unique())) for d in out.values()]
    assert len(set(ids)) == 1, "different patients between the arms"
    return out


def boot_ci(x, stat=np.mean):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(NBOOT, len(x)))
    b = stat(x[idx], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wil(d):
    d = np.round(np.asarray(d, float), 9)
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, "all ties"
    exact = len(nz) <= 50 and len(np.unique(np.abs(nz))) == len(nz) and len(nz) == len(d)
    return float(wilcoxon(d, method="exact" if exact else "approx", zero_method="wilcox").pvalue), \
        "exact" if exact else "normal approx."


def main():
    fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    TAB.mkdir(exist_ok=True)
    D = load(fold)
    print("available arms :", list(D))
    pm = {k: d.groupby("patient_id").dsc.mean() for k, d in D.items()}        # patient-mean DSC over the 6 OAR
    n = len(pm["base"])

    rows = []
    for k, d in D.items():
        r = {"arm": k, "n_patients": n, "criterion_mean_patient_dsc": pm[k].mean(), "median_patient_dsc": pm[k].median(),
             "empty_predictions": int(d.empty_pred.sum())}
        for o in ORG:
            s = d[d.organ == o]
            r[f"dsc_med_{o}"] = s.dsc.median()
            r[f"hd95_med_{o}"] = s.hd95_mm.median()
            r[f"sdsc_med_{o}"] = s.sdsc_2mm.median()
        rows.append(r)
    P1 = pd.DataFrame(rows)
    P1.to_csv(TAB / "P1_pilot_descriptive.csv", index=False)

    rows = []
    pairs = [(a, "base", "all changes vs baseline") for a in ARMS if a in D and a != "l"] + PAIRS
    for a, b, what in pairs:
        if a not in D or b not in D:
            continue
        d = (pm[a] - pm[b]).values
        lo, hi = boot_ci(d)
        p, meth = wil(d)
        r = {"arm": a, "reference": b, "component": what, "scope": "patient-mean DSC (6 OAR)", "n": n,
             "mean_diff": d.mean(), "ci95_lo": lo, "ci95_hi": hi, "median_diff": np.median(d), "p_wilcoxon": p,
             "p_method": meth, "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum())}
        rows.append(r)
        for o in ORG:
            x = D[a][D[a].organ == o].set_index("patient_id").dsc
            y = D[b][D[b].organ == o].set_index("patient_id").dsc
            dd = (x - y).values
            lo, hi = boot_ci(dd, np.median)
            p, meth = wil(dd)
            rows.append({"arm": a, "reference": b, "component": what, "scope": f"DSC {o}", "n": n,
                         "mean_diff": dd.mean(), "ci95_lo": lo, "ci95_hi": hi, "median_diff": np.median(dd),
                         "p_wilcoxon": p, "p_method": meth, "n_better": int((dd > 1e-9).sum()),
                         "n_worse": int((dd < -1e-9).sum())})
    P2 = pd.DataFrame(rows)
    P2.to_csv(TAB / "P2_pilot_paired.csv", index=False)

    rows = []
    for a in ARMS:
        for f in glob.glob(str(ROOT / f"results/phase6_segresnet_opt/*/seg6opt-{a}-f{fold}/runs/*/status.json")):
            st = json.loads(Path(f).read_text(encoding="utf-8"))
            meta = json.loads((Path(f).parent / "run_meta.json").read_text(encoding="utf-8"))
            rows.append({"arm": a, **st, "n_params": meta["n_params"], "spacing": meta["spacing"],
                         "patch_size": meta["patch_size"], "data_parallel": meta["data_parallel"],
                         "git_commit": meta["git_commit"], "script_sha256": meta["script_sha256"][:12]})
    pd.DataFrame(rows).to_csv(TAB / "P3_pilot_runs.csv", index=False)

    # decision rule (fixed in advance) : keep a component if criterion gain >= THRESH
    crit = {k: float(v.mean()) for k, v in pm.items()}
    dec = []
    if all(a in crit for a in ARMS):
        keep_s = crit["ls"] - crit["l"] >= THRESH
        base_arm = "ls" if keep_s else "l"
        if keep_s:
            keep_r = crit["lsr"] - crit["ls"] >= THRESH
            keep_a = crit["lsa"] - crit["ls"] >= THRESH
            if keep_r and keep_a:
                best = "lsra" if (crit["lsra"] - crit["lsr"] >= THRESH and crit["lsra"] - crit["lsa"] >= THRESH) else \
                    max(("lsr", "lsa"), key=crit.get)
            else:
                best = "lsr" if keep_r else ("lsa" if keep_a else "ls")
        else:
            best = base_arm
        dec.append({"retained_arm": best, "threshold": THRESH, **{f"criterion_{k}": v for k, v in crit.items()}})
        pd.DataFrame(dec).to_csv(TAB / "P4_pilot_decision.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nP1 - criterion and median DSC per organ")
    print(P1[["arm", "criterion_mean_patient_dsc", "median_patient_dsc"] + [f"dsc_med_{o}" for o in ORG]
             + ["empty_predictions"]].round(4).to_string(index=False))
    print("\nP1 - median HD95 (mm) per organ")
    print(P1[["arm"] + [f"hd95_med_{o}" for o in ORG]].round(2).to_string(index=False))
    print("\nP2 - paired differences, patient-mean DSC")
    print(P2[P2.scope.str.startswith("patient")].drop(columns=["scope", "n"]).round(4).to_string(index=False))
    print("\nP2 - paired median differences per organ")
    q = P2[~P2.scope.str.startswith("patient")].copy()
    q["pair"] = q.arm + " - " + q.reference
    print(q.pivot_table(index="pair", columns="scope", values="median_diff", sort=False).round(4).to_string())
    if dec:
        print("\nDecision :", dec[0]["retained_arm"])


if __name__ == "__main__":
    main()
