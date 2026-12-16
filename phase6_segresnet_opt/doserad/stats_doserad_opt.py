# -*- coding: utf-8 -*-
"""Paired statistics of the external MR-Linac test : optimised SegResNet (opt_ls) against the baseline (seg6), same
cases, same reference (silver standard of phase 5). Statistical unit = case (39). Reads tables/<tag>_metrics_long.csv
written by eval_doserad_opt.py ; one block per member present for both models (fold<k>, ens02, ensall).

  patient-mean DSC over the 6 OAR : mean paired difference, percentile-bootstrap 95 % CI (10 000 resamples, fixed
  seed), exact Wilcoxon signed-rank test when possible, number of cases improved / degraded ;
  per OAR : median DSC and HD95 of each model, median paired difference with bootstrap CI, Wilcoxon, Holm over the
  6 OAR (separately for DSC and HD95) ; HD95 on the cases where both predictions exist ;
  sensitivity : same without the 3 atypical anatomies (case names in atypical_cases.txt, not distributed).
Writes tables/<tag>_S1_descriptive.csv and tables/<tag>_S2_paired.csv.

    .venv\\Scripts\\python.exe phase6_segresnet_opt/doserad/stats_doserad_opt.py <tag>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ORG = ["poumon_g", "poumon_d", "coeur", "oesophage", "moelle", "aorte"]
_ATYP_FILE = HERE.parents[1] / "atypical_cases.txt"      # not distributed : one DoseRAD2026 case name per line (see README)
ATYP = _ATYP_FILE.read_text(encoding="utf-8").split() if _ATYP_FILE.exists() else []
SEED, NBOOT = 20261116, 10_000
BASE, OPT = "seg6", "opt_ls"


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
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_row(a, b, scope, member, subset, stat, better_if_positive=True):
    d = (a - b).dropna().values
    lo, hi = boot_ci(d, stat)
    p, meth = wil(d)
    sign = 1 if better_if_positive else -1
    return {"member": member, "subset": subset, "scope": scope, "n": len(d), f"{BASE}": stat(b.loc[(a - b).dropna().index].values),
            f"{OPT}": stat(a.loc[(a - b).dropna().index].values), "diff": stat(d), "ci95_lo": lo, "ci95_hi": hi,
            "p_wilcoxon": p, "p_method": meth, "n_better": int((sign * d > 1e-9).sum()),
            "n_worse": int((sign * d < -1e-9).sum())}


def main():
    tag = sys.argv[1]
    d = pd.read_csv(HERE / "tables" / f"{tag}_metrics_long.csv")
    assert set(d.model) >= {BASE, OPT}, set(d.model)
    members = sorted(set(d[d.model == BASE].member) & set(d[d.model == OPT].member))
    S1, S2 = [], []
    for member in members:
        m = d[d.member == member]
        cases = sorted(set(m[m.model == BASE].case) & set(m[m.model == OPT].case))
        for subset, keep in (("all", cases), ("without atypical", [c for c in cases if c not in ATYP])):
            x = m[m.case.isin(keep)]
            pm = x.groupby(["model", "case"]).dsc.mean().unstack(0)
            S1.append({"member": member, "subset": subset, "n_cases": len(keep),
                       **{f"mean_patient_dsc_{k}": pm[k].mean() for k in (BASE, OPT)},
                       **{f"dsc_med_{o}_{k}": x[(x.model == k) & (x.organ == o)].dsc.median() for o in ORG for k in (BASE, OPT)},
                       **{f"hd95_med_{o}_{k}": x[(x.model == k) & (x.organ == o)].hd95_mm.median() for o in ORG for k in (BASE, OPT)},
                       **{f"empty_{k}": int(x[x.model == k].empty_pred.sum()) for k in (BASE, OPT)}})
            S2.append(paired_row(pm[OPT], pm[BASE], "patient-mean DSC (6 OAR)", member, subset, np.mean))
            block = []
            for metric, col, pos in (("DSC", "dsc", True), ("HD95 mm", "hd95_mm", False)):
                rows = []
                for o in ORG:
                    a = x[(x.model == OPT) & (x.organ == o)].set_index("case")[col]
                    b = x[(x.model == BASE) & (x.organ == o)].set_index("case")[col]
                    rows.append(paired_row(a, b, f"{metric} {o}", member, subset, np.median, pos))
                for r, ph in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
                    r["p_holm"] = float(ph)
                block += rows
            S2 += block
    S1, S2 = pd.DataFrame(S1), pd.DataFrame(S2)
    S1.to_csv(HERE / "tables" / f"{tag}_S1_descriptive.csv", index=False)
    S2.to_csv(HERE / "tables" / f"{tag}_S2_paired.csv", index=False)
    pd.set_option("display.width", 260)
    for member in members:
        for subset in ("all", "without atypical"):
            s = S2[(S2.member == member) & (S2.subset == subset)]
            print(f"\n=== {member} | {subset} (n = {int(s.n.iloc[0])})")
            print(s.drop(columns=["member", "subset", "n"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
