"""Experiment C2 : same measurements as C (analyse_contours_cliniques.py, unchanged) on the registered clinical structures,
then controls of the registration and secondary criterion (4 organs that do not drive the registration). Protocol : PROTOCOLE_CONTOURS_RECALES.md."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase8_mrlinac/contours_cliniques"))
import analyse_contours_cliniques as C
STR2 = ROOT / "data_doserad2026/structures_recalees"
def _init():
    # each worker process re-imports module C : the folder of the registered structures must be set there again
    C.STR = STR2; C.HERE = HERE
def _pool(n):
    import multiprocessing
    return multiprocessing.Pool(n, initializer=_init)
if __name__ == "__main__":
    _init(); C.Pool = _pool
    if "--skip-main" not in sys.argv: C.main()
    T = HERE / "tables"
    q = pd.DataFrame([json.loads(l) for l in (T / "C2_recalage_per_case.jsonl").read_text().splitlines()])
    ok = q[q.status == "ok"]; tr = ok.dropna(subset=["trachea_air_before"]); d = tr.trachea_air_after - tr.trachea_air_before
    S = {"n_cases": len(q), "n_registered": len(ok), "n_fold": int((ok.jac_min <= 0).sum()),
         "lung_dsc_threshold": {"before_median": ok.lung_dsc_before.median(), "after_median": ok.lung_dsc_after.median(),
                                "after_min": ok.lung_dsc_after.min()},
         "trachea": {"n": len(tr), "air_before_median": tr.trachea_air_before.median(), "air_after_median": tr.trachea_air_after.median(),
                     "up": int((d > 0.01).sum()), "down": int((d < -0.01).sum()), "equal": int((d.abs() <= 0.01).sum())},
         "jac_min_range": [ok.jac_min.min(), ok.jac_min.max()]}
    df = pd.read_csv(T / "C_per_case.csv"); ex = pd.read_csv(T / "C_extra_per_case.csv")
    def crit(sub, name):
        p = sub.groupby(["case", "contours"]).dsc.mean().unstack()
        x = (p["adapted"] - p["not adapted"]).dropna().values
        lo, hi = C.boot(x) if len(x) else (np.nan, np.nan)
        S[name] = {"n": len(x), "mean_reference": p["reference"].mean(), "mean_adapted": p["adapted"].mean(), "mean_not_adapted": p["not adapted"].mean(),
                   "diff": float(x.mean()), "ci95": [float(lo), float(hi)], "wilcoxon_p": float(wilcoxon(x).pvalue), "better": int((x > 0).sum()), "worse": int((x < 0).sum())}
    m = df[df.scope == "matched"]; reg = set(ok.case); nofold = set(ok[ok.jac_min > 0].case)
    al = set(ex[ex.lungs_dsc_clin_ref >= 0.90].case)
    crit(m[m.case.isin(reg)], "primary_matched_registered")
    crit(m[m.case.isin(reg) & ~m.organ.isin(["poumon_g", "poumon_d"])], "secondary_matched_4_non_driver_oar")
    crit(m[m.case.isin(reg & al)], "sens_matched_lung_dsc_ge_0.90"); S["sens_matched_lung_dsc_ge_0.90"]["n_aligned"] = len(reg & al)
    crit(m[m.case.isin(nofold)], "sens_matched_no_fold")
    crit(df[(df.scope == "whole") & df.case.isin(reg)], "whole_registered")
    a = ex[ex.case.isin(reg)].lungs_dsc_clin_ref
    S["alignment_lungs_dsc_clin_ref_after"] = {"median": a.median(), "min": a.min(), "max": a.max(), "n_below_0.90": int((a < 0.90).sum()), "n": int(a.notna().sum())}
    (T / "C2_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8", newline="\n")
    print(json.dumps(S, indent=1, default=float))
