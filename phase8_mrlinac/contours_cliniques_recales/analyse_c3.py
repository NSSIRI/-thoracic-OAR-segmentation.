"""Experiment C3 : same measurements as C (analyse_contours_cliniques.py, unchanged) for each transformation (R, A, B80).
Protocol : PROTOCOLE_CONTOURS_RECALES.md, section 7. Usage : python analyse_c3.py [--skip-main] [R A B80]"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase8_mrlinac/contours_cliniques"))
import analyse_contours_cliniques as C
def _init(tag):
    # each worker process re-imports module C : the folder of the registered structures must be set there again
    C.STR = ROOT / "data_doserad2026/structures_recalees_c3" / tag; C.HERE = HERE / f"c3_{tag}"
if __name__ == "__main__":
    import multiprocessing
    tags = [t for t in sys.argv[1:] if not t.startswith("--")] or ["R", "A", "B80"]
    q = pd.DataFrame([json.loads(l) for l in (HERE / "tables/C3_recalage_per_case.jsonl").read_text().splitlines()])
    ok = q[q.status == "ok"]; reg = set(ok.case); ALL = {}
    for tag in tags:
        (HERE / f"c3_{tag}").mkdir(exist_ok=True); _init(tag)
        C.Pool = lambda n, tag=tag: multiprocessing.Pool(n, initializer=_init, initargs=(tag,))
        if "--skip-main" not in sys.argv: C.main()
        T = HERE / f"c3_{tag}/tables"; df = pd.read_csv(T / "C_per_case.csv"); S = {"n_registered": len(ok)}
        def crit(sub, name):
            p = sub.groupby(["case", "contours"]).dsc.mean().unstack()
            x = (p["adapted"] - p["not adapted"]).dropna().values; lo, hi = C.boot(x)
            S[name] = {"n": len(x), "mean_reference": p["reference"].mean(), "mean_adapted": p["adapted"].mean(), "mean_not_adapted": p["not adapted"].mean(),
                       "diff": float(x.mean()), "ci95": [float(lo), float(hi)], "wilcoxon_p": float(wilcoxon(x).pvalue),
                       "better": int((x > 0).sum()), "worse": int((x < 0).sum())}
        m = df[(df.scope == "matched") & df.case.isin(reg)]
        crit(m, "primary_matched_registered")
        crit(m[~m.organ.isin(["poumon_g", "poumon_d"])], "secondary_matched_4_non_driver_oar")
        crit(df[(df.scope == "whole") & df.case.isin(reg)], "whole_registered")
        (T / "C3_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8", newline="\n"); ALL[tag] = S
    print(json.dumps(ALL, indent=1, default=float))
