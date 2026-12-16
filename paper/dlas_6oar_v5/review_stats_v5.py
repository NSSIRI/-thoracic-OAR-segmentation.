# -*- coding: utf-8 -*-
"""Values asked for by the internal review of 01/12/2026, computed from existing per-case tables. No training, no new prediction.

  1. control S-long minus control S-short : mean paired difference of the patient-level DSC, bootstrap 95 % CI, Wilcoxon ;
  2. dispersion of the patient-level DSC of the four models of Table 2 : SD, median and interquartile range.
Same functions as every other analysis (phase6_segresnet_opt/doserad/stats_doserad_opt.py : boot_ci, wil).
Output : tables/review_stats_v5.json (aggregates only, no per-case value).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("s6", ROOT / "phase6_segresnet_opt" / "doserad" / "stats_doserad_opt.py")
s6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s6)
SC = ROOT / "phase8_mrlinac" / "scratch_mrlinac"


def patient_mean(b):
    d = pd.read_csv(SC / b / "tables" / "scratch_four_predictions_long_per_case.csv")
    d = d[d.model != "not adapted, 5-model ensemble"]
    assert not d.duplicated(["case", "model", "organ"]).any()
    pm = d.groupby(["model", "case"]).dsc.mean().unstack(0)
    assert pm.shape == (39, 3) and not pm.isna().any().any()
    return pm


b1, b2 = patient_mean("b1"), patient_mean("b2")
assert np.allclose(b1["adapted"], b2["adapted"].loc[b1.index]) and np.allclose(b1["not adapted, same start"], b2["not adapted, same start"].loc[b1.index])
models = {"Pre-trained, not adapted": b1["not adapted, same start"], "From scratch, S-short": b1["from scratch"],
          "From scratch, S-long": b2["from scratch"].loc[b1.index], "Pre-trained, adapted": b1["adapted"]}
out = {"dispersion": {}}
for k, v in models.items():
    q1, q3 = np.percentile(v, [25, 75])
    out["dispersion"][k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "median": float(v.median()), "q1": float(q1), "q3": float(q3)}
d = (models["From scratch, S-long"] - models["From scratch, S-short"]).values
lo, hi = s6.boot_ci(d, np.mean)
p, meth = s6.wil(d)
out["S_long_minus_S_short"] = {"n": int(len(d)), "mean_diff": float(d.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi), "p_wilcoxon": float(p),
                               "p_method": meth, "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum())}
out["wilcoxon_floor_n39"] = 2 / 2 ** 39                      # smallest two-sided exact p with 39 differences of the same sign
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "tables" / "review_stats_v5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
