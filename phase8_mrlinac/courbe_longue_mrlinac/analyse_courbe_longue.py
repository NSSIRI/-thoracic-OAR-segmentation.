# -*- coding: utf-8 -*-
"""Local analysis of experiment C-long (PROTOCOLE_COURBE_LONGUE.md, fixed on 04/12/2026 before any result). Written and
tested on fake data before the outputs of the 15 notebooks are fetched. Reuses, without rewriting them :
analyse_ft.pairs_rows, analyse_scratch.sdsc_rows, the phase-6 evaluation through scratch_mrlinac/eval_scratch.py and
stats_doserad_opt (paired_row, holm, ORG).

  1. fetched outputs (launch_courbe_longue.py --fetch) : every training checked (status, arm = launcher arm, epochs,
     seed, parameters, no starting checkpoint, held-out cases = phase 8, n_train = n, subset = subset of experiment C,
     history length) ; a size with a missing fold -> no primary analysis for it ;
  2. predictions merged (members ensall only) and evaluated -> tables/courbe_longue_per_case_metrics_long.csv ;
  3. existing arms, reused : experiment C, draw 1 (courbe_mrlinac/tables/courbe_long_per_case.csv : pre-trained and
     from scratch, short recipe) ; 31-32 cases : adapted model (same table) and control B2 (scratch_mrlinac/b2) ;
  4. primary, per size n in {4, 8, 16} : patient-mean DSC over the 6 OAR, "pre-trained (C, draw 1) - from scratch, long
     recipe" (mean paired difference, bootstrap 95 % CI, Wilcoxon), Holm over the 3 sizes ;
     secondary : long - short recipe from scratch ; reminder pre-trained - short (draw 1) ; gap at n - gap at 31
     (adapted - B2, seed 42) ; per OAR DSC, HD95, Surface-DSC (Holm) ; failures ; figure with raw points only.
Outputs : aggregated tables in <out>/tables/CL_*.csv, CL_summary.json, figure in <out>/figures/ ; per-case tables only
in files whose name contains "per_case" (DoseRAD2026, CC BY-NC 4.0 ; git-ignored).

    .venv\\Scripts\\python.exe phase8_mrlinac/courbe_longue_mrlinac/analyse_courbe_longue.py <kaggle_outputs dir> [n_proc]
        [--out DIR] [--metrics <metrics_long csv, skips the evaluation>]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ll = _load("launch_courbe_longue", HERE / "launch_courbe_longue.py")
lc = ll.lc
asc = _load("analyse_scratch", P8 / "scratch_mrlinac" / "analyse_scratch.py")
af, s6 = asc.af, asc.s6
ORG = s6.ORG
N_PARAMS = 18_796_167
C_LONG = P8 / "courbe_mrlinac" / "tables" / "courbe_long_per_case.csv"
B2_LONG = P8 / "scratch_mrlinac" / "b2" / "tables" / "scratch_four_predictions_long_per_case.csv"
PT, SC, SL = "pre-trained (C, draw 1)", "from scratch, short recipe (C, draw 1)", "from scratch, long recipe"
FAIL = {o: (0.5 if o == "oesophage" else 0.7) for o in ORG}
FT_SHA = hashlib.sha256((P8 / "ft_train.py").read_bytes()).hexdigest()
COLS = ["case", "organ", "dsc", "hd95_mm", "sdsc_2mm", "empty_pred"]


def expected() -> list:
    return [(k, n) for k in range(5) for n in ll.SIZES]


def find_runs(outputs: Path, p8_folds: dict) -> tuple[dict, list]:
    """(fold, n) -> notebook dir of the complete, checked training ; plus notes."""
    found, notes = {}, []
    for sp in sorted(outputs.glob("*/courbe_summary.json")):
        nb = sp.parent
        for r in json.loads(sp.read_text(encoding="utf-8")):
            if r["tag"].startswith("clsmoke_"):
                notes.append(f"{nb.name} {r['tag']} : short trial ignored")
                continue
            m = re.fullmatch(rf"cl_sc_n(\d+)_d{ll.DRAW}_s42", r["tag"])
            if not m:
                raise SystemExit(f"{nb.name} : unexpected tag {r['tag']}")
            n, k = int(m.group(1)), int(r["fold"])
            if r.get("status") != "complete" or r.get("infer_code") != 0:
                notes.append(f"{nb.name} {r['tag']} fold {k} : status {r.get('status')}, inference {r.get('infer_code')}")
                continue
            rd = nb / "runs" / f"{r['tag']}_fold{k}"
            meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8")) if (rd / "run_meta.json").exists() else {}
            sub = json.loads((rd / "subset.json").read_text(encoding="utf-8")) if (rd / "subset.json").exists() else {}
            arm, want = meta.get("arm") or {}, ll.arm_for(n)
            errors = []
            if meta.get("init_checkpoint") is not None:
                errors.append(f"init_checkpoint {meta.get('init_checkpoint')}")
            bad = [x for x in want if arm.get(x) != want[x]]
            # the long recipe leaves lr to the config (1e-4) and has no warm-up : a recorded value means another recipe
            bad += [x for x in ("lr", "weight_decay") if x not in want and arm.get(x) is not None]
            bad += [x for x in ("warmup_epochs",) if x not in want and arm.get(x, 0) != 0]
            if bad:
                errors.append(f"different arm options {bad}")
            if meta.get("script_sha256") != FT_SHA:
                errors.append(f"ft_train.py different (sha256 {str(meta.get('script_sha256'))[:12]})")
            if meta.get("epochs") != want["epochs"] or int(meta.get("train_seed", -1)) != 42 \
                    or meta.get("n_params") != N_PARAMS:
                errors.append(f"epochs {meta.get('epochs')}, seed {meta.get('train_seed')}, parameters {meta.get('n_params')}")
            if sorted(meta.get("val_patients", [])) != p8_folds[k] or sorted(r.get("held_out", [])) != p8_folds[k]:
                errors.append("held-out cases different from phase 8")
            if meta.get("n_train") != n or sorted(sub.get("train_cases", [])) != sorted(lc.subset(p8_folds, k, n, ll.DRAW)):
                errors.append(f"different subset (n_train {meta.get('n_train')})")
            hist = rd / "history.npz"
            if not hist.exists() or len(np.load(hist)["train_loss"]) != want["epochs"]:
                errors.append("history.npz missing or incomplete")
            if not (nb / "doserad_courbe" / f"fold{k}" / "predictions.zip").exists():
                errors.append("predictions.zip missing")
            if errors:
                raise SystemExit(f"{nb.name} {r['tag']} fold {k} : " + " ; ".join(errors))
            if (k, n) in found:
                raise SystemExit(f"{r['tag']} fold {k} complete in two notebooks")
            found[(k, n)] = nb
    return found, notes


def evaluate(found: dict, out: Path, nproc: str) -> Path:
    stage = out / "_merge"
    stage.mkdir(parents=True, exist_ok=True)
    zp_out, seen = stage / "predictions_courbe_longue.zip", set()
    with zipfile.ZipFile(zp_out, "w", compression=zipfile.ZIP_STORED) as zo:
        for nb in sorted(set(found.values())):
            for zp in sorted(nb.glob("doserad_courbe/fold*/predictions.zip")):
                with zipfile.ZipFile(zp) as zi:
                    for name in zi.namelist():
                        if name.endswith("_ensall.nii.gz") and "/pred_cl_" in name:
                            assert name not in seen, f"mask present twice : {name}"
                            seen.add(name)
                            zo.writestr(name, zi.read(name))
    r = subprocess.run([sys.executable, str(P8 / "scratch_mrlinac" / "eval_scratch.py"), str(zp_out),
                        "courbe_longue_per_case", nproc], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "SCRATCH_EVAL_HOME": str(out), "PYTHONUTF8": "1"})
    if r.returncode:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    return out / "tables" / "courbe_longue_per_case_metrics_long.csv"


def long_table(m: pd.DataFrame, c_long: Path, b2_long: Path, sizes: list) -> pd.DataFrame:
    """case, organ, model (PT / SC / SL), n + metrics ; n = 31 : adapted model (PT) and control B2 (SL)."""
    m = m[(m.member == "ensall") & m.model.str.match(rf"cl_sc_n\d+_d{ll.DRAW}$")].copy()
    m["n"] = m.model.str.extract(r"cl_sc_n(\d+)_")[0].astype(int)
    new = m[COLS + ["n"]].assign(model=SL)
    c = pd.read_csv(c_long)
    c = c[(c.draw == ll.DRAW)]
    old = pd.concat([c[c.arm == "pt"][COLS + ["n"]].assign(model=PT),
                     c[(c.arm == "sc") & (c.n != 31)][COLS + ["n"]].assign(model=SC)])
    b2 = pd.read_csv(b2_long)
    b2 = b2[b2.model == "from scratch"][COLS].assign(n=31, model=SL)
    d = pd.concat([new, old, b2], ignore_index=True)
    d = d[d.n.isin(sizes + [31])]
    for (model, n), x in d.groupby(["model", "n"]):
        assert len(x) == lc.N_CASES * len(ORG) and x.case.nunique() == lc.N_CASES, (model, n, len(x))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("nproc", nargs="?", default="4")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--c-long", default=str(C_LONG))
    ap.add_argument("--b2-long", default=str(B2_LONG))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    tab, fig = out / "tables", out / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    p8_folds = lc.ls.check_folds()
    found, notes = find_runs(Path(a.outputs).resolve(), p8_folds)
    for n_ in notes:
        print("   " + n_)
    miss = [e for e in expected() if e not in found]
    sizes = [n for n in ll.SIZES if not any(e[1] == n for e in miss)]
    for n in ll.SIZES:
        if n not in sizes:
            print(f"SIZE {n} INCOMPLETE ({sum(e[1] == n for e in miss)} missing fold(s)) : "
                  f"no primary analysis for this size (protocol).")
    if not sizes:
        sys.exit(2)

    mpath = Path(a.metrics) if a.metrics else evaluate({e: nb for e, nb in found.items() if e[1] in sizes}, out, a.nproc)
    d = long_table(pd.read_csv(mpath), Path(a.c_long), Path(a.b2_long), sizes)
    d.to_csv(tab / "courbe_longue_long_per_case.csv", index=False)

    # comparisons per size : primary PT - SL ; secondary SL - SC (recipe) and PT - SC (reminder, draw 1)
    rows, gap = [], {}
    for n in sizes + [31]:
        x = d[d.n == n]
        for a_, b_, role in ((SL, PT, "primary"), (SC, SL, "recipe"), (SC, PT, "reminder")):
            if n == 31 and SC in (a_, b_):
                continue
            rr = af.pairs_rows(x, a_, b_, "cv5", "all") + asc.sdsc_rows(x, a_, b_, "cv5", "all")
            rows += [{**r, "n_cases_train": n, "comparison": role} for r in rr]
        pm = x.groupby(["model", "case"]).dsc.mean().unstack(0)
        gap[n] = pm[PT] - pm[SL]
    res = pd.DataFrame(rows)
    pmean = res.scope == "patient-mean DSC (6 OAR)"
    res.insert(0, "role", "secondary")
    prim = pmean & (res.comparison == "primary") & res.n_cases_train.isin(sizes)
    res.loc[prim, "role"] = "primary"
    res.loc[pmean & (res.comparison == "primary") & (res.n_cases_train == 31), "role"] = "reference (adapted - B2, seed 42)"
    res.loc[prim, "p_holm"] = list(s6.holm(res.loc[prim, "p_wilcoxon"].tolist()))
    res.to_csv(tab / "CL_paired.csv", index=False)

    # gap at n - gap at 31 (per patient)
    inter = []
    for n in sizes:
        s6.BASE, s6.OPT = "gap_31", f"gap_{n}"
        r = s6.paired_row(gap[n], gap[31], f"gap n={n} - gap n=31 (patient-mean DSC)", "cv5", "all", np.mean)
        r["gap_31"], r["gap_n"] = r.pop("gap_31"), r.pop(f"gap_{n}")
        inter.append({**r, "n_cases_train": n})
    pd.DataFrame(inter).to_csv(tab / "CL_gap_vs_31.csv", index=False)

    # curve points (one point per model and size : mean over the 39 cases) and failures
    pmd = d.groupby(["model", "n", "case"]).dsc.mean().reset_index()
    pts = pmd.groupby(["model", "n"]).dsc.agg(["mean", "median", "count"]).reset_index()
    pts.to_csv(tab / "CL_curve_points.csv", index=False)
    d["fail"] = (d.dsc < d.organ.map(FAIL)) | (d.empty_pred == 1)
    f = d.groupby(["model", "n", "case"]).fail.any().groupby(["model", "n"]).sum().rename("patients_with_failure")
    f.reset_index().to_csv(tab / "CL_failures.csv", index=False)

    # figure : raw points only (no smoothing, no line between sizes)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fg, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    xs = {n: i for i, n in enumerate(sorted(sizes + [31]))}
    for model, off, mk in ((PT, -0.15, "o"), (SC, 0.0, "s"), (SL, 0.15, "^")):
        p = pts[pts.model == model]
        ax[0].scatter([xs[n] + off for n in p.n], p["mean"], marker=mk, label=model, s=30)
    ax[0].set_xticks(list(xs.values()), [str(n) for n in xs])
    ax[0].set_xlabel("MR-Linac training cases (31 = 31-32 cases : adapted model and control S-long)")
    ax[0].set_ylabel("Mean patient-level DSC, 39 held-out cases")
    ax[0].legend(fontsize=8)
    for n in sorted(gap):
        v = gap[n].values
        ax[1].scatter(np.full(len(v), xs[n]) + np.linspace(-0.15, 0.15, len(v)), v, s=10)
    ax[1].axhline(0, color="grey", lw=0.8, ls="--")
    ax[1].set_xticks(list(xs.values()), [str(n) for n in xs])
    ax[1].set_xlabel("MR-Linac training cases")
    ax[1].set_ylabel("Pre-trained - from scratch (long recipe), patient-level DSC")
    ax[1].set_title("One point per held-out case")
    fg.tight_layout()
    for ext in ("png", "pdf"):
        fg.savefig(fig / f"CL_learning_curve.{ext}", dpi=200)

    cols = ["n_cases_train", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon", "p_holm", "n_better",
            "n_worse"]
    summary = {"sizes_analysed": sizes, "missing_trainings": [list(e) for e in miss],
               "subsets_sha256": lc.subsets_sha256(p8_folds), "primary": res[prim][cols].to_dict("records")}
    (tab / "CL_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 230)
    print(pts.round(4).to_string(index=False))
    print(res[pmean][["role", "comparison"] + cols].round(4).to_string(index=False))
    print(pd.DataFrame(inter)[["n_cases_train", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
