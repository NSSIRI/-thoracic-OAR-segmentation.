# -*- coding: utf-8 -*-
"""Local analysis of experiment C, learning curve (PROTOCOLE_COURBE.md, fixed on 29/11/2026 before any result).
Reuses, without rewriting them : phase8_mrlinac/analyse_ft.py (pairs_rows), analyse_scratch.sdsc_rows, the phase-6
evaluation through scratch_mrlinac/eval_scratch.py, and stats_doserad_opt (paired_row, holm, ORG).

  1. fetched outputs (launch_courbe.py --fetch -> kaggle_outputs/<notebook>/) : every training checked (status, arm =
     launcher arm, epochs, seed, parameters, start checkpoint per arm, held-out cases = phase 8, n_train = n, subset =
     subset recomputed from the seed, history length) ; a size with a missing training -> no primary analysis for it ;
  2. predictions merged (members ensall only) and evaluated -> tables/courbe_per_case_metrics_long.csv ;
  3. 31-32 cases : adapted model of phase 8 (tables/ft5_three_predictions_long.csv) and B1
     (scratch_mrlinac/b1/tables/scratch_four_predictions_long_per_case.csv), reused ;
  4. primary, per size n in {4, 8, 16} : patient-mean DSC over the 6 OAR, mean over the draws per patient,
     "pre-trained - from scratch" (mean paired difference, bootstrap 95 % CI, Wilcoxon), Holm over the 3 sizes ;
     secondary : gain at n - gain at 31 per patient ; per OAR DSC, HD95, Surface-DSC (Holm) ; per draw ; failures ;
     figure with raw points only.
Outputs : aggregated tables in <out>/tables/C_*.csv, C_summary.json, figure in <out>/figures/ ; per-case tables only in
files whose name contains "per_case" (DoseRAD2026, CC BY-NC 4.0 ; git-ignored).

    .venv\\Scripts\\python.exe phase8_mrlinac/courbe_mrlinac/analyse_courbe.py <kaggle_outputs dir> [n_proc]
        [--out DIR] [--metrics <metrics_long csv, skips the evaluation>]
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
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


lc = _load("launch_courbe", HERE / "launch_courbe.py")
asc = _load("analyse_scratch", P8 / "scratch_mrlinac" / "analyse_scratch.py")
af, s6 = asc.af, asc.s6
ORG = s6.ORG
N_PARAMS = 18_796_167
P8_LONG = P8 / "tables" / "ft5_three_predictions_long.csv"
B1_LONG = P8 / "scratch_mrlinac" / "b1" / "tables" / "scratch_four_predictions_long_per_case.csv"
LAB = {"pt": "pre-trained", "sc": "from scratch"}
FAIL = {o: (0.5 if o == "oesophage" else 0.7) for o in ORG}
# ft_train.py of the repository (LF), the one recorded by the phase-8 runs and by B1 / B2 on Kaggle
FT_SHA = __import__("hashlib").sha256((P8 / "ft_train.py").read_bytes()).hexdigest()
assert FT_SHA == json.loads((ROOT / "results/phase8_mrlinac/mrlinac-ft-ft5/runs/ft_ls_s42_fold0/run_meta.json")
                            .read_text(encoding="utf-8"))["script_sha256"], "ft_train.py differs from phase 8"


def expected() -> list:
    return [(key, k, n, d) for key in ("pt", "sc") for k in range(5) for n, ds in lc.SIZES.items() for d in ds]


def find_runs(outputs: Path, p8_folds: dict) -> tuple[dict, list]:
    """(arm, fold, n, draw) -> notebook dir of the complete, checked training ; plus notes."""
    found, notes = {}, []
    for sp in sorted(outputs.glob("*/courbe_summary.json")):
        nb = sp.parent
        for r in json.loads(sp.read_text(encoding="utf-8")):
            if r["tag"].startswith("csmoke_"):
                notes.append(f"{nb.name} {r['tag']} : short trial ignored")
                continue
            m = re.fullmatch(r"c_(pt|sc)_n(\d+)_d(\d+)_s42", r["tag"])
            if not m:
                raise SystemExit(f"{nb.name} : unexpected tag {r['tag']}")
            key, n, d, k = m.group(1), int(m.group(2)), int(m.group(3)), int(r["fold"])
            if r.get("status") != "complete" or r.get("infer_code") != 0:
                notes.append(f"{nb.name} {r['tag']} fold {k} : status {r.get('status')}, inference {r.get('infer_code')}")
                continue
            rd = nb / "runs" / f"{r['tag']}_fold{k}"
            meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8")) if (rd / "run_meta.json").exists() else {}
            sub = json.loads((rd / "subset.json").read_text(encoding="utf-8")) if (rd / "subset.json").exists() else {}
            arm, want = meta.get("arm") or {}, lc.arm_for(key, n)
            errors = []
            init = meta.get("init_checkpoint")
            if key == "pt" and not (init and str(init).replace("\\", "/").endswith(f"opt_ls_s42_fold{k}__best.pt")):
                errors.append(f"init_checkpoint {init}")
            if key == "sc" and init is not None:
                errors.append(f"init_checkpoint {init}")
            bad = [x for x in want if arm.get(x) != want[x]]
            if bad:
                errors.append(f"different arm options {bad}")
            if meta.get("script_sha256") != FT_SHA:
                errors.append(f"ft_train.py different (sha256 {str(meta.get('script_sha256'))[:12]})")
            if meta.get("epochs") != want["epochs"] or int(meta.get("train_seed", -1)) != 42 \
                    or meta.get("n_params") != N_PARAMS:
                errors.append(f"epochs {meta.get('epochs')}, seed {meta.get('train_seed')}, parameters {meta.get('n_params')}")
            if sorted(meta.get("val_patients", [])) != p8_folds[k] or sorted(r.get("held_out", [])) != p8_folds[k]:
                errors.append("held-out cases different from phase 8")
            if meta.get("n_train") != n or sorted(sub.get("train_cases", [])) != sorted(lc.subset(p8_folds, k, n, d)):
                errors.append(f"different subset (n_train {meta.get('n_train')})")
            hist = rd / "history.npz"
            if not hist.exists() or len(np.load(hist)["train_loss"]) != want["epochs"]:
                errors.append("history.npz missing or incomplete")
            if not (nb / "doserad_courbe" / f"fold{k}" / "predictions.zip").exists():
                errors.append("predictions.zip missing")
            if errors:
                raise SystemExit(f"{nb.name} {r['tag']} fold {k} : " + " ; ".join(errors))
            if (key, k, n, d) in found:
                raise SystemExit(f"{r['tag']} fold {k} complete in two notebooks")
            found[(key, k, n, d)] = nb
    return found, notes


def evaluate(found: dict, out: Path, nproc: str) -> Path:
    stage = out / "_merge"
    stage.mkdir(parents=True, exist_ok=True)
    zp_out, seen = stage / "predictions_courbe.zip", set()
    with zipfile.ZipFile(zp_out, "w", compression=zipfile.ZIP_STORED) as zo:
        for nb in sorted(set(found.values())):
            for zp in sorted(nb.glob("doserad_courbe/fold*/predictions.zip")):
                with zipfile.ZipFile(zp) as zi:
                    for name in zi.namelist():
                        if name.endswith("_ensall.nii.gz") and "/pred_c_" in name:
                            assert name not in seen, f"mask present twice : {name}"
                            seen.add(name)
                            zo.writestr(name, zi.read(name))
    r = subprocess.run([sys.executable, str(P8 / "scratch_mrlinac" / "eval_scratch.py"), str(zp_out), "courbe_per_case",
                        nproc], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "SCRATCH_EVAL_HOME": str(out), "PYTHONUTF8": "1"})
    if r.returncode:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    return out / "tables" / "courbe_per_case_metrics_long.csv"


def long_table(m: pd.DataFrame, fold_of: dict, p8_long: Path, b1_long: Path) -> pd.DataFrame:
    """case, organ, arm, n, draw + metrics ; n = 31 for the reused adapted model and B1."""
    m = m[(m.member == "ensall") & m.model.str.match(r"c_(pt|sc)_n\d+_d\d+$")].copy()
    parts = m.model.str.extract(r"c_(pt|sc)_n(\d+)_d(\d+)")
    m["arm"], m["n"], m["draw"] = parts[0], parts[1].astype(int), parts[2].astype(int)
    p8 = pd.read_csv(p8_long)
    b1 = pd.read_csv(b1_long)
    ad = p8[p8.model == "adapted"].assign(arm="pt", n=31, draw=1)
    sc = b1[b1.model == "from scratch"].assign(arm="sc", n=31, draw=1)
    for x in (ad, sc):
        assert len(x) == lc.N_CASES * len(ORG) and set(x.case) == set(fold_of), len(x)
    cols = ["case", "organ", "arm", "n", "draw", "dsc", "hd95_mm", "sdsc_2mm", "recall", "precision", "empty_pred"]
    d = pd.concat([m[cols], ad[cols], sc[cols]], ignore_index=True)
    d["mr_fold"] = d.case.map(fold_of)
    assert d.mr_fold.notna().all()
    return d


def draw_mean(d: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per case, organ and arm : mean over the draws of size n (NaN kept : a NaN draw gives a NaN mean)."""
    x = d[d.n == n]
    g = x.groupby(["arm", "case", "organ"])[["dsc", "hd95_mm", "sdsc_2mm"]].agg(lambda s: s.mean(skipna=False))
    g = g.reset_index()
    g["model"] = g.arm.map(LAB) + f" n={n}"
    return g


def patient_mean(g: pd.DataFrame) -> pd.DataFrame:
    return g.groupby(["arm", "case"]).dsc.mean().unstack(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs")
    ap.add_argument("nproc", nargs="?", default="4")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--p8-long", default=str(P8_LONG))
    ap.add_argument("--b1-long", default=str(B1_LONG))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    tab, fig = out / "tables", out / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    p8_folds = lc.ls.check_folds()
    p8 = pd.read_csv(a.p8_long)
    fold_of = p8.drop_duplicates("case").set_index("case").mr_fold.astype(int).to_dict()
    assert {k: sorted(c for c, f in fold_of.items() if f == k) for k in range(5)} == p8_folds, "mr_fold != phase 8 folds"

    found, notes = find_runs(Path(a.outputs).resolve(), p8_folds)
    for n_ in notes:
        print("   " + n_)
    miss = [e for e in expected() if e not in found]
    sizes = [n for n in lc.SIZES if not any(e[2] == n for e in miss)]
    for n in lc.SIZES:
        if n not in sizes:
            print(f"SIZE {n} INCOMPLETE ({sum(e[2] == n for e in miss)} missing training(s)) : "
                  f"no primary analysis for this size (protocol).")
    if not sizes:
        sys.exit(2)

    mpath = Path(a.metrics) if a.metrics else evaluate({e: nb for e, nb in found.items() if e[2] in sizes}, out, a.nproc)
    d = long_table(pd.read_csv(mpath), fold_of, Path(a.p8_long), Path(a.b1_long))
    d = d[d.n.isin(sizes + [31])]
    for (key, k, n, dr) in [e for e in expected() if e[2] in sizes]:
        x = d[(d.arm == key) & (d.n == n) & (d.draw == dr) & (d.mr_fold == k)]
        assert len(x) == len(p8_folds[k]) * len(ORG), (key, k, n, dr, len(x))
    d.to_csv(tab / "courbe_long_per_case.csv", index=False)

    # primary and per-OAR comparisons, per size
    rows, gains = [], {}
    for n in sizes + [31]:
        g = draw_mean(d, n)
        a_, b_ = f"{LAB['sc']} n={n}", f"{LAB['pt']} n={n}"
        x = g.rename(columns={})[["case", "organ", "model", "dsc", "hd95_mm", "sdsc_2mm"]]
        rows += [{**r, "n": n} for r in af.pairs_rows(x, a_, b_, "cv5", "all") + asc.sdsc_rows(x, a_, b_, "cv5", "all")]
        pm = patient_mean(g)
        gains[n] = pm["pt"] - pm["sc"]
    res = pd.DataFrame(rows)
    res.insert(0, "role", "secondary")
    prim = (res.scope == "patient-mean DSC (6 OAR)") & res.n.isin(sizes)
    res.loc[prim, "role"] = "primary"
    res.loc[(res.scope == "patient-mean DSC (6 OAR)") & (res.n == 31), "role"] = "reference (phase 8 adapted - B1)"
    ph = s6.holm(res.loc[prim, "p_wilcoxon"].tolist())
    res.loc[prim, "p_holm"] = list(ph)
    res.to_csv(tab / "C_paired.csv", index=False)

    # gain at n - gain at 31 (per patient)
    inter = []
    for n in sizes:
        s6.BASE, s6.OPT = "gain_31", f"gain_{n}"
        r = s6.paired_row(gains[n], gains[31], f"gain n={n} - gain n=31 (patient-mean DSC)", "cv5", "all", np.mean)
        r["gain_31"], r[f"gain_n"] = r.pop("gain_31"), r.pop(f"gain_{n}")
        inter.append({**r, "n": n, "role": "secondary" if n != 4 else "secondary (pre-declared : 4 vs 31)"})
    pd.DataFrame(inter).to_csv(tab / "C_gain_vs_31.csv", index=False)

    # per draw and curve points (one point per arm, size and draw : mean over the 39 cases)
    pmd = d.groupby(["arm", "n", "draw", "case"]).dsc.mean().reset_index()
    pts = pmd.groupby(["arm", "n", "draw"]).dsc.agg(["mean", "median", "count"]).reset_index()
    pts.to_csv(tab / "C_curve_points.csv", index=False)
    per_draw = []
    for n in sizes:
        for dr in lc.SIZES[n]:
            x = pmd[(pmd.n == n) & (pmd.draw == dr)].pivot(index="case", columns="arm", values="dsc")
            s6.BASE, s6.OPT = "sc", "pt"
            r = s6.paired_row(x["pt"], x["sc"], "patient-mean DSC (6 OAR)", "cv5", f"n={n} draw {dr}", np.mean)
            per_draw.append({**r, "n": n, "draw": dr})
    pd.DataFrame(per_draw).to_csv(tab / "C_per_draw.csv", index=False)

    # failures (per arm, size and draw)
    d["fail"] = (d.dsc < d.organ.map(FAIL)) | (d.empty_pred == 1)
    f = d.groupby(["arm", "n", "draw", "case"]).fail.any().groupby(["arm", "n", "draw"]).sum().rename("patients_with_failure")
    f.reset_index().to_csv(tab / "C_failures.csv", index=False)

    # figure : raw points only (no smoothing, no line between sizes)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fg, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    xs = {n: i for i, n in enumerate(sorted(sizes + [31]))}
    for key, off, mk in (("pt", -0.1, "o"), ("sc", 0.1, "s")):
        p = pts[pts.arm == key]
        ax[0].scatter([xs[n] + off for n in p.n], p["mean"], marker=mk, label=LAB[key], s=30)
    ax[0].set_xticks(list(xs.values()), [str(n) for n in xs])
    ax[0].set_xlabel("MR-Linac training cases (31 = 31-32 cases, phase 8 adapted and B1)")
    ax[0].set_ylabel("Mean patient-level DSC, 39 held-out cases")
    ax[0].set_title("One point per arm, size and draw")
    ax[0].legend()
    for n in sorted(gains):
        v = gains[n].values
        ax[1].scatter(np.full(len(v), xs[n]) + np.linspace(-0.15, 0.15, len(v)), v, s=10)
    ax[1].axhline(0, color="grey", lw=0.8, ls="--")
    ax[1].set_xticks(list(xs.values()), [str(n) for n in xs])
    ax[1].set_xlabel("MR-Linac training cases")
    ax[1].set_ylabel("Pre-trained - from scratch, patient-level DSC")
    ax[1].set_title("One point per held-out case (mean over draws)")
    fg.tight_layout()
    for ext in ("png", "pdf"):
        fg.savefig(fig / f"C_learning_curve.{ext}", dpi=200)

    summary = {"sizes_analysed": sizes, "missing_trainings": [list(e) for e in miss],
               "subsets_sha256": lc.subsets_sha256(p8_folds),
               "primary": res[prim][["n", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon", "p_holm",
                                     "n_better", "n_worse"]].to_dict("records")}
    (tab / "C_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 230)
    print(pts.round(4).to_string(index=False))
    print(res[res.scope == "patient-mean DSC (6 OAR)"][["role", "n", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi",
                                                        "p_wilcoxon", "p_holm", "n_better", "n_worse"]].round(4).to_string(index=False))
    print(pd.DataFrame(inter)[["n", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
