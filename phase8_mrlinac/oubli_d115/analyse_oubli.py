# -*- coding: utf-8 -*-
"""Phase 8 - forgetting on D115 : SegResNet adapted to MR-Linac (ft_ls, phase 8) against its own start model (opt_ls,
phase 6), same 115 diagnostic patients, each evaluated by the models of the internal fold in which it is in
validation (protocol in oubli_kaggle.py). Plan fixed on 26/11/2026, before any result. Local, after the Kaggle run.

  V. version guard (mandatory, blocks everything) : for each fold, runs_oubli/ft_ls_s42_fold<k>/run_meta.json must
     exist and equal the local copy of the phase-8 run_meta (only val_patients restaged) ; the status.json read in the
     session (run_info.json, staged[k].adapted_status) must equal the local status.json of phase 8 ; the sha256 of the
     start checkpoint must equal that of the phase-6 checkpoint (phase6_segresnet_opt/doserad/_weights/...) ;
  E. versions : python, numpy, scipy, torch, monai, nibabel, GPU, driver of the session (oubli_eval/env.json,
     nvidia-smi of run_info.json) against the env.json of the 5 phase-6 runs seg6opt-ls-f* (O0_versions.csv, summary) ;
  0. control : the start model re-evaluated in the oubli session ("start_reeval") against the phase-6 metrics
     (results/phase6_segresnet_opt/*/seg6opt-ls-f<k>/ablation_eval/metrics_long.csv, same patient / organ / grid) ;
     maximal absolute difference over every metric column, threshold 1e-6. RULE fixed before the run (README_OUBLI.md) :
       passes -> PRIMARY analysis (tables/, figures/) ;
       fails  -> NO primary conclusion (O0_control_ECHEC.txt, O_summary.json : primary = null) ; diagnosis by the
                 version comparison ; SECONDARY analysis, labelled as such (tables/secondaire_controle_echoue/,
                 figures/secondaire_controle_echoue/, column "analysis") : adapted vs start re-evaluated in the same
                 session (same environment for both arms), the control differences reported next to it ; exit code 1 ;
  1. forgetting = adapted - start, unit = patient (n = 115), native grid, with the functions of
     phase6_segresnet_opt/analyse/analyse_final.py (D115 statistics of phase 6 : percentile bootstrap, 10 000
     resamples, seed 20261117 ; Wilcoxon signed-rank, exact when possible ; Holm over the 6 OAR) ; the bootstrap CI is
     also given with the seed of the phase-8 statistics (stats_doserad_opt.py, 20261116 ; same code) :
       primary   : patient-mean DSC over the 6 OAR, mean paired difference, 95 % CI, Wilcoxon ;
       per OAR   : DSC, HD95 (mm) and Surface-DSC 2 mm, medians, median of the paired differences, CI, Wilcoxon, Holm ;
                   n per row (HD95 : patients where both predictions are non-empty ; n_excluded_nan = the others) ;
  2. failures with the thresholds of the manuscript (DSC < 0.7 ; < 0.5 for the oesophagus ; or empty prediction),
     exact McNemar test as in phase 6 ; patients with at least one failure ;
     1 and 2 for every subset of analyse_final.py : all folds, and without fold 0 (used to choose the phase-6 recipe) ;
  3. per fold : the primary criterion on the 23 patients of each fold ;
  4. figure : DSC per patient, start vs adapted, one panel per OAR (raw points, counts written, points outside the
     axes counted).
Writes tables/O0_control.csv, O0_versions.csv, O0_version_guard.csv, O1_descriptive.csv, O2_paired.csv,
O3_failures.csv, O4_per_fold.csv, O_summary.json, figures/O_scatter_per_organ.png|pdf, figures/O_point_counts.csv.

    .venv\\Scripts\\python.exe phase8_mrlinac/oubli_d115/analyse_oubli.py [<notebook outputs folder> [<output folder>]]
(defaults : kaggle_output/mrlinac-oubli-d115 and this folder)
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RES = HERE / "kaggle_output" / "mrlinac-oubli-d115"
REF_GLOB = "results/phase6_segresnet_opt/*/seg6opt-ls-f{k}/ablation_eval/metrics_long.csv"   # = analyse_final.PAT["opt"]
P6_ENV_GLOB = "results/phase6_segresnet_opt/*/seg6opt-ls-f{k}/ablation_eval/env.json"
FT5_LOCAL = "results/phase8_mrlinac/mrlinac-ft-ft5/runs/ft_ls_s42_fold{k}"                    # local copy, phase 8
START_LOCAL = "phase6_segresnet_opt/doserad/_weights/_dl_opt_ls_s42_fold{k}/runs/opt_ls_s42_fold{k}/best.pt"  # phase 6
TOL = 1e-6
START, ADAPTED = "start_reeval", "adapted"
METRICS = ["dsc", "iou", "precision", "recall", "hd95_mm", "hdmax_mm", "assd_mm", "sdsc_2mm", "vol_gt_ml",
           "vol_pred_ml", "vol_diff_ml", "vol_rel_err", "empty_gt", "empty_pred", "hd95_vox", "sdsc_2vox",
           "dsc_legacy", "iou_legacy", "hd95_legacy_vox", "sdsc_legacy_2vox"]
VERSION_KEYS = ("python", "numpy", "scipy", "torch", "monai", "nibabel", "gpu", "driver")
SUB_ALL, SUB_NO0 = "all folds", "without fold 0 (recipe chosen on it)"        # = subsets of analyse_final.py
PRIMARY = "principale"
SECONDARY = ("SECONDAIRE - controle a 1e-6 echoue : adapte contre depart reevalue dans la meme session "
             "(meme environnement pour les deux bras) ; aucune conclusion principale")
SEC_DIR = "secondaire_controle_echoue"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


af = _load("analyse_final_p6", ROOT / "phase6_segresnet_opt/analyse/analyse_final.py")     # D115 statistics, phase 6
s8 = _load("stats_doserad_opt_p8", ROOT / "phase6_segresnet_opt/doserad/stats_doserad_opt.py")  # used by phase 8
ORG, FAIL = af.ORG, af.FAIL
assert af.PAT["opt"] + "/metrics_long.csv" == REF_GLOB        # same phase-6 files as analyse_final.py


class ControlError(SystemExit):
    """Control at 1e-6 failed : blocks the primary analysis only (table = control table)."""

    def __init__(self, msg, table: pd.DataFrame | None = None, missing: int = 0):
        super().__init__(msg)
        self.table, self.missing = table, missing


class VersionError(SystemExit):
    """Version guard failed (models or files differ from phase 6 / phase 8) : blocks every analysis."""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_reference(root: Path = ROOT, folds=range(5)) -> pd.DataFrame:
    out = []
    for k in folds:
        g = glob.glob(str(root / REF_GLOB.format(k=k)))
        if len(g) != 1:
            raise SystemExit(f"phase-6 metrics of fold {k} : {len(g)} files ({REF_GLOB.format(k=k)})")
        m = pd.read_csv(g[0])
        out.append(m[m.variant == "segresnet_6oar_opt_ls"])
    return pd.concat(out, ignore_index=True)


def control(d: pd.DataFrame, ref: pd.DataFrame, tol: float = TOL) -> pd.DataFrame:
    """start_reeval vs phase 6, per metric and grid ; raises ControlError (with the table) if any |diff| >= tol or a
    row is missing."""
    s = d[d.model == START]
    key = ["fold", "patient_id", "organ", "space"]
    cols = [c for c in METRICS if c in s.columns and c in ref.columns]
    j = s.merge(ref, on=key, how="left", suffixes=("", "_p6"), indicator=True)
    missing = int((j._merge != "both").sum())
    rows = []
    for space in sorted(j.space.unique()):
        x = j[(j.space == space) & (j._merge == "both")]
        for c in cols:
            a, b = x[c].astype(float).values, x[f"{c}_p6"].astype(float).values
            nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
            both = ~np.isnan(a) & ~np.isnan(b)
            mx = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
            rows.append({"space": space, "metric": c, "n": len(x), "max_abs_diff": mx, "nan_mismatch": nan_mismatch,
                         "ok": bool(mx < tol and nan_mismatch == 0)})
    out = pd.DataFrame(rows)
    out.attrs["missing"] = missing
    if missing or not out.ok.all():
        bad = out[~out.ok]
        raise ControlError(
            "CONTROL FAILED : the re-evaluation of the start model does not reproduce the phase-6 metrics "
            f"(threshold {tol:g}) ; {missing} rows without a match ; worst differences :\n"
            + bad.sort_values("max_abs_diff", ascending=False).head(10).to_string(index=False)
            + "\nNo primary conclusion (rule fixed before the run, README_OUBLI.md) : diagnosis by the "
              "comparison of the versions (O0_versions.csv) ; labelled secondary analysis only.",
            table=out, missing=missing)
    return out


def check_model_versions(res: Path, info: dict, splits: list, root: Path = ROOT, folds=range(5)) -> pd.DataFrame:
    """Mandatory version guard (no silent skip) : staged run_meta = phase 8, status.json = phase 8, start sha256 =
    phase 6. Raises VersionError listing every problem."""
    staged = {int(s["fold"]): s for s in (info.get("staged") or [])}
    rows, problems = [], []
    for k in folds:
        r = {"fold": k}
        p = res / "runs_oubli" / f"ft_ls_s42_fold{k}" / "run_meta.json"
        loc = root / FT5_LOCAL.format(k=k)
        if not p.exists():
            problems.append(f"fold {k} : {p} missing (output not fetched ?)")
            r["run_meta_ok"] = False
        else:
            a = json.loads(p.read_text(encoding="utf-8"))
            b = json.loads((loc / "run_meta.json").read_text(encoding="utf-8"))
            r["run_meta_ok"] = bool(
                a.get("mrlinac_val_patients") == b["val_patients"] and a.get("val_patients") == splits[k]["val"]
                and {x: y for x, y in a.items() if x not in ("val_patients", "mrlinac_val_patients", "oubli_note")}
                == {x: y for x, y in b.items() if x != "val_patients"})
            if not r["run_meta_ok"]:
                problems.append(f"fold {k} : run_meta of the adapted model different from phase 8")
        s = staged.get(k)
        if s is None:
            problems.append(f"fold {k} : missing from run_info.json (staged)")
            r["status_ok"] = r["start_sha256_ok"] = False
        else:
            st = json.loads((loc / "status.json").read_text(encoding="utf-8"))
            r["status_ok"] = s.get("adapted_status") == st
            r["best_val_dsc_session"] = (s.get("adapted_status") or {}).get("best_val_dsc")
            r["best_val_dsc_phase8"] = st.get("best_val_dsc")
            if not r["status_ok"]:
                problems.append(f"fold {k} : status.json of the adapted model different from the local copy of phase 8")
            ck = root / START_LOCAL.format(k=k)
            if not ck.exists():
                problems.append(f"fold {k} : local start checkpoint missing ({ck})")
                r["start_sha256_ok"] = False
            else:
                r["start_sha256_ok"] = s.get("start_sha256") == sha256(ck)
                if not r["start_sha256_ok"]:
                    problems.append(f"fold {k} : sha256 of the start checkpoint different from phase 6")
            r["start_sha256"], r["adapted_sha256"] = s.get("start_sha256"), s.get("adapted_sha256")
        rows.append(r)
    if problems:
        raise VersionError("VERSION GUARD FAILED : no analysis.\n" + "\n".join(problems))
    return pd.DataFrame(rows)


def compare_env(res: Path, info: dict, root: Path = ROOT, folds=range(5)) -> list:
    """Versions of the oubli session (oubli_eval/env.json, nvidia-smi of run_info.json) against the env.json of the
    phase-6 runs seg6opt-ls-f* ; a value not recorded is reported as None, never guessed."""
    pe = res / "oubli_eval" / "env.json"
    oub = dict(json.loads(pe.read_text(encoding="utf-8")) if pe.exists() else (info.get("eval_env") or {}))
    smi = (info.get("nvidia_smi") or "").strip().splitlines()
    oub["driver"] = smi[0].split(",")[-1].strip() if smi and smi[0].count(",") >= 2 else None
    p6 = {}
    for k in folds:
        g = glob.glob(str(root / P6_ENV_GLOB.format(k=k)))
        if len(g) != 1:
            raise SystemExit(f"phase-6 env.json of fold {k} : {len(g)} files ({P6_ENV_GLOB.format(k=k)})")
        p6[k] = json.loads(Path(g[0]).read_text(encoding="utf-8"))
    rows = []
    for key in VERSION_KEYS:
        v6 = {k: p6[k].get(key) for k in folds}
        vo = oub.get(key)
        known = vo is not None and all(v is not None for v in v6.values())
        uniq = sorted({str(v) for v in v6.values()})
        rows.append({"key": key, "phase6": uniq[0] if len(uniq) == 1 else json.dumps({str(k): v for k, v in v6.items()}),
                     "oubli": vo, "identical": (all(str(v) == str(vo) for v in v6.values()) if known else None),
                     "note": "" if known else ("non enregistre dans env.json de la phase 6" if vo is not None
                                               else "non enregistre dans la session de l'oubli")})
    return rows


def paired_row(a: pd.Series, b: pd.Series, stat, hib=True, **extra) -> dict:
    """analyse_final.paired (seed 20261117) + bootstrap CI with the phase-8 seed (stats_doserad_opt, 20261116) ;
    n = patients with both values (HD95 : both predictions non-empty), n_excluded_nan = the others."""
    r = af.paired(a, b, stat, hib)
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    n_total = len(j)
    j = j.dropna()
    lo8, hi8 = s8.boot_ci((j.a - j.b).values, stat)
    n = r.pop("n")
    r = {**extra, "n": n, "n_excluded_nan": n_total - n, "start": r.pop("baseline"), "adapted": r.pop("optimised"),
         "diff_adapted_minus_start": r.pop("paired_diff"), **r, "ci95_lo_seed_p8": lo8, "ci95_hi_seed_p8": hi8}
    return r


def failures(S: pd.DataFrame, A: pd.DataFrame, ids, subset: str) -> list:
    """Failure table (thresholds of the manuscript), exact McNemar, for the patients ids (as analyse_final.py F3)."""
    fr = []
    anyS = pd.Series(False, index=sorted(ids))
    anyA = pd.Series(False, index=sorted(ids))
    for o in ORG:
        thr = FAIL.get(o, 0.7)
        fs = S[(S.organ == o) & S.patient_id.isin(ids)].set_index("patient_id")
        fa = A[(A.organ == o) & A.patient_id.isin(ids)].set_index("patient_id")
        xs = (fs.dsc < thr) | (fs.empty_pred == 1)
        xa = ((fa.dsc < thr) | (fa.empty_pred == 1))[xs.index]
        anyS, anyA = anyS | xs.reindex(anyS.index, fill_value=False), anyA | xa.reindex(anyA.index, fill_value=False)
        only_s, only_a = int((xs & ~xa).sum()), int((~xs & xa).sum())
        p = binomtest(min(only_s, only_a), only_s + only_a, 0.5).pvalue if only_s + only_a else 1.0
        fr.append({"subset": subset, "organ": o, "threshold": thr, "n": len(xs), "failures_start": int(xs.sum()),
                   "failures_adapted": int(xa.sum()), "only_start": only_s, "only_adapted": only_a,
                   "p_mcnemar_exact": float(p), "empty_start": int(fs.empty_pred.sum()),
                   "empty_adapted": int(fa.empty_pred.sum())})
    fr.append({"subset": subset, "organ": "patients with >= 1 failure", "n": len(anyS),
               "failures_start": int(anyS.sum()), "failures_adapted": int(anyA.sum()),
               "only_start": int((anyS & ~anyA).sum()), "only_adapted": int((~anyS & anyA).sum())})
    return fr


def analyse(d: pd.DataFrame) -> dict:
    """d : metrics_long_oubli rows (both models, native grid used). Returns the tables (DataFrames) and a summary."""
    n = d[d.space == "native"].copy()
    assert set(n.model) == {START, ADAPTED}, set(n.model)
    for m in (START, ADAPTED):
        x = n[n.model == m]
        assert x.groupby("patient_id").organ.nunique().eq(6).all() and not x.duplicated(["patient_id", "organ"]).any(), m
    assert set(n[n.model == START].patient_id) == set(n[n.model == ADAPTED].patient_id)
    fold_of = n.drop_duplicates("patient_id").set_index("patient_id").fold.astype(int)
    S, A = n[n.model == START], n[n.model == ADAPTED]
    pmS, pmA = S.groupby("patient_id").dsc.mean(), A.groupby("patient_id").dsc.mean()

    # as in analyse_final.py : every analysis also without fold 0 (used to choose the phase-6 recipe : selection bias)
    folds = sorted(fold_of.unique())
    subsets = {SUB_ALL: folds, SUB_NO0: [k for k in folds if k != 0]}
    rows, fr = [], []
    for sname, fl in subsets.items():
        if not fl or (sname == SUB_NO0 and fl == folds):
            continue
        ids = fold_of[fold_of.isin(fl)].index
        rows.append(paired_row(pmA[ids], pmS[ids], np.mean, subset=sname, metric="patient-mean DSC (6 OAR)",
                               organ="all", statistic="mean", p_holm=np.nan))
        for metric, col, hib in (("DSC", "dsc", True), ("HD95 mm", "hd95_mm", False),
                                 ("Surface-DSC 2 mm", "sdsc_2mm", True)):
            block = [paired_row(A[(A.organ == o) & A.patient_id.isin(ids)].set_index("patient_id")[col],
                                S[(S.organ == o) & S.patient_id.isin(ids)].set_index("patient_id")[col],
                                np.median, hib, subset=sname, metric=metric, organ=o, statistic="median")
                     for o in ORG]
            for r, ph in zip(block, af.holm([r["p_wilcoxon"] for r in block])):
                r["p_holm"] = float(ph)
            rows += block
        fr += failures(S, A, ids, sname)
    O2, O3 = pd.DataFrame(rows), pd.DataFrame(fr)

    desc = []
    for m, x in ((START, S), (ADAPTED, A)):
        for o in ORG:
            y = x[x.organ == o]
            desc.append({"model": m, "organ": o, "n": len(y), "dsc_median": y.dsc.median(), "dsc_mean": y.dsc.mean(),
                         "hd95_n": int(y.hd95_mm.notna().sum()), "hd95_median": y.hd95_mm.median(),
                         "sdsc_2mm_median": y.sdsc_2mm.median(),
                         "recall_median": y.recall.median(), "precision_median": y.precision.median(),
                         "vol_rel_err_median": y.vol_rel_err.median(), "empty_pred": int(y.empty_pred.sum())})
        desc.append({"model": m, "organ": "patient-mean DSC (6 OAR)", "n": int(x.patient_id.nunique()),
                     "dsc_median": x.groupby("patient_id").dsc.mean().median(),
                     "dsc_mean": x.groupby("patient_id").dsc.mean().mean()})
    O1 = pd.DataFrame(desc)

    pf = []
    for k in folds:
        ids = fold_of[fold_of == k].index
        r = paired_row(pmA[ids], pmS[ids], np.mean, fold=int(k), metric="patient-mean DSC (6 OAR)")
        fails = O3_fold(S[S.patient_id.isin(ids)], A[A.patient_id.isin(ids)])
        pf.append({**r, **fails})
    O4 = pd.DataFrame(pf)

    def crit(sub):
        p = O2[(O2.subset == sub) & (O2.organ == "all")].iloc[0]
        return {k: (p[k] if k == "p_method" else float(p[k]))
                for k in ("n", "start", "adapted", "diff_adapted_minus_start", "ci95_lo", "ci95_hi", "p_wilcoxon",
                          "p_method", "n_better", "n_worse", "ci95_lo_seed_p8", "ci95_hi_seed_p8")}
    summary = {"n_patients": int(crit(SUB_ALL)["n"]), "primary": crit(SUB_ALL)}
    if (O2.subset == SUB_NO0).any():
        summary["primary_without_fold0"] = crit(SUB_NO0)
    for sub in O3.subset.unique():
        f = O3[(O3.subset == sub) & (O3.organ == "patients with >= 1 failure")].iloc[0]
        summary.setdefault("patients_with_failure", {})[sub] = {"start": int(f.failures_start),
                                                                "adapted": int(f.failures_adapted), "n": int(f.n)}
    return {"O1": O1, "O2": O2, "O3": O3, "O4": O4, "summary": summary, "S": S, "A": A}


def O3_fold(S: pd.DataFrame, A: pd.DataFrame) -> dict:
    out = {}
    for m, x in (("start", S), ("adapted", A)):
        f = pd.Series(False, index=sorted(x.patient_id.unique()))
        for o in ORG:
            y = x[x.organ == o].set_index("patient_id")
            f = f | ((y.dsc < FAIL.get(o, 0.7)) | (y.empty_pred == 1)).reindex(f.index, fill_value=False)
        out[f"patients_with_failure_{m}"] = int(f.sum())
    return out


def figure(S: pd.DataFrame, A: pd.DataFrame, path_stem: Path, label: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.6))
    cnt = []
    for ax, o in zip(axs.ravel(), ORG):
        x = S[S.organ == o].set_index("patient_id").dsc
        y = A[A.organ == o].set_index("patient_id").dsc.loc[x.index]
        lo_, hi_ = max(0.0, min(x.min(), y.min()) - 0.02), min(1.0, max(x.max(), y.max()) + 0.02)
        ax.plot([lo_, hi_], [lo_, hi_], color="grey", lw=0.8, ls="--")
        ax.scatter(x, y, s=16, color="#1f77b4", linewidths=0)
        ax.set(xlim=(lo_, hi_), ylim=(lo_, hi_), xlabel="DSC, start model (phase 6)", ylabel="DSC, adapted to MR-Linac")
        ax.set_aspect("equal")
        ax.set_title(f"{af.NAMES[o]} : {int((y > x + 1e-9).sum())} above, {int((y < x - 1e-9).sum())} below", fontsize=9)
        both = x.notna().values & y.notna().values
        xv, yv = x.values[both], y.values[both]
        outside = int(((xv < lo_) | (xv > hi_) | (yv < lo_) | (yv > hi_)).sum())
        cnt.append({"panel": o, "n_points": len(x), "n_nan": int(x.isna().sum() + y.isna().sum()),
                    "n_plotted": int(both.sum()), "outside_axes": outside})
    fig.suptitle((f"{label}\n" if label else "")
                 + f"D115 diagnostic MRI (n = {S.patient_id.nunique()} patients, internal validation folds) : "
                 "one point per patient, native grid", fontsize=10)
    fig.tight_layout()
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(cnt).to_csv(path_stem.parent / "O_point_counts.csv", index=False)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    res = Path(argv[0]).resolve() if argv else DEFAULT_RES
    base = Path(argv[1]).resolve() if len(argv) > 1 else HERE          # 2nd argument : output folder (tests)
    TAB, FIG = base / "tables", base / "figures"
    d = pd.read_csv(res / "metrics_long_oubli.csv")
    info = json.loads((res / "run_info.json").read_text(encoding="utf-8"))
    if info.get("problems"):
        raise SystemExit(f"incomplete run : {info['problems']}")
    splits = json.loads((res / "oubli_eval" / "splits.json").read_text(encoding="utf-8"))
    for k in range(5):
        ref_split = Path(glob.glob(str(ROOT / REF_GLOB.format(k=k).replace("metrics_long.csv", "splits.json")))[0])
        assert splits == json.loads(ref_split.read_text(encoding="utf-8")), \
            f"folds of the session different from those of phase 6 ({ref_split})"
        for m in (START, ADAPTED):
            got = sorted(d[(d.model == m) & (d.fold == k) & (d.space == "native")].patient_id.unique())
            assert got == sorted(splits[k]["val"]), (m, k, len(got))
    TAB.mkdir(parents=True, exist_ok=True)
    try:
        guard = check_model_versions(res, info, splits)
    except VersionError as e:
        (TAB / "O0_version_ECHEC.txt").write_text(str(e), encoding="utf-8")
        raise
    guard.to_csv(TAB / "O0_version_guard.csv", index=False)
    versions = compare_env(res, info)
    pd.DataFrame(versions).to_csv(TAB / "O0_versions.csv", index=False)
    try:
        O0, passed, err = control(d, load_reference()), True, None
    except ControlError as e:
        O0, passed, err = e.table, False, e
        (TAB / "O0_control_ECHEC.txt").write_text(str(e), encoding="utf-8")
    O0.to_csv(TAB / "O0_control.csv", index=False)
    ctrl = {"passed": passed, "tol": TOL, "max_abs_diff": float(O0.max_abs_diff.max()),
            "missing_rows": int(O0.attrs.get("missing", 0) if err is None else err.missing),
            "nan_mismatch": int(O0.nan_mismatch.sum()),
            "failed_metrics": O0[~O0.ok].sort_values("max_abs_diff", ascending=False)
            [["space", "metric", "max_abs_diff", "nan_mismatch"]].to_dict("records")}
    print(f"CONTROL {'OK' if passed else 'FAILED'} : maximal difference {ctrl['max_abs_diff']:.3g} (threshold {TOL:g}) over "
          f"{len(O0)} metrics x grids ; {ctrl['missing_rows']} rows without a match")
    print(pd.DataFrame(versions).to_string(index=False))

    r = analyse(d)
    label = PRIMARY if passed else SECONDARY
    out_tab, out_fig = (TAB, FIG) if passed else (TAB / SEC_DIR, FIG / SEC_DIR)
    out_tab.mkdir(parents=True, exist_ok=True)
    for k, name in (("O1", "descriptive"), ("O2", "paired"), ("O3", "failures"), ("O4", "per_fold")):
        r[k].insert(0, "analysis", label)
        r[k].to_csv(out_tab / f"{k}_{name}.csv", index=False)
    common = {"analysis": label, "control": ctrl, "versions_phase6_vs_oubli": versions,
              "version_guard": guard.to_dict("records"),
              "run_info": {k: info.get(k) for k in ("gpu", "torch", "monai", "python", "nvidia_smi", "durations_s",
                                                     "repo_commit", "eval_ablation_sha256")}}
    if passed:
        summary = {**r["summary"], **common, "control_max_abs_diff": ctrl["max_abs_diff"]}
    else:
        summary = {"primary": None, "conclusion_principale": "aucune : controle a 1e-6 echoue (regle fixee avant le run)",
                   **common, "secondary": {**r["summary"], "tables": f"tables/{SEC_DIR}/",
                                           "control_max_abs_diff": ctrl["max_abs_diff"]}}
    (TAB / "O_summary.json").write_text(json.dumps(summary, indent=1, default=float, ensure_ascii=False),
                                        encoding="utf-8")
    figure(r["S"], r["A"], out_fig / "O_scatter_per_organ", "" if passed else "SECONDARY ANALYSIS (control failed)")
    pd.set_option("display.width", 240)
    print(f"ANALYSIS {label}")
    print(r["O2"].drop(columns="analysis").round(4).to_string(index=False))
    print(r["O3"].drop(columns="analysis").to_string(index=False))
    print(r["O4"].drop(columns="analysis").round(4).to_string(index=False))
    if not passed:
        raise ControlError(f"CONTROL FAILED : no primary conclusion ; labelled secondary analysis in "
                           f"{out_tab} (maximal difference {ctrl['max_abs_diff']:.3g}, threshold {TOL:g})",
                           table=O0, missing=ctrl["missing_rows"])
    return summary


if __name__ == "__main__":
    main()
