# -*- coding: utf-8 -*-
"""Local analysis of experiment N, nnU-Net from scratch on the MR-Linac cases (PROTOCOLE_NNUNET.md, fixed on 05/12/2026
before any result). Written before the outputs of the five full notebooks exist. Reuses, without rewriting them : the
shared evaluation (phase6_segresnet_opt/doserad/eval_doserad_opt.py, as for the public model), analyse_ft.pairs_rows,
analyse_scratch.sdsc_rows and stats_doserad_opt (paired_row, holm, ORG).

  1. fetched outputs (launch_nnunet.py --fetch) : every fold checked (status, trainer = launcher trainer, nnunetv2
     version, mode all, final checkpoint, held-out and training cases = phase 8, number of epochs and of predictions) ;
     a missing fold -> no analysis (the 39 cases are needed) ;
  2. predictions packed as cases/<case>/pred_nnunet_ensall.nii.gz and evaluated ;
  3. primary : patient-mean DSC over the 6 OAR, adapted model - nnU-Net (mean paired difference, bootstrap 95 % CI,
     Wilcoxon) ; secondary : control S-long (B2) - nnU-Net ; per OAR DSC, HD95, Surface-DSC (Holm) ; failures.
Outputs : <out>/tables/N_paired.csv, N_summary.json ; per-case tables only in files whose name contains "per_case".

    .venv\\Scripts\\python.exe phase8_mrlinac/nnunet_mrlinac/analyse_nnunet.py [n_proc] [--outputs DIR] [--out DIR]
"""
import argparse
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P8 = HERE.parent
ROOT = P8.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NN, AD, SL = "nnU-Net, from scratch", "adapted", "from scratch, long recipe (S-long)"
P8_LONG = P8 / "tables" / "ft5_three_predictions_long.csv"
B2_LONG = P8 / "scratch_mrlinac" / "b2" / "tables" / "scratch_four_predictions_long_per_case.csv"


def pack(preds: Path, z: Path, cases: list) -> Path:
    """Layout read by the shared evaluation. Every case must have its prediction (a missing one stops the analysis)."""
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zo:
        for cid in cases:
            p = preds / f"{cid}_pred_nnunet.nii.gz"
            if not p.exists():
                raise SystemExit(f"prediction missing : {p.name}")
            zo.write(p, f"cases/{cid}/pred_nnunet_ensall.nii.gz")
    return z


def find_runs(ln, outputs: Path, p8_folds: dict) -> dict:
    """fold -> folder of predictions of the complete, checked notebook."""
    want_ep = int(re.search(r"_(\d+)epochs$", ln.FULL_TRAINER).group(1)) if ln.FULL_TRAINER != "nnUNetTrainer" else 1000
    cases = sorted(c for v in p8_folds.values() for c in v)
    found = {}
    for k in range(5):
        hits = sorted(outputs.glob(f"mrlinac-nnunet-nn-f{k}-p2*/nnunet_out/nnunet_summary.json"))
        if not hits:
            continue
        if len(hits) > 1:
            raise SystemExit(f"fold {k} : several outputs {[h.parents[1].name for h in hits]}")
        s, errors = json.loads(hits[0].read_text(encoding="utf-8")), []
        train = [c for c in cases if c not in set(p8_folds[k])]
        for key, want in (("status", "complete"), ("trainer", ln.FULL_TRAINER), ("mode", "all"), ("checkpoint", "final"),
                          ("fold", k), ("fake", False), ("part", 2), ("stop_epoch", ln.STOP_EPOCH), ("held_out", sorted(p8_folds[k])), ("train_cases", train),
                          ("n_preds", len(p8_folds[k])), ("epochs_done", want_ep)):
            if s.get(key) != want:
                errors.append(f"{key} = {str(s.get(key))[:60]} (expected {str(want)[:60]})")
        if (s.get("versions") or {}).get("nnunetv2") != ln.NNUNET_VERSION:
            errors.append(f"nnunetv2 {(s.get('versions') or {}).get('nnunetv2')}")
        if errors:
            raise SystemExit(f"{hits[0].parents[1].name} : " + " ; ".join(errors))
        found[k] = hits[0].parent / "preds"
    return found


def main():
    import numpy as np
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("nproc", nargs="?", default="4")
    ap.add_argument("--outputs", default=str(HERE / "kaggle_outputs"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--metrics", default=None, help="metrics_long csv : skips packing and evaluation (tests)")
    ap.add_argument("--p8-long", default=str(P8_LONG))
    ap.add_argument("--b2-long", default=str(B2_LONG))
    a = ap.parse_args()
    ln = _load("launch_nnunet", HERE / "launch_nnunet.py")
    asc = _load("analyse_scratch", P8 / "scratch_mrlinac" / "analyse_scratch.py")
    af, s6 = asc.af, asc.s6
    if not ln.FULL_TRAINER:
        raise SystemExit("training length not fixed (FULL_TRAINER) : no analysis")
    out = Path(a.out).resolve()
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    p8_folds = ln.ls.check_folds()
    found = find_runs(ln, Path(a.outputs).resolve(), p8_folds)
    miss = [k for k in range(5) if k not in found]
    if miss:
        raise SystemExit(f"MISSING FOLDS {miss} : no analysis (the 39 cases are needed, protocol).")

    if a.metrics:
        long = Path(a.metrics)
    else:
        sys.path.insert(0, str(ROOT / "phase6_segresnet_opt" / "doserad"))
        import eval_doserad_opt as ev
        stage = out / "_merge"
        stage.mkdir(exist_ok=True)
        z = stage / "predictions_nnunet.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zo:
            for k in range(5):
                for cid in p8_folds[k]:
                    p = found[k] / f"{cid}_pred_nnunet.nii.gz"
                    if not p.exists():
                        raise SystemExit(f"prediction missing : fold {k}")
                    zo.write(p, f"cases/{cid}/pred_nnunet_ensall.nii.gz")
        ev.HERE = out
        sys.argv = ["eval", str(z), "nnunet", a.nproc]
        ev.main()
        long = tab / "nnunet_metrics_long_per_case.csv"
        (tab / "nnunet_metrics_long.csv").replace(long)

    cols = ["case", "organ", "dsc", "hd95_mm", "sdsc_2mm", "empty_pred"]
    new = pd.read_csv(long)
    new = new[(new.member == "ensall") & (new.model == "nnunet")][cols].assign(model=NN)
    p8 = pd.read_csv(a.p8_long)
    b2 = pd.read_csv(a.b2_long)
    d = pd.concat([new, p8[p8.model == "adapted"][cols].assign(model=AD),
                   b2[b2.model == "from scratch"][cols].assign(model=SL)], ignore_index=True)
    for m, x in d.groupby("model"):
        assert len(x) == 39 * len(s6.ORG) and x.case.nunique() == 39, (m, len(x))
    assert d.groupby("model").case.apply(lambda s: tuple(sorted(set(s)))).nunique() == 1, "different cases between models"

    rows = []
    for other, role in ((AD, "primary"), (SL, "secondary")):
        x = d[d.model.isin([NN, other])]
        rr = af.pairs_rows(x, NN, other, "cv5", "all") + asc.sdsc_rows(x, NN, other, "cv5", "all")
        rows += [{**r, "comparison": f"{other} - {NN}", "role": role if r["scope"] == "patient-mean DSC (6 OAR)" else "secondary"}
                 for r in rr]
    res = pd.DataFrame(rows)
    res.to_csv(tab / "N_paired.csv", index=False)
    thr = d.organ.map(lambda o: 0.5 if o == "oesophage" else 0.7)
    d["fail"] = (d.dsc < thr) | (d.empty_pred == 1)
    fails = d.groupby(["model", "case"]).fail.any().groupby("model").sum().to_dict()
    pm = d.groupby(["model", "case"]).dsc.mean().groupby("model").agg(["mean", "std"]).round(4)
    med = d.groupby(["model", "organ"]).dsc.median().unstack()[s6.ORG].round(3)
    keep = ["comparison", "role", "A_value", "B_value", "diff", "ci95_lo", "ci95_hi", "p_wilcoxon", "n_better", "n_worse"]
    top = res[res.scope == "patient-mean DSC (6 OAR)"][keep]
    (tab / "N_summary.json").write_text(json.dumps({
        "trainer": ln.FULL_TRAINER, "nnunetv2": ln.NNUNET_VERSION, "patient_mean_dsc": pm.to_dict("index"),
        "median_dsc_per_oar": med.to_dict("index"), "patients_with_failure": {k: int(v) for k, v in fails.items()},
        "paired": top.to_dict("records")}, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(pm.to_string())
    print(med.to_string())
    print(top.round(4).to_string(index=False))
    print("cases with at least one failure :", fails)
    _ = np


if __name__ == "__main__":
    main()
