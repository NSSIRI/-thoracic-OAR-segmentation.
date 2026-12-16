# -*- coding: utf-8 -*-
"""Entry point of experiment C (PROTOCOLE_COURBE.md) : runs phase8_mrlinac/ft_train.py UNCHANGED on a subset of the
training cases of a fold.

    python ft_train_subset.py --subset-file <subset.json> --ft-train <ft_train.py> <ft_train.py arguments>

subset.json : {"fold": k, "n": n, "draw": d, "train_cases": [...], "held_out": [...]}.
The only change is src.data.splits.load_fold, wrapped before ft_train.main() imports it : the training cases of the fold
are restricted to `train_cases` (same order as the fold list) ; the call stops if a requested case is not a training case
of the fold, if a case is duplicated, or if the held-out cases differ from `held_out`. The folds themselves are still
computed by ft_train.py from all the cases (make_5fold_splits), so they are those of phase 8. A copy of subset.json is
written next to run_meta.json (<out>/<tag>_fold<k>/subset.json).
"""
import importlib.util
import json
import sys
from pathlib import Path


def take(argv: list, key: str) -> str:
    i = argv.index(key)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def value_of(argv: list, key: str) -> str:
    return argv[argv.index(key) + 1]


def restrict(orig, sub: dict):
    keep = list(sub["train_cases"])
    if len(set(keep)) != len(keep) or len(keep) != int(sub["n"]):
        raise SystemExit(f"invalid subset : {len(keep)} cases, {len(set(keep))} distinct, n = {sub['n']}")

    def load_fold_subset(folds, k, items):
        tr, va = orig(folds, k, items)
        if int(k) != int(sub["fold"]):
            raise SystemExit(f"fold {k} != fold of the subset {sub['fold']}")
        ids = [it["patient_id"] for it in tr]
        missing = [c for c in keep if c not in ids]
        if missing:
            raise SystemExit(f"cases of the subset missing from the training cases of fold {k} : {missing}")
        if sorted(it["patient_id"] for it in va) != sorted(sub["held_out"]):
            raise SystemExit(f"held-out cases of fold {k} different from the subset")
        tr2 = [it for it in tr if it["patient_id"] in set(keep)]
        print(f"[subset] fold {k}, draw {sub['draw']} : {len(tr2)} training cases out of {len(tr)} ; "
              f"{len(va)} held-out cases (unchanged)", flush=True)
        return tr2, va
    return load_fold_subset


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    subset_file = Path(take(argv, "--subset-file"))
    ft_path = Path(take(argv, "--ft-train")).resolve()
    if "--max-train" in argv:
        raise SystemExit("--max-train is incompatible with a subset")
    if not Path(value_of(argv, "--out")).is_absolute():      # ft_train.py changes directory to the repository
        raise SystemExit("--out must be an absolute path")
    sub = json.loads(subset_file.read_text(encoding="utf-8"))
    if int(value_of(argv, "--fold")) != int(sub["fold"]):
        raise SystemExit("--fold differs from the fold of the subset")
    repo = Path(value_of(argv, "--repo")).resolve()
    sys.path.insert(0, str(repo))
    import src.data.splits as sp                     # module object reused by ft_train.main() (same sys.modules entry)
    sp.load_fold = restrict(sp.load_fold, sub)
    out = Path(value_of(argv, "--out")) / f"{value_of(argv, '--tag')}_fold{sub['fold']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "subset.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ft_train", ft_path)
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)                      # __file__ = ft_train.py : script_sha256 of run_meta unchanged
    sys.argv = [str(ft_path)] + argv
    ft.main()


if __name__ == "__main__":
    main()
