# -*- coding: utf-8 -*-
"""Evaluation of the phase-8 MR-Linac predictions with the phase-6 code, unchanged
(phase6_segresnet_opt/doserad/eval_doserad_opt.py : same silver reference, same resampling, same metrics) ; only the
output folder differs : phase8_mrlinac/tables/<tag>_metrics_long.csv.

    .venv\\Scripts\\python.exe phase8_mrlinac/eval_ft.py <predictions.zip> [tag] [n_proc]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase6_segresnet_opt" / "doserad"))   # importable by the worker processes
import eval_doserad_opt as ev  # noqa: E402

if __name__ == "__main__":
    ev.HERE = HERE                     # main() writes HERE / "tables"
    ev.main()
