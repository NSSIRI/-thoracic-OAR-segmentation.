# -*- coding: utf-8 -*-
"""Evaluation of the predictions of the control arm (from scratch) with the phase-6 code, unchanged
(phase6_segresnet_opt/doserad/eval_doserad_opt.py : same silver reference, resampling and metrics), exactly as
phase8_mrlinac/eval_ft.py does ; only the output folder differs : <SCRATCH_EVAL_HOME or this folder>/tables/.

    .venv\\Scripts\\python.exe phase8_mrlinac/scratch_mrlinac/eval_scratch.py <predictions.zip> [tag] [n_proc]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "phase6_segresnet_opt" / "doserad"))   # importable by the worker processes
import eval_doserad_opt as ev  # noqa: E402

if __name__ == "__main__":
    ev.HERE = Path(os.environ.get("SCRATCH_EVAL_HOME", str(HERE)))   # main() writes HERE / "tables"
    ev.main()
