# -*- coding: utf-8 -*-
"""Summed photon dose per thoracic case of DoseRAD2026 (PROTOCOLE_DOSE_OAR.md, 01/12/2026). CPU only, no model.

For each case 1THB* of photon/training on Hugging Face (LMUK-RADONC-PHYS-RES/DoseRAD2026, CC BY-NC 4.0) : downloads the
segment doses dose/Dose_B<b>_CP<ccc>.mha, checks that they share one grid, sums them with equal weights (total and per
arc), deletes the segments and writes four compressed float32 maps. Nothing else is kept. One case at a time on the disk.

Outputs (OUT) : sums/<case>_dose_total.mha, sums/<case>_dose_B<b>.mha, dose_info.csv, run_info.json, errors.log.
DOSE_CASES (optional) : comma-separated case names, to split the work over several runs.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = "LMUK-RADONC-PHYS-RES/DoseRAD2026"
OUT = Path(os.environ.get("DOSE_OUT", "/kaggle/working/dose_oar"))
TMP = Path(os.environ.get("DOSE_TMP", "/kaggle/tmp/dose_dl"))
ONLY = [c for c in os.environ.get("DOSE_CASES", "").split(",") if c]
(OUT / "sums").mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log_error(msg):
    print(f"[ERROR] {msg}", flush=True)
    with open(OUT / "errors.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "SimpleITK"], check=False)
import numpy as np            # noqa: E402
import SimpleITK as sitk      # noqa: E402
from huggingface_hub import HfApi, snapshot_download   # noqa: E402

api = HfApi()
cases = sorted(x.path.split("/")[-1] for x in api.list_repo_tree(REPO, path_in_repo="photon/training", repo_type="dataset")
               if re.fullmatch(r"1THB\d{3}", x.path.split("/")[-1]))
if ONLY:
    cases = [c for c in cases if c in ONLY]
print(f"[1] {len(cases)} thoracic cases", flush=True)
rows = []
for i, case in enumerate(cases, 1):
    t = time.time()
    try:
        shutil.rmtree(TMP, ignore_errors=True)
        snapshot_download(REPO, repo_type="dataset", local_dir=str(TMP), max_workers=16,
                          allow_patterns=[f"photon/training/{case}/dose/*.mha", f"photon/training/{case}/{case}.json"])
        files = sorted((TMP / "photon" / "training" / case / "dose").glob("Dose_B*_CP*.mha"))
        plan = json.loads((TMP / "photon" / "training" / case / f"{case}.json").read_text(encoding="utf-8"))
        iso = {str(b["beam_idx"]): [round(float(v), 2) for v in b["iso_center"]] for b in plan["beams"]}
        zs = sorted((v[2], k) for k, v in iso.items())
        central = zs[len(zs) // 2][1] if len(zs) == 3 else ""      # arc at the isocentre of the plan (shift 0 of -2, 0, +2 cm)
        beams = sorted({re.match(r"Dose_B(\d+)_CP", f.name).group(1) for f in files})
        assert len(files) >= 1, "no dose map"
        ref, total, per_beam, n_per_beam, seg_max = None, None, {}, {}, 0.0
        for f in files:
            img = sitk.ReadImage(str(f))
            a = sitk.GetArrayFromImage(img).astype(np.float64)
            if ref is None:
                ref, total = img, np.zeros_like(a)
            else:
                assert img.GetSize() == ref.GetSize() and np.allclose(img.GetSpacing(), ref.GetSpacing()) \
                    and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-3) and np.allclose(img.GetDirection(), ref.GetDirection()), f.name
            b = re.match(r"Dose_B(\d+)_CP", f.name).group(1)
            per_beam[b] = per_beam.get(b, 0) + a
            n_per_beam[b] = n_per_beam.get(b, 0) + 1
            total += a
            seg_max = max(seg_max, float(a.max()))

        def save(arr, name):
            o = sitk.GetImageFromArray(arr.astype(np.float32))
            o.CopyInformation(ref)
            sitk.WriteImage(o, str(OUT / "sums" / name), useCompression=True)
        save(total, f"{case}_dose_total.mha")
        for b in beams:
            save(per_beam[b], f"{case}_dose_B{b}.mha")
        rows.append({"case": case, "n_segments": len(files), "n_beams": len(beams), "segments_per_beam": "/".join(str(n_per_beam[b]) for b in beams),
                     "size": "x".join(map(str, ref.GetSize())), "spacing": "x".join(f"{s:g}" for s in ref.GetSpacing()),
                     "total_max": float(total.max()), "largest_segment_max": seg_max, "central_beam": central,
                     "isocentres_mm": json.dumps(iso), "seconds": round(time.time() - t, 1)})
        print(f"  [{i}/{len(cases)}] {case} : {len(files)} segments, {rows[-1]['seconds']} s", flush=True)
    except Exception as e:                                   # noqa: BLE001
        log_error(f"{case} : {e}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    with open(OUT / "dose_info.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
(OUT / "run_info.json").write_text(json.dumps({"repo": REPO, "n_cases_asked": len(cases), "n_cases_done": len(rows),
                                               "weights": "equal weight for every segment (none is given in the dataset)",
                                               "total_seconds": round(time.time() - T0, 1)}, indent=2), encoding="utf-8")
print(f"DONE in {(time.time() - T0) / 60:.1f} min : {len(rows)}/{len(cases)} cases", flush=True)
