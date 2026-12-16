# -*- coding: utf-8 -*-
"""Regenerates dose_plan_clin_kaggle.py from ../dose_plan_ptv/dose_plan_ptv_kaggle.py by exact replacements (each found once)."""
from pathlib import Path
R = [
 ('"""Experiment P2 (PROTOCOLE_DOSE_PLAN_PTV.md, 14/12/2026)',
  '"""Experiment P3 (PROTOCOLE_DOSE_PLAN_CLIN.md, 14/12/2026) : same code as dose_plan_ptv/dose_plan_ptv_kaggle.py, generated\nby _generer_script.py ; a fourth contour set "clinical" (clinical OAR of DoseRAD2026-structures) ; the OAR terms of every\nplan are restricted to the organs present in the clinical structures of the case. P2 docstring follows.\n\nExperiment P2 (PROTOCOLE_DOSE_PLAN_PTV.md, 14/12/2026)'),
 ('OUT = Path("/kaggle/working/dose_plan_ptv")', 'OUT = Path("/kaggle/working/dose_plan_clin")'),
 ('REPO_STRUCT = "LMUK-RADONC-PHYS-RES/DoseRAD2026-structures"',
  'REPO_STRUCT = "LMUK-RADONC-PHYS-RES/DoseRAD2026-structures"\nCLIN_NAMES = ["LUNG_LEFT", "LUNG_RIGHT", "HEART", "ESOPHAGUS", "SPINAL_CORD", "AORTA"]   # label k = CLIN_NAMES[k - 1]'),
 ('SETS = {"reference": "_label6", "adapted": "_adapted", "not adapted": "_notadapted"}',
  'FILE_SETS = {"reference": "_label6", "adapted": "_adapted", "not adapted": "_notadapted"}\nSETS = {**FILE_SETS, "clinical": None}'),
 ('    for name, suffix in SETS.items():\n        hits', '    for name, suffix in FILE_SETS.items():\n        hits'),
 ('    files = [f for f in sorted((d / "photon" / "training" / case / "structures").glob("*.nrrd")) if f.stem.upper() in PTV_NAMES]\n    out = None\n    for f in files:\n        m = mask_on(ref, f)\n        out = m if out is None else out | m\n    shutil.rmtree(d, ignore_errors=True)\n    return out, [f.stem for f in files]',
  '    allf = sorted((d / "photon" / "training" / case / "structures").glob("*.nrrd"))\n    files = [f for f in allf if f.stem.upper() in PTV_NAMES]\n    out = None\n    for f in files:\n        m = mask_on(ref, f)\n        out = m if out is None else out | m\n    clin = np.zeros(ref.shape[:3], np.uint8)\n    for k, nm in enumerate(CLIN_NAMES, start=1):\n        for f in allf:\n            if f.stem.upper() == nm:\n                clin[(clin == 0) & mask_on(ref, f)] = k                # first organ in CLIN_NAMES order keeps a shared voxel\n    shutil.rmtree(d, ignore_errors=True)\n    return out, [f.stem for f in files], clin'),
 ('def process(case, ref, labels, segments, ptv, ptv_names):', 'def process(case, ref, labels, segments, ptv, ptv_names, present):'),
 ('            oars = [np.flatnonzero((flat[s] == k) & ~t) for k in range(1, 7)] if s else []',
  '            oars = [np.flatnonzero((flat[s] == k) & ~t) for k in present] if s else []     # organs present clinically'),
 ('            ptv, ptv_names = ((g - np.array(ref.shape[:3]) / 2) ** 2).sum(-1) <= 36, ["PTV"]\n        else:\n            ptv, ptv_names = ptv_of(case, ref)',
  '            ptv, ptv_names = ((g - np.array(ref.shape[:3]) / 2) ** 2).sum(-1) <= 36, ["PTV"]\n            clin = np.roll(labels["reference"], 2, axis=1)\n            clin[clin == 5] = 0                                      # synthetic : cord absent clinically\n        else:\n            ptv, ptv_names, clin = ptv_of(case, ref)\n        labels["clinical"] = clin\n        present = [k for k in range(1, 7) if (clin == k).any()]'),
 ('        rows, info, kept = process(case, ref, labels, segments, ptv, ptv_names)',
  '        if not present:\n            all_info.append({"case": case, "threshold": "ptv", "plan": "", "status": "pas d\'OAR clinique"})\n            print(f"  [{i}/{len(cases)}] {case} : no clinical OAR", flush=True)\n            continue\n        rows, info, kept = process(case, ref, labels, segments, ptv, ptv_names, present)\n        for r_ in info:\n            r_["clinical_organs"] = "+".join(ORG[k - 1] for k in present)'),
 ('"target": "clinical PTV, " + REPO_STRUCT,', '"target": "clinical PTV, " + REPO_STRUCT, "oar": "clinical OAR present per case, " + REPO_STRUCT,'),
]
H = Path(__file__).resolve().parent
out = (H.parent / "dose_plan_ptv/dose_plan_ptv_kaggle.py").read_text(encoding="utf-8")
for a, b in R:
    assert out.count(a) == 1, a[:60]
    out = out.replace(a, b)
(H / "dose_plan_clin_kaggle.py").write_text(out, encoding="utf-8", newline="\n")
print("ok")
