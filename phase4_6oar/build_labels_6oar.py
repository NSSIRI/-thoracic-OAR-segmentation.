"""Phase 4 - 6-OAR labels for the D115 cohort.

Cohort: D187 patients whose spinal cord covers >= 95 % of the lung slices AND whose aorta covers >= 95 % of the lower 75 %
of the lung slices (results/phase4_organes/comptage_moelle_aorte_par_examen.csv).

Label = existing D187 label (data/PATIENT_s*/label.nii.gz: 1 left lung, 2 right lung, 3 heart, 4 oesophagus, UNCHANGED)
        + 5 spinal cord + 6 aorta (TotalsegmentatorMRI_dataset_v200/sXXXX/segmentations), added
        only on background voxels (priority to the 4 historical OARs, as in prepare_totalsegmentator.py).

Read-only access to data/ and the raw set. Writes data_6oar/PATIENT_sXXXX/label.nii.gz (no image: on Kaggle,
the image comes from the existing dataset) + data_6oar/manifest_6oar.csv.

    .venv\\Scripts\\python.exe phase4_6oar/build_labels_6oar.py
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "TotalsegmentatorMRI_dataset_v200"
SRC = ROOT / "data"
DST = ROOT / "data_6oar"
COUNTS = ROOT / "results/phase4_organes/comptage_moelle_aorte_par_examen.csv"
THRESH = 0.95
NEW = {"spinal_cord": 5, "aorta": 6}


def main():
    c = pd.read_csv(COUNTS)
    c = c[c.cohorte_D187 & (c.couv_spinal_cord >= THRESH) & (c.couv75_aorta >= THRESH)]
    rows = []
    for sid in sorted(c.examen):
        pid = f"PATIENT_{sid}"
        lab_nii = nib.load(str(SRC / pid / "label.nii.gz"))
        lab = np.asanyarray(lab_nii.dataobj).astype(np.uint8)
        r = {"patient_id": pid}
        for name, cls in NEW.items():
            m_nii = nib.load(str(RAW / sid / "segmentations" / f"{name}.nii.gz"))
            if m_nii.shape != lab_nii.shape or not np.allclose(m_nii.affine, lab_nii.affine, atol=1e-4):
                raise RuntimeError(f"{pid} {name}: grid different from the D187 label")
            m = np.asanyarray(m_nii.dataobj) > 0
            r[f"conflits_{name}"] = int((m & (lab > 0)).sum())     # voxels already assigned to a historical OAR
            lab[m & (lab == 0)] = cls
        for k in range(1, 7):
            r[f"vox_{k}"] = int((lab == k).sum())
        out = DST / pid
        out.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(lab, lab_nii.affine, lab_nii.header), str(out / "label.nii.gz"))
        rows.append(r)
    m = pd.DataFrame(rows)
    m.to_csv(DST / "manifest_6oar.csv", index=False)
    print(f"{len(m)} patients written to {DST}")
    print("empty classes:", {k: int((m[f'vox_{k}'] == 0).sum()) for k in range(1, 7)})
    print("conflicts (voxels already assigned, median / max):",
          {n: (int(m[f'conflits_{n}'].median()), int(m[f'conflits_{n}'].max())) for n in NEW})


if __name__ == "__main__":
    main()
