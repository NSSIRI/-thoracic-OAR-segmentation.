*English translation of the French protocol `PROTOCOLE_CONTOURS_CLINIQUES.md` (original dated 14 December 2026, written before any contour comparison). The French original is the dated record; nothing is added or removed here.*

# Protocol — experiment C: comparison with the clinical structures of DoseRAD2026 (post hoc)

*14 December 2026. Written after downloading the structures and reading only the file names, the repository card and the geometry of one mask (size, spacing, origin); before any contour comparison. The repository was pointed out by the authors of the dataset.*

Folder: `phase8_mrlinac/contours_cliniques/`. No existing file is modified. Local computation, no GPU.

## 1. Context known at this date

- The article is written; all its results have been read. Its first limitation: no human contour, the reference is automatic (TotalSegmentator on the CT) and was used for the adaptation.
- The repository `LMUK-RADONC-PHYS-RES/DoseRAD2026-structures` (CC BY-NC 4.0) publishes the clinical planning structures (NRRD masks) of the training patients. Our 39 thoracic photon cases are all in it (39/39). The masks are on the grid of `ct.mha` (2 mm).
- The card states: "The structures follow the SynthRAD2025 CT before deformable registration to the MRI". A misalignment with our images is therefore possible and is not known at this date.
- The analysis is decided after the results of the article: it is post hoc and exploratory.

## 2. Questions

1. Does the automatic reference of the article agree with the clinical contours?
2. Measured against the clinical contours, are the contours of the adapted model closer than those of the non-adapted starting model?
3. Does the clinical target volume (PTV) resemble the assumed target of experiment P?

## 3. Data and name matching (fixed before computation)

- Contours compared, same files as in the article and experiment P, on the grid of the reference: reference (`*_label6`), adapted model, non-adapted model (`dose_plan/_contours_dataset`).
- Clinical structure retained: **exact name** only. `LUNG_LEFT` → left lung; `LUNG_RIGHT` → right lung; `HEART` → heart; `ESOPHAGUS` → oesophagus; `AORTA` → aorta; `SPINAL_CORD` → spinal cord. Number of cases per name (read from the file names): 36, 38, 37, 38, 32, 11.
- `SPINALKANAL` (33 cases) is the canal, not the cord: reported separately, descriptively, never merged with the cord.
- Derived structures (margins, rings, intersections, `HK_*`, `*_INT`, `PRV*`, `LUNG_TOTAL`) are not used.
- PTV: union of the masks named `PTV`, `PTV1`, `PTV2`, `PTV3`, `PTV_UNION`, `PTVUNION`. GTV: same rule with `GTV`.
- Clinical masks resampled to the grid of the reference by nearest neighbour.

## 4. Measurements

Functions of the article (`phase3_ablation/eval_ablation.py`: DSC, HD95, mean surface distance, surface DSC at 2 mm).

- **Extent.** A clinical contour may cover only part of the organ (drawn around the target). Two readings, both reported: (a) whole volume; (b) **matched slices**: axial slices where the clinical contour exists. Reading (b) is the main reading, for the six organs, because it does not count as an error what the clinician did not draw.
- **Alignment control**, read first and reported whatever the result: DSC of the two lungs together, clinical against reference, per case. No case is excluded on this criterion; a sensitivity analysis removes the cases whose DSC is below 0.90.

## 5. Criteria

- **Primary (question 2).** Per case: mean, over the available organs, of the DSC in matched slices against the clinical contour. Paired difference adapted minus non-adapted over the 39 cases, 95% CI by bootstrap (10,000 resamples, seed 0), Wilcoxon test, number of cases better and worse.
- **Interpretation fixed in advance.** CI entirely above 0: the adapted model is closer to the clinical contours. CI containing 0: no difference detected. CI entirely below 0: unfavourable result, reported as is.
- **Question 1 (descriptive).** Per organ: median and range of the DSC and of the HD95, reference against clinical.
- **Secondary (descriptive).** Per organ: median DSC and HD95 of the three sets of contours against the clinical one, median difference adapted minus non-adapted; same measurements in whole volume; clinical canal against cord (reference and models): sensitivity only (share of the automatic cord located inside the canal), without DSC.
- **Question 3 (descriptive).** Volume of the PTV and of the GTV (median, range); ratio to the volume of the assumed target (80% threshold, `plan_info_per_case.csv`); share of the PTV located in an OAR of the reference. The spatial overlap with the assumed target is computed only for the cases whose mask was kept.

## 6. What will be reported, whatever the result

- All the criteria above, including a misalignment and an unfavourable result.
- No other variant without a dated addition before its computation.

## 7. Limitations known in advance

- Structures drawn for planning, by the clinicians of one centre, on a CT that predates the deformable registration: the measured difference mixes contour error, difference in contouring guideline and misalignment.
- The adapted model learned the automatic reference: its agreement with the clinical contours is bounded by that of the reference.
- Spinal cord: 11 cases only. Organs absent from a case: excluded from the mean of that case.
- None of these contours was drawn on the MR-Linac image for this study; this is not an expert evaluation of the contours of the model.
