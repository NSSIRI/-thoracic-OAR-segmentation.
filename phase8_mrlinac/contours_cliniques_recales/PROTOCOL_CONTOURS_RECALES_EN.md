*English translation of the French protocol `PROTOCOLE_CONTOURS_RECALES.md` (original dated 15 December 2026, with dated additions of 16 December 2026 in Sections 6, 7 and 7.1). The French original is the dated record; nothing is added or removed here.*

# Protocol — experiment C2: clinical structures registered to the image (post hoc)

*15 December 2026. Written before any registration and before any comparison on registered structures. Aim: compare our contours with those of the physician and with the reference. Known at this date: all the results of the article and of experiment C (clinical structures not aligned: median clinical–reference lung DSC 0.915; adapted against non-adapted: no difference detected in matched slices, unfavourable in whole volume).*

Folder: `phase8_mrlinac/contours_cliniques_recales/`. Local computation, CPU, no GPU and no Kaggle. No existing file modified. Registered masks per case: `data_doserad2026/structures_recalees/` (not versioned).

## 1. Question

Once the clinical structures are brought onto the image by a deformable registration, is the adapted model closer to the physician's contours than the non-adapted model? And does the automatic reference agree with them?

## 2. Registration (fixed before computation)

- The original CT (before deformation) is not in our data: the registration is driven by masks, not by intensities.
- **Fixed image**: lungs extracted from `ct.mha` (CT already deformed to the MRI by the providers) by threshold: HU < −400 inside the body (`mr > 0`, eroded by 3 voxels), components larger than 100 mL. This mask depends neither on the reference of the article nor on any model.
- **Moving image**: union of the clinical lungs `LUNG_LEFT`, `LUNG_RIGHT` (exact names). Case without any clinical lung: not registered, excluded from C2 and counted.
- Masks smoothed (Gaussian, σ = 2 mm). Metric: mean squares, computed inside the 24 mm dilation of the clinical lungs (so that a lung not drawn by the physician does not pull the registration). Steps: translation, affine, then B-spline (final mesh of about 40 mm), multi-resolution 4-2-1, SimpleITK. No per-case tuning.
- The transformation is applied to all the clinical structures used (nearest neighbour). The other rules (names, matched slices, measurements, PTV not used here) are those of protocol C.

## 3. Controls of the registration, reported whatever the result

1. DSC of the clinical lungs against the thresholded lungs, before and after (this is the driver: it measures convergence, not accuracy).
2. **Independent control**: share of the voxels of the clinical `TRACHEA` falling on air of `ct.mha` (HU < −400), before and after, in the cases where it exists. The trachea does not drive the registration.
3. Jacobian determinant: minimum per case; a case with a minimum ≤ 0 (folding) is flagged and removed in a sensitivity analysis.
4. DSC of the registered clinical lungs against the reference of the article (same alignment control as C), per case.

## 4. Criteria

- **Primary**: identical to C. Per case, mean over the available organs of the DSC in matched slices against the registered clinical contour; paired difference adapted minus non-adapted; 95% CI by bootstrap (10,000 resamples, seed 0); Wilcoxon; number of cases better / worse. CI above 0: adapted closer to the physician. CI containing 0: no difference detected. CI below 0: unfavourable, reported as is.
- **Main secondary**: same criterion on the four organs that do not drive the registration (heart, oesophagus, aorta, spinal cord).
- **Descriptive**: per organ, DSC, HD95, mean surface distance of the three sets (reference, adapted, non-adapted) against the registered clinical contour; whole volume; sensitivity to the cases whose lung DSC (control 4) is ≥ 0.90 and to the cases without folding.

## 5. Limitations known in advance

- The registration is not that of the providers: it is driven by the lungs alone. The mediastinum (heart, oesophagus, aorta, spinal cord) is aligned only through the continuity of the deformation; a residual offset there is likely and cannot be separated from a contour difference.
- The lungs drive the registration: their agreement after registration is favoured by construction and proves nothing about the model.
- The registered clinical contours are not contours drawn on the MRI by an expert.
- Post hoc, exploratory analysis, decided after all the results.

## 6. Addition of 16/12/2026, after the technical trial on a single case (the first in alphabetical order), before the computation of the 38 others and before any contour comparison

Seen on this case: clinical–threshold lung DSC 0.908 before, 0.947 after; share of the clinical trachea on air 0.999 before, 0.943 after; Jacobian 0.65 to 1.26; 226 s. The independent control therefore decreased on this case: the initial difference of the lungs may be due to the contouring guideline more than to a misalignment. Nothing is changed in the method. Descriptive additions: number of cases where the air share of the trachea goes up, goes down or stays equal (± 0.01); comparison C (without registration) and C2 (with) are reported side by side, without choosing one according to the result; if the independent control decreases in the majority of the cases, the conclusion will be that this registration does not improve the alignment and C2 will be reported as a sensitivity analysis only.

## 7. Experiment C3: corrected registration (written on 16/12/2026, after the results of C2, before any C3 computation; post hoc analysis)

**Finding on C2.** The independent control decreased (trachea on air: median 0.88 → 0.73, decrease in 17 cases out of 21) and the organs of the mediastinum moved away for the three sets of contours (oesophagus, median DSC 0.58 → 0.35). Cause identified on 5 cases, without looking at the predictions: the target "air of the image" contains the trachea (82 to 100% of the clinical trachea), whereas the clinical lungs do not contain it. The registration therefore pulled the clinical lungs onto the trachea.

**What changes (fixed before computation, identical for all cases).**
1. Target and moving mask: morphological opening (ball of 5 voxels, i.e. 10 mm) applied in the same way to the air of the image and to the clinical lungs, to remove the central airways from the target.
2. Three nested transformations, computed in the same pass: R (rigid, 6 parameters), A (affine, 12), B80 (affine then B-spline, mesh of about 80 mm instead of 40). Same metric, same levels, same sampling as C2.
3. Trial of a "spinal canal" driver abandoned before any registration: the detection of the canal on the 2 mm CT fails (DSC 0 to 0.11 on 5 cases).

**Choice of the retained transformation: only by image controls, never by the scores of the models.**
- Control 1 (independent): share of the clinical `TRACHEA` on air (HU < −400), median over the cases that have it. Higher = better.
- Control 2 (independent): share of the clinical `SPINALKANAL` on bone (HU > 150), median. Lower = better.
- Control 3 (driver, not independent): DSC of the clinical lungs against the threshold, after.
- Rule: the transformation retained is the one whose median control 1 is the highest, provided that control 2 is not worse than before registration (tolerance 0.01) and that control 3 is better than before. Within 0.01 on control 1, the simplest one (R, then A, then B80). If none does better than "without registration" on control 1 (tolerance 0.01), none is retained and C (without registration) remains the main analysis.
- The DSC and HD95 of the models are computed after this choice, with the script of C unchanged, and reported for R, A and B80 side by side with C and C2, whatever the result. The parameters are not modified afterwards.

**Declared limitation.** C3 is decided after having seen C2. The choice rests on image controls, but the number of registration attempts (C2, then three variants) is reported.

### 7.1 Application of the selection rule (16/12/2026, before any model score)

C3 registrations finished: 38 cases registered, 1 case without a clinical lung. A single pass, no parameter modified.

| Control (median) | Before | R | A | B80 |
|---|---|---|---|---|
| 1. Clinical trachea on air (21 cases) | 0.882 | 0.917 | 0.887 | 0.836 |
| 2. Clinical canal on bone (33 cases) | 0.089 | 0.118 | 0.133 | 0.265 |
| 3. Lung DSC vs image threshold (38 cases) | 0.905 | 0.908 | 0.924 | 0.926 |

Per case, control 1: R up 10 / down 9; A up 10 / down 11; B80 up 7 / down 14. Control 2 (higher = worse): R worse 22/33, A worse 23/33, B80 worse 30/33. Jacobian B80: median minimum 0.37, 1 case with folding, 10 below 0.3.

Decision according to the rule: R has the best control 1 but degrades control 2 by 0.030 (tolerance 0.01); A does not exceed "without registration" on control 1 (+0.005, tolerance 0.01) and degrades control 2; B80 degrades controls 1 and 2. **No transformation is retained. Analysis C (without registration) remains the main analysis.** The scores of the models for R, A, B80 are computed afterwards and reported as sensitivity analyses.
