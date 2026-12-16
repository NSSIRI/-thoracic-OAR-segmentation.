*English translation of the French protocol `PROTOCOLE_DOSE_PLAN_PTV.md` (original dated 14 December 2026, written before any computation of this experiment; Sections 10 and 11 are dated additions of 14 December 2026). The French original is the dated record; nothing is added or removed here.*

# Protocol — experiment P2: plans re-optimised with the clinical target volume (PTV) (post hoc)

*14 December 2026. Written before any computation of this experiment; no notebook is launched at this date.*

Folder: `phase8_mrlinac/dose_plan_ptv/`. No existing file is modified; experiment P (`dose_plan/`, assumed target) stays as it is.

## 1. Context known at this date

- Experiment P read and in the article: with an assumed target (region at 80% of the equal-weight sum), the plan optimised on the adapted contours is closer to the plan optimised on the reference than the one optimised on the non-adapted contours (0.031 Gy against 0.073 Gy; 35 cases out of 39).
- Experiment C read (14/12/2026): clinical PTV found in 38 cases out of 39 (name rule), median 14.0 cm³, larger than the assumed target in 24 cases out of 38; on the 4 cases whose assumed-target mask was kept, 78 to 98% of the assumed target is inside the PTV. The structures follow the CT before the deformable registration.
- The experiment is therefore decided after these results: post hoc, exploratory. No per-segment dose was read again for it.

## 2. Question

Does the result of experiment P hold when the assumed target is replaced by the clinical PTV?

## 3. Data

- Per-segment doses: identical to experiment P (180 segments of the central arc, repository `LMUK-RADONC-PHYS-RES/DoseRAD2026`).
- Contours: identical (reference, adapted, non-adapted; existing private Kaggle datasets).
- PTV: repository `LMUK-RADONC-PHYS-RES/DoseRAD2026-structures`, downloaded by the notebook; union of the masks named `PTV`, `PTV1`, `PTV2`, `PTV3`, `PTV_UNION`, `PTVUNION` (same rule as experiment C, case ignored), resampled to the grid of the reference by nearest neighbour. Nothing new is uploaded to Kaggle.

## 4. Method

Identical to experiment P, with one difference: the target T is the PTV. Same cost function, same solution method, same scaling (D50 of the target = 70 Gy), same four plans per case, same sensitivity b × 4.

- **Weights a = 0.05 and b = 0.25: those retained in experiment P, reused without any new tuning.** No pilot trial modifies them.
- A case without a PTV according to the name rule is counted and reported, without a plan.
- Descriptive measurements added per case: volume of the PTV; overlap (DSC) of the PTV with the assumed target at 80%, recomputed by the same code; share of the PTV inside an OAR of the reference.

## 5. Primary criterion (identical to experiment P)

- The plans are all evaluated with the reference contours. Per case: mean over the six OAR of the absolute difference in mean dose, in Gy, between the plan optimised on automatic contours and the plan optimised on the reference.
- Comparison: adapted against non-adapted contours, paired difference over the cases having a PTV, 95% CI by bootstrap (10,000 resamples), Wilcoxon test, number of cases better and worse.
- **Interpretation fixed in advance.** CI entirely below 0: the result of experiment P holds with the clinical PTV. CI containing 0: no difference detected, and the article says so. CI above 0: unfavourable result, reported as is.

## 6. Secondary (descriptive)

- Coverage of the PTV for each plan: D95, D2%, homogeneity. The segments were designed for a clinical plan, but only the central arc is used: a low coverage is possible and will be reported.
- **Sensitivity 1**: cases whose plan optimised on the reference gives D95 ≥ 90% of D50 (coverage criterion of experiment P).
- **Sensitivity 2**: cases having a single PTV mask (34 cases according to the file names).
- Same indices per OAR as experiment P (Dmean, D2%, V5, V20, V30), in Gy; b × 4.

## 7. What will be reported, whatever the result

All the criteria above; the number of cases without a PTV or failed; no variant not declared here without a dated addition before its computation.

## 8. Limitations known in advance

- The PTV follows the CT before the deformable registration; its alignment with the dose grid is not verified.
- The apertures are those of the authors, two thirds with offset leaves; only 180 weights are optimised; dose not calibrated, values in Gy coming from the scaling.
- The reference is automatic and was used for the adaptation.
- Result to be described as a dose difference under a simulated plan, never as a clinical impact.

## 9. Cost

Kaggle CPU notebook, no GPU, with Internet, private, account `kaggle_account`. Expected duration from experiment P: about 2 to 3 minutes per case, i.e. 1 h 30 to 2 h for 39 cases.

## 10. Pilot trial of 14 December 2026

Notebook `kaggle_account/doserad-dose-plan-ptv-pilot`, 3 cases (the first three in alphabetical order), 412 s, no error. Only the coverage of the target was read (`plan_info_per_case.csv`); no comparison between sets of contours. Plan optimised on the reference: D95/D50 = 0.776, 0.759 and 0.960; without the OAR term: 0.854, 0.899 and 0.983. Overlap of the PTV with the assumed target (DSC): 0.676, 0.724, 0.246. In accordance with Section 4, the weights are not re-tuned. These three cases are part of the analysis. Full computation launched afterwards.

## 11. Result of the full computation (14 December 2026, read after the analysis script was written)

Notebook `kaggle_account/doserad-dose-plan-ptv-full`, 39 cases, 5,444 s, no error; 38 cases with a PTV, 1 without a PTV (status "pas de PTV", excluded and reported). Outputs: `tables/P2_summary.json`, `P2_primary.csv`, `P2_per_oar.csv`, `P2_target.csv` (script `analyse_dose_plan_ptv.py`).

- Primary criterion (38 cases): mean difference adapted − non-adapted −0.310 Gy (95% CI −0.841 to −0.037; Wilcoxon p < 0.001; adapted closer in 34 cases out of 38). CI below 0: according to the rule, the result holds.
- Sensitivities: b × 4 −0.501 (−1.407 to −0.040); D95 ≥ 0.90 × D50 (10 cases) −0.028 (−0.043 to −0.015); single PTV mask (34 cases) −0.049 (−0.072 to −0.031).
- Coverage of the PTV, plan optimised on the reference: median D95/D50 0.866 (0.547 to 0.966); 10 cases out of 38 above 0.90. Overlap PTV / assumed target: median DSC 0.446 (0.001 to 0.727).
- Unplanned finding, reported as is: the mean is driven by a few cases where the plans diverge strongly (maximum difference per case 9.9 Gy in favour of the adapted contours; maximum differences per OAR up to 63 Gy for the aorta, non-adapted contours). The medians are small (0.025 Gy adapted, 0.067 Gy non-adapted). Without the three largest differences, the mean difference is −0.038 Gy (descriptive computation, not planned in the protocol).
