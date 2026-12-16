# Thoracic organ-at-risk segmentation on MRI: diagnostic pre-training and adaptation to 0.35 T MR-Linac images

Code of the study "Deep-learning thoracic organ-at-risk segmentation trained on diagnostic MRI and adapted to
0.35 T MR-Linac images". It covers the training on diagnostic MRI, the adaptation to MR-Linac images, the control
experiments, the geometric evaluation, the statistics and the exploratory dose comparisons.

This repository contains code only. It contains no image, no label, no prediction, no model weight and no per-case
table. The six organs at risk are the left lung, the right lung, the heart, the oesophagus, the spinal cord and the
aorta.

## Data (not distributed here)

| Dataset | Use in the study | Source and licence |
|---|---|---|
| TotalSegmentator MRI v2.0.0 | Diagnostic MRI: training and 5-fold cross-validation | Public, CC BY-NC-SA 2.0 |
| DoseRAD2026 (thoracic training cases) | MR-Linac MRI, registered CT, per-segment dose maps | Hugging Face `LMUK-RADONC-PHYS-RES/DoseRAD2026`, CC BY-NC 4.0 |
| DoseRAD2026-structures | Clinical planning structures (post hoc analyses) | Hugging Face `LMUK-RADONC-PHYS-RES/DoseRAD2026-structures`, CC BY-NC 4.0 |

Both datasets must be obtained from their providers under their own licences. The paths and the Kaggle dataset
names written in the scripts are those of the authors' working environment and must be adapted.

## Layout

The folder names are those of the authors' working repository; they are kept because the scripts refer to one
another by relative path. "Phase" numbers are internal project steps.

| Part of the article | Folder or file |
|---|---|
| Six-organ labels of the diagnostic cohort | `phase4_6oar/build_labels_6oar.py` |
| CT-derived reference on the MR-Linac cases (TotalSegmentator on the registered CT) | `phase5_doserad/` |
| Network, data loading, losses, base trainer | `src/`, `configs/`, `scripts/train.py` |
| 500-epoch training recipe on diagnostic MRI and its selection | `phase6_segresnet_opt/` (`opt_train.py`, `train_opt_kaggle.py`, `launch_opt.py`, `analyse/`, `audit/`) |
| Inference and evaluation on the MR-Linac cases | `phase6_segresnet_opt/doserad/`, `phase3_ablation/eval_ablation.py`, `phase4_6oar/thorax/` |
| Adaptation (fine-tuning) to MR-Linac images | `phase8_mrlinac/ft_train.py`, `ft_mrlinac_kaggle.py`, `launch_ft.py`, `analyse_ft.py` |
| From-scratch controls | `phase8_mrlinac/scratch_mrlinac/` |
| Additional training seeds | `phase8_mrlinac/graines_mrlinac/` |
| Learning curve (4, 8, 16 cases) | `phase8_mrlinac/courbe_mrlinac/`, `phase8_mrlinac/courbe_longue_mrlinac/` |
| Diagnostic MRI after adaptation | `phase8_mrlinac/oubli_d115/` |
| Public TotalSegmentator MRI model as a reference point | `phase8_mrlinac/totalseg_mr/` |
| nnU-Net trained on the MR-Linac cases | `phase8_mrlinac/nnunet_mrlinac/` |
| Exploratory dose comparison (equal-weight sum of segment doses) | `phase8_mrlinac/dose_oar/` |
| Re-optimised plans: assumed target, clinical target volume, clinical organs at risk | `phase8_mrlinac/dose_plan/`, `dose_plan_ptv/`, `dose_plan_clin/` |
| Comparison with the clinical planning structures, with and without registration | `phase8_mrlinac/contours_cliniques/`, `contours_cliniques_recales/` |
| Additional statistics requested during internal review | `paper/dlas_6oar_v5/` |

In each experiment folder, `*_kaggle.py` is the script run in a Kaggle notebook, `launch_*.py` builds and submits
the notebooks (dry run by default) and holds the list of runs, and `analyse_*.py` computes the tables from the
downloaded outputs. `PROTOCOL_*_EN.md` files are English translations of protocols written before the corresponding
computations.

Some scripts are generated from another script by a fixed list of exact text replacements, so that the difference
between two experiments is explicit: `phase8_mrlinac/derivation.py` (fine-tuning trainer from the pre-training
trainer) and the `_generer_*.py` scripts of the dose folders.

## Software

Python with PyTorch and MONAI (3D SegResNet). The comparators used TotalSegmentator 2.18.0 and nnunetv2 2.8.1. The
Kaggle scripts install their own dependencies at the top of the notebook. The computations were run on Kaggle
(NVIDIA Tesla T4) and on a local CPU for the analyses.

## What is not included

- Images, labels, predictions, model weights and per-case tables (dataset licences).
- The names of three MR-Linac cases with an atypical anatomy, used for one sensitivity analysis. To reproduce it,
  write these case names, one per line, in a file `atypical_cases.txt` at the root of the repository; without this
  file the sensitivity subset equals the full set.
- Unit tests, internal reports and manuscript-editing scripts. The `make_fig_*.py` scripts of the dose folders are
  given for reference; they load a plotting helper and per-case files that are not distributed.

## Notes on language and identifiers

- Comments and messages were translated from French to English for this release; the executable code is unchanged.
  Folder names, file names, table column names and status values written to tables are kept in French because the
  scripts and the existing result tables depend on them.
- `phase6_segresnet_opt/opt_train.py` and `phase8_mrlinac/ft_train.py` are kept byte-identical to the files used
  for the runs, with their French comments and messages: the analysis scripts check the SHA-256 of `ft_train.py`
  against the value recorded by each run.
- `kaggle_account` is a placeholder for the Kaggle account that runs a job or owns a private dataset. The run
  plans (`runs_plan*.csv`, written by the launchers) are not distributed.

## Licence

No licence file has been added yet.
