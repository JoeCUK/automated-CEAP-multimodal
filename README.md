# Automated CEAP Classification of Venous Duplex Ultrasound Reports

Code accompanying the thesis/manuscript on multimodal automated CEAP
classification of venous duplex ultrasound (VDUS) reports, combining
ClinicalBERT (free-text) and MobileNetV3 (hand-drawn anatomical diagrams)
via late fusion. Clinical CEAP (C-score) classification is text-only;
pathophysiology classification for each venous territory uses both
modalities, fused via probability averaging.

## Pipeline overview

```
1. PREPROCESSING (notebooks)
   data_labelled.xlsx, data_clinical_labelled.xlsx
        │
        ├─ clinical_preprocessing.ipynb ───────────────► clinical_train_balanced.xlsx, clinical_test.xlsx
        │
        ├─ anatomical_preparing_for_labelling.ipynb ───► split_reports_output_reordered.xlsx
        │                                                 data_anatomy_attempt2_MissingDiagramsExcluded.xlsx
        │
        └─ anatomical_preparing_for_analysis.ipynb ────► anatomical_train.csv, anatomical_test.csv

2. MODEL DEVELOPMENT (scripts)
   anatomical_train.csv / clinical_train_balanced.xlsx
        │
        ├─ *_transferLearning_layerUnfreezing.py ──────► layer-unfreezing exploration (one config at a time)
        │
        ├─ *_gridSearch_*.py / *_grid_search.py ───────► hyperparameter grid search per model
        │       (clinical: macro-F1 | pathophysiology: macro-AUC, per territory)
        │
        └─ fusion_..._probabilityAveraging_*.py ───────► combines text + image models per territory,
                                                            optimises per-class decision thresholds
```

## 1. Preprocessing notebooks

| Notebook | Purpose | Input | Output |
|---|---|---|---|
| `clinical_preprocessing.ipynb` | Cleans referral text, stratified train/test split, GPT-4o-mini synthetic minority-class generation and paraphrase augmentation, fine-tunes Bio_ClinicalBERT for clinical CEAP | `data_clinical_labelled.xlsx` | `train.xlsx`, `test.xlsx`, `train_balanced.xlsx` |
| `anatomical_preparing_for_labelling.ipynb` | Splits bilateral free-text reports into left/right, adds anatomical annotation columns, filters to records with paired diagram images | `data_labelled.xlsx`, `Image Data/` | `split_reports_output_reordered.xlsx`, `data_anatomy_attempt2_MissingDiagramsExcluded.xlsx` |
| `anatomical_preparing_for_analysis.ipynb` | Cleans annotated anatomical data, standardises categorical fields, reshapes to long format (one row per limb), stratified train/test split | `data_anatomy_attempt2_MissingDiagramsExcluded_treatmentFixed.xlsx` | `train_anatomical.csv`, `test_anatomical.csv` |

The synthetic data generation cells in `clinical_preprocessing.ipynb`
require an OpenAI API key set as the environment variable
`OPENAI_API_KEY`; these cells can be skipped if a pre-augmented training
file is already available.

## 2. Model development scripts

**Stage A — Layer-unfreezing exploration** (`*_transferLearning_layerUnfreezing.py`)
Single-configuration training scripts used to explore progressive layer
unfreezing (13 stages for ClinicalBERT, 17 for MobileNetV3). Each run trains
with a fixed `n_unfrozen_layers` value (example shown: 5); the same scripts
were re-run sweeping this value across the full schedule. For the
pathophysiology scripts, the territory is set via the `VESSEL` environment
variable (GSV/SSV/Deep/Perf), the same pattern used in the grid search
scripts below.

- `clinical_transferLearning_layerUnfreezing.py` — clinical CEAP (C-score) text classifier
- `text_pathoanatomical_transferLearning_layerUnfreezing.py` — pathophysiology text classifier (set `VESSEL` env var)
- `diagram_pathoanatomical_transferLearning_layerUnfreezing.py` — pathophysiology diagram classifier (set `VESSEL` env var)

**Stage B — Hyperparameter grid search** (`*_gridSearch_*.py`, `*_grid_search.py`)
Full grid searches over learning rate, weight decay, and (for image models)
class-weight power. The clinical model is optimised for macro-F1; the eight
pathophysiology models (4 territories × text/image) are optimised for
macro-AUC, since their output probabilities feed the fusion stage.

- `clinical_transferLearning_gridSearch_macroF1.py` — clinical model grid search
- `text_pathoanatomical_fusion_grouped_macroAUC_grid_search.py` — text pathophysiology grid search (set `VESSEL` env var for GSV/SSV/Deep/Perf)
- `diagram_pathoanatomical_fusion_grouped_macroAUC_grid_search.py` — diagram pathophysiology grid search (set `VESSEL` env var for GSV/SSV/Deep/Perf)

**Stage C — Fusion** (`fusion_automatic_threshold_assessment_probabilityAveraging_perclass.py`)
Combines the best text and image models for a given territory via
probability averaging, then optimises per-class decision thresholds on the
fused output. Run once per territory after both the text and image grid
searches for that territory have completed. The territory is set via the
`VESSEL` environment variable (GSV/SSV/Deep/Perf), the same pattern used
throughout the pathophysiology scripts above.

Evaluation (classification reports, confusion matrices, ROC curves, AUC
scores) is produced automatically by every training and grid search script
above — there is no separate evaluation stage.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.9. GPU training (CUDA) is strongly recommended for the
transformer and CNN training/grid-search scripts; they fall back to CPU
automatically but will be substantially slower, particularly for the grid
searches.

## Configuration

All scripts read paths from environment variables rather than hardcoded
locations:

```bash
export PROJECT_ROOT=/path/to/your/project        # expects PROJECT_ROOT/Data/...
export VESSEL=GSV                                  # territory for all pathophysiology scripts (GSV/SSV/Deep/Perf)
export TEXT_RESULTS_DIR=/path/to/text/results      # for the fusion script
export IMAGE_RESULTS_DIR=/path/to/image/results    # for the fusion script
export OPENAI_API_KEY=your-key-here                # for synthetic data generation in clinical_preprocessing.ipynb
```

If unset, `PROJECT_ROOT` defaults to the current directory and `VESSEL`
defaults to `GSV`. Each pathophysiology script (transfer learning, grid
search, and fusion) reads `VESSEL` independently, so the same script can be
re-run for each of the four territories by changing this one setting.

## Data expected under `PROJECT_ROOT/Data/`

- `data_labelled.xlsx`, `data_clinical_labelled.xlsx` — raw de-identified VDUS reports (not included; CUH Project ID7165)
- `clinical_train_balanced.xlsx`, `clinical_test.xlsx` — clinical CEAP text data (produced by preprocessing)
- `anatomical_train.csv`, `anatomical_test.csv` — pathophysiology text + diagram labels (produced by preprocessing)
- `Image Data/<pseudo_id>_page_1/<pseudo_id>_L_fixed.jpg` — anatomical diagram images

## Notes

- All scripts set a fixed random seed (42) across Python, NumPy, and PyTorch for reproducibility.
- Training was run on an HPC cluster with CUDA GPUs; scripts fall back to CPU automatically if no GPU is available, though grid searches will be substantially slower.
- The raw dataset (1,000 consecutive de-identified VDUS reports from Cambridge University Hospitals NHS Foundation Trust, July 2024–May 2025) is not included in this repository due to information governance restrictions; only the processing and modelling code is shared.
