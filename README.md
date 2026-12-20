# Automated Segmentation of Visible Gingival Inflammation on Intraoral Photographs

Official inference and training repository for the three-stage tooth-anchored deep learning pipeline described in *"Deep Learning for Automated Segmentation of Visible Gingival Inflammation on Intraoral Photographs: Development and Validation of a Tooth-Anchored Pipeline"* (*Dentistry Journal*, MDPI).

## Pipeline Overview

1. **Stage 1 — Tooth segmentation (`tools/run_model.py`):** UNet++ (`resnet34` encoder, ImageNet-pretrained) segments teeth on `512 × 512` sliding windows (`stride = 256`, `threshold = 0.5`).
2. **Stage 2 — Gingival ROI extraction (`tools/get_relevant.py`):** Rule-based heuristic isolates the gingival band immediately adjacent to teeth (`min_area_frac = 0.01`, row-bridge split `width_frac = 0.10, both_frac = 0.50`, Euclidean distance band `int((W + H) × 0.05)` px), masking out teeth and distant soft tissues.
3. **Stage 3 — Visible gingival inflammation segmentation (`tools/run_model.py` + `tools/postprocess_black_pixels.py`):** UNet++ (`resnet34`) trained on pre-split, 1:1 balanced `256 × 256` crops with `BCEWithLogitsLoss(pos_weight = 5.0)`. Full-image inference uses `256 × 256` sliding windows (`stride = 128`, Gaussian blending, `--tta`, `threshold = 0.15`, `--zero-black`), followed by post-Stage-3 ROI intersection (`thr = 3`).

## Repository Structure

```text
.
├── UI/
│   └── main_screen.py                    # End-to-end headless CLI pipeline
├── tools/
│   ├── run_model.py                      # Sliding-window UNet++ inference (with --tta, --zero-black)
│   ├── get_relevant.py                   # Stage 2 tooth-anchored gingival ROI extraction
│   ├── postprocess_black_pixels.py       # Post-Stage-3 ROI mask intersection (case-insensitive)
│   └── second_stage_crops.py             # Stage 3 crop extraction (256x256, stride 128, >=75% non-black)
├── models/
│   └── teeth_model.py                    # Stage 1 tooth segmentation training script
├── gingivitis_model_check.py             # Stage 3 training & validation script (pre-split train/val)
├── pick_best_threshold_only_relevant.py  # Probability threshold sweep script
├── weights&results/
│   ├── teeth_model_weights.pth           # Stage 1 tooth segmentation weights
│   └── gingivitis_model_weights.pth      # Stage 3 gingival inflammation weights
├── requirements.txt
└── README.md
```

## Model Weights & Inference Configuration

| Stage | Weight File | Crop Size | Stride | Threshold | TTA | ROI Masking |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Stage 1 (Teeth) | `weights&results/teeth_model_weights.pth` | `512` | `256` | `0.50` | Off | — |
| Stage 3 (Inflammation) | `weights&results/gingivitis_model_weights.pth` | `256` | `128` | `0.15` | On (`--tta`) | On (`--zero-black` + `postprocess_black_pixels.py`) |

> Note: Each `.pth` file is ~100 MB (just under GitHub's 100 MB limit — consider Git LFS if needed).

## Installation

```bash
conda create -n gingivitis python=3.10 -y
conda activate gingivitis
pip install -r requirements.txt
```

## Usage

### End-to-End Pipeline

Prepare an input directory containing an `Images/` subfolder (and an optional `Masks/` subfolder for clinician ground-truth comparison):

```text
data/
├── Images/
└── Masks/      # optional; matching filenames/stems
```

Run from the repository root:

```bash
python3 UI/main_screen.py /path/to/data
```

Outputs are written to:
- `final_result/Results/` — original images overlaid with green prediction contours.
- `final_result/Comparison/` — model-vs-clinician overlays (red = agreement, orange = model only, green = clinician only) with per-image percentage statistics.

### Standalone Stage 3 Inference

```bash
python3 tools/run_model.py \
  --weights "weights&results/gingivitis_model_weights.pth" \
  --input /path/to/relevant_images \
  --output /path/to/pred_masks \
  --crop-size 256 --stride 128 --threshold 0.15 \
  --tta --zero-black
```

## Data Availability

The Stage 1 tooth segmentation dataset is publicly available on Mendeley Data (Hoang Bao Duy et al., 2024; `https://doi.org/10.17632/3253gj88rr.1`, CC BY 4.0). Institutional intraoral photographs are not included owing to patient privacy and ethical restrictions.

## Authors

- Amir Sorani
- Daniel E. Yehoshua
- Shimon Berrebi
- Ori Bryt
- Bertha Demetriou
- Hadar Zigdon Giladi
- Ofir Ginesin
- Yaniv Mayer (corresponding author)
