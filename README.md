# PAST

Pathology–spatial transcriptomics (ST) cross-modal alignment and Mixture-of-Experts (MoE) fusion framework for ROI-level and WSI-level subtyping, survival analysis, and retrieval.

## Architecture

<p align="center">
  <img src="assets/past_arch.png" alt="PAST Architecture" width="95%">
</p>

## Overview

The pipeline consists of two main stages:

1. **Cross-modal Alignment** (`align_roi.py`, `align_wsi.py`): Projects pathology image patch embeddings and generated ST embeddings (200-dim) into a shared 512-dim latent space using `AlignModel` trained with `SupConLoss`.
2. **MoE Fusion & Downstream Training** (`moe_roi.py`, `moe_wsi.py`): Freezes the aligned encoders and trains a 3-expert `MoEFusion` module with a `CLAM_SB` MIL backbone for downstream tasks (`subtyping`, `roisubtyping`, and `survival`).

Supported pathology feature extractors (`--extractor`):

| Extractor | Feature Dim |
| --- | --- |
| `conch` | 512 |
| `plip` | 512 |
| `uni` | 1024 |
| `gigapath` | 1536 |
| `virchow` | 2560 |
| `virchow2` | 2560 |

## Project Structure

```text
.
├── align_roi.py                 # Stage 1: ROI-level cross-modal alignment
├── align_wsi.py                 # Stage 1: WSI-level cross-modal alignment
├── moe_roi.py                   # Stage 2: ROI-level MoE fusion training
├── moe_wsi.py                   # Stage 2: WSI-level MoE fusion training (subtyping / survival)
├── evaluation_roi.py            # ROI-level evaluation (writes metrics CSV to ./result/)
├── evaluation.py                # WSI-level evaluation
├── roi_retrieval.py             # k-NN ROI retrieval evaluation
├── datasets.py                  # Dataset definitions (ROIDataset, WSIDataset, SurvivalDataset)
├── assets/
│   └── past_arch.png            # Architecture diagram
├── models/
│   ├── align_model.py           # AlignModel (image & ST projection encoders)
│   ├── fusion.py                # MoEFusion module
│   ├── CLAM.py                  # CLAM_SB MIL backbone
│   ├── mil.py                   # ABMIL module
│   ├── mlp.py                   # MLP module
│   └── loss.py                  # SupConLoss, CLIPLoss, and task loss helpers
├── extract_feats/
│   ├── patch_classify_roi.py    # ROI patch classification
│   ├── patch_classify_wsi.py    # WSI patch classification
│   └── setup.py                 # Model setup helper
├── Data/                        # Sample BreakHis data & split files
│   ├── BreakHis/
│   │   └── labels.txt
│   ├── processed_BreakHis/
│   │   ├── all_slide_lst.txt
│   │   ├── conch_ebd/           # Extracted CONCH embeddings (1_conch.pt)
│   │   ├── fold/fold1/          # train_slide.txt / val_slide.txt / test_slide.txt
│   │   └── patch_label/         # Patch labels (1_label.pt)
│   └── sample_BreakHis/
│       └── stem/                # Generated ST embeddings (1.pt) & avg_sample.py
├── checkpoint/                  # Saved model checkpoints
└── result/                      # Evaluation output metrics
```

## Requirements

- Python 3.9+
- PyTorch (with CUDA recommended; training scripts default to `cuda:0`)
- `numpy`, `pandas`, `matplotlib`, `tqdm`
- `scikit-learn`
- `scikit-survival` (`sksurv`, required for survival analysis in `moe_wsi.py`)

## Usage

### 1. Cross-modal Alignment

**ROI-level (e.g., BreakHis):**

```bash
python align_roi.py \
  --dataset_name BreakHis \
  --extractor conch \
  --generator stem \
  --fold 1 \
  --batch_size 128 \
  --lr 1e-3 \
  --total_epochs 400 \
  --checkpoint_dir ./checkpoint
```

**WSI-level:**

```bash
python align_wsi.py \
  --dataset_name UNICORN \
  --extractor conch \
  --generator stem \
  --batch_size 4 \
  --sample_num 128 \
  --lr 1e-3 \
  --total_epochs 400 \
  --checkpoint_dir ./checkpoint
```

### 2. MoE Fusion Training

**ROI-level subtyping:**

```bash
python moe_roi.py \
  --task roisubtyping \
  --dataset_name BreakHis \
  --extractor conch \
  --generator stem \
  --fold 1 \
  --batch_size 128 \
  --lr 1e-4 \
  --total_epochs 300 \
  --checkpoint_dir ./checkpoint/
```

**WSI-level subtyping / survival:**

```bash
python moe_wsi.py \
  --task subtyping \
  --dataset_name TCGA \
  --extractor conch \
  --generator stem \
  --fold 1 \
  --batch_size 1 \
  --lr 1e-4 \
  --total_epochs 200 \
  --checkpoint_dir ./checkpoint/
```

### 3. Evaluation

**ROI-level:**

```bash
python evaluation_roi.py \
  --task roisubtyping \
  --dataset_name BreakHis \
  --extractor conch \
  --generator stem \
  --fold 1 \
  --checkpoint_dir ./checkpoint/
```

Metrics (accuracy, weighted precision/recall/F1, and ROC-AUC) are appended to `./result/<dataset_name>_<task>_result_<fold>.csv`.

**WSI-level:**

```bash
python evaluation.py \
  --dataset_name TCGA \
  --extractor conch \
  --generator stem \
  --fold 1 \
  --checkpoint_dir ./checkpoint/
```

### 4. Notes on Included Data

Only a minimal BreakHis sample (`1_conch.pt`, `1_label.pt`, `1.pt`) together with the label and fold1 split files is included in `Data/` for reference on the expected file structure. Full datasets and pretrained weights should be placed under `./Data/` and `./checkpoint/` following the same directory layout.
