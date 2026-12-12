# HARC-Net

Official PyTorch implementation of **HARC-Net** (*Statistics-Routed Multi-Scale Compensation and Bilevel Optimization for Underwater Image Enhancement*).

## Overview

Underwater images frequently suffer from spatially non-uniform degradations caused by wavelength-selective absorption and distance-dependent light scattering. HARC-Net addresses this challenge with two core components:

- **HARC Fusion Module (`models/modules/trlc.py`)**: Combines normalized global linear attention with a multi-scale depthwise convolution local compensation branch (`3x3`, `5x5`, `7x7`), guided by a lightweight feature-statistic router (`264` parameters across both fusion sites) driven by regional gradient energy ratio ($\tau$) and global channel covariance statistics ($\rho, \kappa$).
- **First-Order Gradient-Aligned Bilevel Optimization (`engine.py`)**: Decouples router parameters ($\phi$) and backbone feature parameters ($\theta$) onto disjoint upper/lower training subsets with a gradient-alignment projection update, eliminating second-order Hessian inversion overhead while preventing router overfitting.

## Repository Structure

```text
HARC-Net/
├── models/
│   ├── backbone.py          # Encoder-bottleneck-decoder backbone with two HARC fusion sites
│   ├── metadata.py          # Model parameter and architecture summary utilities
│   └── modules/
│       ├── blocks.py        # DEBlock and DEABlock building blocks
│       ├── cga.py           # Content-guided attention module
│       ├── deconv.py        # Detail-enhanced convolution layers
│       └── trlc.py          # Statistics-routed multi-scale local compensation (HARC fusion)
├── engine.py                # Bilevel first-order gradient-alignment optimizer step
├── losses.py                # Lower-level L1+SSIM and upper-level MSE objectives
├── data.py                  # Paired RGB dataset loader and disjoint split verification
├── datasets.py              # Dataset registry (LSUI, EUVP, UIEB, U45)
├── prepare_data.py          # EUVP manifest preparation utility
├── prepare_datasets.py      # LSUI / UIEB / U45 manifest preparation utility
├── config.py                # Configuration loader
├── train.py                 # Main training entry point
├── evaluate.py              # Paired validation evaluation script
├── infer.py                 # Native-resolution inference script
├── metrics.py               # PSNR, SSIM, LPIPS, and PCQI evaluation protocol
├── utils.py                 # General utilities
└── requirements.txt         # Python dependencies
```

## Installation

Python 3.10+ and PyTorch 2.1+ are recommended:

```bash
pip install torch==2.1.0 torchvision==0.16.0
pip install -r requirements.txt
```

## Pretrained Weights

Pretrained inference weights (`HARC-Net_LSUI_best.pt`, `HARC-Net_EUVP_best.pt`, `HARC-Net_UIEB_best.pt`) are hosted on Google Drive:

- Google Drive: https://drive.google.com/drive/folders/1Vok6_z8pXpmvkFaGh821_YDx_hDbm3w9

## Quick Start

### Inference

```bash
python infer.py --dataset EUVP --weights /path/to/HARC-Net_EUVP_best.pt
python infer.py --dataset LSUI --weights /path/to/HARC-Net_LSUI_best.pt
python infer.py --dataset UIEB --weights /path/to/HARC-Net_UIEB_best.pt
python infer.py --dataset U45 --weights /path/to/HARC-Net_UIEB_best.pt --trained-dataset UIEB --checkpoint-selection best
```

### Training

Prepare paired dataset manifests (`inner.csv` / `outer.csv` with an 80%/20% disjoint split and `val.csv`), then run:

```bash
python train.py --config /path/to/config.json --dataset EUVP --batch-size 16 --epochs 500
```
