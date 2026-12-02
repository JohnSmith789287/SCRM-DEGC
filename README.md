# Structure-Constrained Reference Matching and Dual-Evidence Gated Correction (SCRM-DEGC)

Official PyTorch implementation of **"Structure-Constrained Reference Matching and Dual-Evidence Gated Correction for Multi-Class Industrial Anomaly Detection"**.

## Overview

Unified multi-class industrial anomaly detection trains one shared model across diverse product categories without category-specific checkpoints. Built on a standardized **Class-Reference Residual Encoding (CRRE)** base, this repository implements:

- **CRRE (`scrm_degc/crre.py`)**: Unbiased float64 sample-weighted class normal reference grids and batch-independent per-image cosine routing over frozen ImageNet V1 Wide ResNet-50-2 patch embeddings (`36 x 36 x 1536`).
- **SCRM (`scrm_degc/scrm.py`)**: Structure-constrained reference matching using projected eight-neighbor relative edges (`64D` fixed PCA basis) under explicit appearance-relaxation ($\tau_s = 0.02$) and structural-improvement ($\rho = 0.9$) thresholds, paired with lossless reference-edge pre-caching and batched candidate-cost evaluation.
- **DEGC (`scrm_degc/degc.py`)**: Reference-conditioned dual-evidence gated correction (`115,584` learnable parameters) applying two independent Softmax gates over two shared 2-layer GELU experts to produce a zero-initialized additive logit refinement.

## Repository Structure

```text
.
├── configs/
│   ├── mvtec.json          # MVTec AD (15 classes, 100 epochs, BS 32)
│   ├── visa.json           # VisA (12 classes, 10 epochs, BS 32)
│   └── mpdd.json           # MPDD (6 classes, 100 epochs, BS 32)
├── scrm_degc/
│   ├── backbone.py         # Frozen Wide ResNet-50-2 patch extractor (layers 2 & 3)
│   ├── crre.py             # CRRE references, per-image routing, synthesis, BCE, readout
│   ├── scrm.py             # SCRM matcher + lossless edge cache & batched cost
│   ├── degc.py             # DEGC dual-evidence shared-expert gated correction
│   ├── model.py            # Unified model wrapper supporting all ablation variants
│   ├── datasets.py         # MVTec AD / VisA / MPDD loader + industrial perturbations
│   └── metrics.py          # Tie-aware I-AUROC, I-AP, P-AUROC, P-AP, non-dilated AUPRO@0.30
├── tests/
│   └── test_framework.py   # CPU unit tests & float64 scalar-oracle equivalence checks
├── train.py                # Unified multi-class training entrypoint
├── eval.py                 # Clean, perturbed, and hyperparameter-sweep evaluation
├── benchmark.py            # Single-image FP32 throughput, latency, and GPU memory profiler
├── requirements.txt
└── LICENSE
```

## Installation

Install PyTorch and torchvision matching your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Verify the installation with the CPU unit-test suite (no dataset or GPU required):

```bash
python tests/test_framework.py
```

## Dataset Layout

Arrange MVTec AD, VisA (MVTec-formatted split), MPDD, or any custom industrial dataset in the standard directory layout:

```text
<DATA_ROOT>/
  <category>/
    train/good/*.png
    test/good/*.png
    test/<defect_type>/*.png
    ground_truth/<defect_type>/*_mask.png   # or *.png
```

## Training

Train the full unified multi-class model (`CRRE + SCRM + DEGC`) in strict FP32 (`seed=0`, AMP/TF32 disabled):

```bash
# MVTec AD (15 classes, 100 epochs)
python train.py --config configs/mvtec.json --data-root /path/to/mvtec --output-dir runs/mvtec_full

# VisA (12 classes, 10 epochs)
python train.py --config configs/visa.json --data-root /path/to/visa --output-dir runs/visa_full

# MPDD (6 classes, 100 epochs)
python train.py --config configs/mpdd.json --data-root /path/to/mpdd --output-dir runs/mpdd_full
```

To run component ablations, pass `--variant {crre, crre_degc, crre_scrm, full}`. For offline environments, pass `--backbone-weights /path/to/wide_resnet50_2-95faca4d.pth`.

## Evaluation, Sensitivity Sweeps, and Perturbations

```bash
# Standard benchmark evaluation
python eval.py --checkpoint runs/mvtec_full/checkpoint_last.pth --data-root /path/to/mvtec --dataset mvtec

# SCRM inference sensitivity sweep (no retraining required)
python eval.py --checkpoint runs/mvtec_full/checkpoint_last.pth --data-root /path/to/mvtec --topk 4 --cost-ratio 0.8

# Industrial imaging perturbation evaluation (gaussian | color | rotation)
python eval.py --checkpoint runs/mvtec_full/checkpoint_last.pth --data-root /path/to/mvtec --perturbation color
```

## Single-Image FP32 Inference Benchmark

Profile uncached and cached SCRM inference on synthetic `288 x 288` inputs with randomly initialized model heads and reference grids (batch size 1, FP32):

```bash
python benchmark.py --num-classes 15 --warmup 20 --runs 100
```

## Results Reported in the Manuscript (%)

| Benchmark | Epochs / BS | I-AUROC | I-AP | P-AUROC | P-AP | AUPRO.30 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| MVTec AD (15 classes) | 100 / 32 | 98.36 | 99.49 | 97.90 | 59.27 | 89.23 |
| VisA (12 classes) | 10 / 32 | 92.63 | 94.78 | 97.93 | 36.05 | 87.99 |
| MPDD (6 classes) | 100 / 32 | 94.15 | 94.66 | 97.80 | 38.16 | 91.30 |

In the manuscript's MVTec AD experiment with the trained model, reference-edge pre-caching and batched candidate-cost evaluation reached **61.67 FPS** on an NVIDIA GeForce RTX 4090D (`288 x 288`, batch size 1, FP32). Median latency was `15.68 ms`, peak allocated memory was `681.09 MiB`, and the edge cache used `38.65 MiB`. The cached version preserved the predicted scores and maps in the matched evaluation.

## Acknowledgment

The reference-residual feature-synthesis formulation builds upon the open-source discriminative anomaly detection paradigm of SimpleNet and CRAS. All SCRM, lossless edge pre-caching, DEGC, and evaluation utilities in this repository are implemented cleanly as standalone PyTorch modules.

## Citation

If you find this code useful in your research, please cite our work:

```bibtex
@article{jiang2026scrmdegc,
  title   = {Structure-Constrained Reference Matching and Dual-Evidence Gated Correction for Multi-Class Industrial Anomaly Detection},
  author  = {Jiang, Xiaohu and Liu, Huiping and Liu, Zhangrui},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Submitted}
}
```
