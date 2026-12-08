# StructRef-AD: Multi-Pose Reference Matching and Gated Scoring for Industrial Visual Inspection

Official PyTorch implementation of **"Multi-pose reference matching and gated scoring for industrial visual inspection"** (submitted to *Displays*).

## Overview

**StructRef-AD** trains one shared discriminative detector per benchmark on defect-free images with known product categories and evaluates on unlabeled test images across unaligned part poses. Built on a frozen ImageNet-1K V1 Wide ResNet-50-2 backbone (`36 x 36 x 1536` patch grid for `288 x 288` cropped inputs) and SimpleNet-style isotropic Gaussian feature synthesis, the framework combines three components:

- **Structural Exemplar Bank & Identity-Anchored Adapter (`structref_ad/seb.py`)**: Retains $R = 4$ unaveraged normal pose medoids per class selected by deterministic float64 cosine $k$-medoids in 3,072-D L2-normalized $[\mathrm{GAP}, \mathrm{GMP}]$ descriptor space, performs batch-independent all-slot routing at test time (with leave-one-out self-exclusion during training for $R > 1$), and maps query and matched exemplar patches through a shared identity-anchored residual adapter $A_\theta(f) = f + W_a f$ ($W_a^{(0)} = 0$).
- **Cross-Pose Edge-PCA SCRM (`structref_ad/scrm.py`)**: Reranks the joint top-$K$ ($K = 4$) cross-pose patch shortlist over the routed class's $R$ grids using eight-neighbor relative edges in an uncentered 64-D PCA subspace (`center=False`), under appearance-slack ($\tau_s = 0.01$) and strict structural cost-reduction ($\rho = 0.85$) criteria with no additional trainable parameters. Five static reference-edge tensors (154.63 MiB FP32 for $15 \times 4$ slots) are pre-cached once offline for batched $[B, L, K]$ evaluation with bit-identical outputs.
- **Dual-Evidence Gated Correction (`structref_ad/degc.py`)**: Projects adapted appearance $z$ and stop-gradient reference $c$ via a tied bias-free linear map $W$ ($u = Wz$, $m = W\,\mathrm{stopgrad}(c)$, $v = u - m$), forms a token-wise LayerNorm interaction state, and applies two bounded-tanh ($\beta = 2.0$) GELU gates over two shared bias-free nonlinear experts to add a zero-initialized logit correction (127,680 trainable parameters). Supports `gate_mode` in `{"reference", "res_only", "static"}`.

## Repository Structure

```text
.
├── configs/
│   ├── mvtec.json          # MVTec AD (15 classes, 100 epochs, BS 32, R=4, E=2)
│   ├── visa.json           # VisA (12 classes, 20 epochs, BS 32, R=4, E=2)
│   └── mpdd.json           # MPDD (6 classes, 100 epochs, BS 32, R=4, E=2)
├── structref_ad/
│   ├── __init__.py
│   ├── backbone.py         # Frozen ImageNet-1K V1 Wide ResNet-50-2 (layers 2 & 3)
│   ├── seb.py              # SEB k-medoids bank, routing, residual adapter, discriminator, readout
│   ├── scrm.py             # Cross-pose Edge-PCA SCRM + static reference-edge cache
│   ├── degc.py             # DEGC dual-evidence gated correction (reference / res_only / static)
│   ├── model.py            # Unified StructRefADModel wrapper + checkpoint I/O
│   ├── datasets.py         # MVTec AD / VisA / MPDD loader, nearest masks, digital perturbations
│   └── metrics.py          # Tie-aware I-AUROC, I-AP, P-AUROC, P-AP, non-dilated AUPRO@0.30
├── tests/
│   └── test_framework.py   # CPU unit tests, float64 scalar-oracle SCRM & exact parameter checks
├── train.py                # Multi-class training entrypoint (fixed final checkpoint)
├── eval.py                 # Clean, perturbed, SCRM sensitivity sweep, and diagnostic evaluation
├── benchmark.py            # Single-image FP32 throughput, latency, and peak allocated VRAM profiler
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

Arrange [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff) (MVTec-formatted multi-class split), [MPDD](https://github.com/stepanje/MPDD), or any custom industrial dataset in the standard directory layout:

```text
<DATA_ROOT>/
  <category>/
    train/good/*.png
    test/good/*.png
    test/<defect_type>/*.png
    ground_truth/<defect_type>/*_mask.png   # or *.png
```

## Training

Train the full StructRef-AD model in FP32 (`seed=0`, TF32 disabled, fixed final checkpoint saved to `checkpoint_last.pth`):

```bash
# MVTec AD (15 classes, 100 epochs)
python train.py --config configs/mvtec.json --data-root /path/to/mvtec --output-dir runs/mvtec_full --cache-features

# VisA (12 classes, 20 epochs)
python train.py --config configs/visa.json --data-root /path/to/visa --output-dir runs/visa_full --cache-features

# MPDD (6 classes, 100 epochs)
python train.py --config configs/mpdd.json --data-root /path/to/mpdd --output-dir runs/mpdd_full --cache-features
```

Component and gate-mode ablations are selected via `--variant {simplenet, seb, seb_scrm, seb_degc, full}`, `--gate-mode {reference, res_only, static}`, and `--exemplars-per-class {1, 2, 4, 8}`. For offline environments, pass `--backbone-weights /path/to/wide_resnet50_2-95faca4d.pth`.

## Evaluation, Sensitivity Sweeps, and Digital Perturbations

```bash
# Standard final-checkpoint evaluation with SCRM/DEGC diagnostics
python eval.py \
  --checkpoint runs/mvtec_full/checkpoint_last.pth \
  --data-root /path/to/mvtec \
  --dataset mvtec \
  --mask-mode nearest \
  --diagnostics \
  --output-json runs/mvtec_full/eval_clean.json

# Exploratory SCRM inference sensitivity sweep (fixed weights)
python eval.py \
  --checkpoint runs/mvtec_full/checkpoint_last.pth \
  --data-root /path/to/mvtec \
  --dataset mvtec \
  --topk 8 --cost-ratio 0.85 --cosine-slack 0.01

# Deterministic digital RGB perturbations (rotation | gaussian | color)
python eval.py \
  --checkpoint runs/mvtec_full/checkpoint_last.pth \
  --data-root /path/to/mvtec \
  --dataset mvtec \
  --perturbation rotation --seed 0
```

## Single-Image FP32 Inference Benchmark

Profile uncached and cached single-image FP32 inference (`288 x 288`, batch size 1, 20 warmup + 100 CUDA-synchronized runs):

```bash
python benchmark.py --variant full --num-classes 15 --exemplars-per-class 4 --warmup 20 --runs 100
```

## Results Reported in the Manuscript (Seed 0, Fixed Final Checkpoint, %)

| Benchmark | Epochs / BS | Routing | I-AUROC | I-AP | P-AUROC | P-AP | AUPRO |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MVTec AD (15 classes) | 100 / 32 | 100.00 | 98.42 | 99.50 | 97.79 | 59.64 | 90.18 |
| VisA (12 classes) | 20 / 32 | 100.00 | 92.44 | 94.32 | 97.77 | 38.42 | 83.66 |
| MPDD (6 classes) | 100 / 32 | 100.00 | 95.37 | 97.16 | 96.87 | 38.22 | 88.02 |

On an NVIDIA GeForce RTX 4090 D (`288 x 288`, batch size 1, FP32, 15 classes $\times$ 4 exemplars), pre-caching the five static SCRM reference-edge tensors (`154.63 MiB`) raises full-model (`8.393M` trainable parameters) throughput from **45.23 FPS** (`22.09 ms`) to **78.29 FPS** (`12.80 ms` median, `12.92 ms` P95, `1,538.98 MiB` peak allocated VRAM) with bit-identical outputs, compared with `9.35 ms` / `106.08 FPS` / `890.48 MiB` for the same-codebase SimpleNet control (`3.839M`) and `10.80 ms` / `92.69 FPS` / `1,365.35 MiB` for SEB alone (`8.265M`).

## Acknowledgment

The discriminative feature-synthesis pipeline builds on [SimpleNet](https://github.com/DonaldRR/SimpleNet) (Liu et al., CVPR 2023). Benchmark datasets are provided by their original authors under their respective licenses ([MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff), [MPDD](https://github.com/stepanje/MPDD)).

## License

Released under the [MIT License](LICENSE).
