"""Exact tie-aware evaluation metrics: I-AUROC, I-AP, P-AUROC, P-AP, and AUPRO@0.30."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def image_metrics(target: np.ndarray, score: np.ndarray) -> Dict[str, Optional[float]]:
    y = np.asarray(target, dtype=bool).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or not np.isfinite(s).all():
        raise ValueError("Invalid image-level metric inputs")
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return {"I-AUROC": None, "I-AP": None}
    order = np.argsort(s, kind="stable")[::-1]
    sorted_s = s[order]
    end = np.r_[np.flatnonzero(sorted_s[1:] != sorted_s[:-1]), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[end]
    fp = (end + 1) - tp
    recall = tp / pos
    auroc = _trapz(np.r_[0.0, recall], np.r_[0.0, fp / neg])
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * (tp / (end + 1))))
    return {"I-AUROC": auroc, "I-AP": ap}


def region_weights_for_mask(binary_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Assign equal weight 1/area to each 8-connected foreground defect region."""
    labels, count = ndimage.label(binary_mask, structure=np.ones((3, 3), dtype=np.uint8))
    weights = np.zeros(binary_mask.shape, dtype=np.float64)
    if count > 0:
        areas = np.bincount(labels.reshape(-1))
        weights[binary_mask] = 1.0 / areas[labels[binary_mask]]
    return weights, int(count)


def pixel_metrics(
    target: np.ndarray,
    score: np.ndarray,
    region_weights: np.ndarray,
    region_count: int,
    max_fpr: float = 0.30,
) -> Dict[str, Optional[float]]:
    """Compute tie-aware P-AUROC, P-AP, and standard non-dilated AUPRO@0.30."""
    y = np.asarray(target, dtype=bool).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    w = np.asarray(region_weights, dtype=np.float64).reshape(-1)
    if not 0.0 < max_fpr <= 1.0:
        raise ValueError("max_fpr must lie in (0, 1]")
    if len(y) != len(s) or len(s) != len(w):
        raise ValueError("Pixel metric array length mismatch")
    if not np.isfinite(s).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Non-finite or negative pixel metric input")

    positive = int(y.sum())
    negative = len(y) - positive
    if positive == 0 or negative == 0 or region_count == 0:
        return {"P-AUROC": None, "P-AP": None, "AUPRO": None}
    if not np.isclose(w.sum(), region_count, rtol=1e-10, atol=1e-10):
        raise ValueError("Region weights must sum to region_count")
    if np.any(w[~y] != 0):
        raise ValueError("Background pixels cannot carry region overlap weight")

    order = np.argsort(s, kind="stable")[::-1]
    sorted_s = s[order]
    end = np.r_[np.flatnonzero(sorted_s[1:] != sorted_s[:-1]), len(s) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[end]
    fp = (end + 1) - tp
    region_overlap = np.cumsum(w[order], dtype=np.float64)[end] / region_count

    recall = tp / positive
    precision = tp / (tp + fp)
    fpr = np.r_[0.0, fp / negative]
    tpr = np.r_[0.0, recall]
    pro = np.r_[0.0, region_overlap]

    auroc = _trapz(tpr, fpr)
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    selected = fpr <= max_fpr
    x, y_pro = fpr[selected], pro[selected]
    if x[-1] < max_fpr:
        next_idx = int(np.flatnonzero(fpr > max_fpr)[0])
        right_x, right_y = fpr[next_idx], pro[next_idx]
        at_cutoff = y_pro[-1] + (right_y - y_pro[-1]) * (max_fpr - x[-1]) / (right_x - x[-1])
        x = np.r_[x, max_fpr]
        y_pro = np.r_[y_pro, at_cutoff]
    aupro = _trapz(y_pro, x) / max_fpr

    return {"P-AUROC": auroc, "P-AP": ap, "AUPRO": aupro}
