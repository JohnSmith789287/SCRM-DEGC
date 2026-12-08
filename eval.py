"""Evaluate a trained StructRef-AD checkpoint on clean or perturbed benchmarks with optional diagnostics."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from structref_ad import build_frozen_backbone, load_checkpoint, patch_scores_to_anomaly_maps
from structref_ad.datasets import (
    MASK_MODES,
    IndustrialImageDataset,
    load_ground_truth_mask,
    scan_industrial_dataset,
)
from structref_ad.metrics import image_metrics, pixel_metrics, region_weights_for_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pth)")
    parser.add_argument("--data-root", type=str, required=True, help="Root directory of dataset")
    parser.add_argument("--dataset", type=str, choices=("mvtec", "visa", "mpdd", "custom"), default="mvtec")
    parser.add_argument("--backbone-weights", type=str, default=None, help="Optional offline Wide ResNet-50-2 weights")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--perturbation", type=str, choices=("none", "gaussian", "color", "rotation"), default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-mode", type=str, choices=MASK_MODES, default="nearest")
    parser.add_argument("--smoothing-sigma", type=float, default=None, help="Override Gaussian smoothing sigma")
    parser.add_argument("--topk", type=int, default=None, help="Override SCRM shortlist length K at inference")
    parser.add_argument("--cost-ratio", type=float, default=None, help="Override SCRM cost ratio rho at inference")
    parser.add_argument("--cosine-slack", type=float, default=None, help="Override SCRM appearance slack tau_s")
    parser.add_argument("--no-edge-cache", action="store_true", help="Disable SCRM reference-edge pre-caching")
    parser.add_argument("--diagnostics", action="store_true", help="Collect SCRM reassignment & DEGC gate diagnostics")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write JSON metrics")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    model, payload = load_checkpoint(args.checkpoint, device=device, use_edge_cache=not args.no_edge_cache)
    cfg = payload.get("config", {})
    resize = int(cfg.get("resize", 329))
    crop = int(cfg.get("crop", 288))
    sigma = float(args.smoothing_sigma if args.smoothing_sigma is not None else cfg.get("smoothing_sigma", 4.0))
    class_order: List[str] = list(payload["class_order"])

    if model.matcher is not None and any(v is not None for v in (args.topk, args.cost_ratio, args.cosine_slack)):
        model.matcher.set_parameters(
            topk=args.topk if args.topk is not None else model.matcher.topk,
            cost_ratio=args.cost_ratio if args.cost_ratio is not None else model.matcher.cost_ratio,
            cosine_slack=args.cosine_slack if args.cosine_slack is not None else model.matcher.cosine_slack,
        )

    extractor = build_frozen_backbone(
        device=device,
        weights_path=args.backbone_weights,
        feature_dim=model.feature_dim,
        image_size=crop,
    )

    manifest = scan_industrial_dataset(args.data_root, dataset=args.dataset, categories=class_order)
    test_rows: List[Dict[str, Any]] = manifest["test"]  # type: ignore[assignment]
    test_ds = IndustrialImageDataset(
        args.data_root,
        test_rows,
        class_order,
        resize=resize,
        crop=crop,
        perturbation=args.perturbation,
        seed=args.seed,
    )
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    predictions: List[Dict[str, Any]] = []
    route_correct = 0
    diag_accum: Dict[str, Any] = {
        "scrm_total_tokens": 0,
        "scrm_changed_tokens": 0,
        "gate_app_sum": None,
        "gate_res_sum": None,
        "gate_app_sq_sum": None,
        "gate_res_sq_sum": None,
        "gate_tokens": 0,
        "gate_tv_sum": 0.0,
        "gate_tv_sq_sum": 0.0,
        "slot_counts": np.zeros(model.bank.num_slots, dtype=np.int64) if model.bank is not None else None,
    }

    with torch.inference_mode():
        for batch in loader:
            raw = extractor(batch["image"])
            if args.diagnostics and model.use_exemplars:
                z = model.adapt(raw)
                match_out = model.match_exemplar(
                    raw, class_ids=None, sample_ids=None, collect_stats=True
                )
                reference = model.gather_adapted_reference(match_out["slot_ids"], match_out["positions"])
                logits, degc_out = model.logits_with_details(z, reference)
                patch_probs = torch.sigmoid(logits)
                pred_ids = match_out["pred_class_ids"]

                if match_out["stats"] is not None:
                    diag_accum["scrm_total_tokens"] += int(match_out["stats"]["tokens"])
                    diag_accum["scrm_changed_tokens"] += int(match_out["stats"]["changed"])
                if diag_accum["slot_counts"] is not None:
                    flat_slots = match_out["slot_ids"].detach().cpu().numpy().reshape(-1)
                    diag_accum["slot_counts"] += np.bincount(flat_slots, minlength=len(diag_accum["slot_counts"]))
                if degc_out is not None:
                    az = degc_out["gate_appearance"].detach().double().reshape(-1, model.num_experts)
                    ar = degc_out["gate_residual"].detach().double().reshape(-1, model.num_experts)
                    tv = 0.5 * (az - ar).abs().sum(dim=-1)
                    if diag_accum["gate_app_sum"] is None:
                        diag_accum["gate_app_sum"] = np.zeros(model.num_experts, dtype=np.float64)
                        diag_accum["gate_res_sum"] = np.zeros(model.num_experts, dtype=np.float64)
                        diag_accum["gate_app_sq_sum"] = np.zeros(model.num_experts, dtype=np.float64)
                        diag_accum["gate_res_sq_sum"] = np.zeros(model.num_experts, dtype=np.float64)
                    diag_accum["gate_app_sum"] += az.sum(dim=0).cpu().numpy()
                    diag_accum["gate_res_sum"] += ar.sum(dim=0).cpu().numpy()
                    diag_accum["gate_app_sq_sum"] += az.square().sum(dim=0).cpu().numpy()
                    diag_accum["gate_res_sq_sum"] += ar.square().sum(dim=0).cpu().numpy()
                    diag_accum["gate_tokens"] += int(len(tv))
                    diag_accum["gate_tv_sum"] += float(tv.sum().item())
                    diag_accum["gate_tv_sq_sum"] += float(tv.square().sum().item())
            else:
                patch_probs, pred_ids = model.predict_raw(raw)

            grid = extractor.grid or (36, 36)
            maps, img_scores = patch_scores_to_anomaly_maps(
                patch_probs.reshape(len(patch_probs), grid[0], grid[1]),
                size=(crop, crop),
                sigma=sigma,
            )
            true_ids = batch["class_id"].tolist()
            pred_list = pred_ids.cpu().tolist() if pred_ids is not None else None
            for j, sample_idx in enumerate(batch["index"].tolist()):
                if pred_list is not None:
                    route_correct += int(pred_list[j] == true_ids[j])
                predictions.append(
                    {
                        "index": sample_idx,
                        "row": test_rows[sample_idx],
                        "map": maps[j],
                        "score": float(img_scores[j]),
                    }
                )

    per_class: Dict[str, Dict[str, float]] = {}
    empty_abnormal_masks = 0
    for cat in class_order:
        group = [p for p in predictions if p["row"]["category"] == cat]
        y_img = np.array([int(p["row"]["label"]) for p in group], dtype=bool)
        s_img = np.array([p["score"] for p in group], dtype=np.float64)
        img_res = image_metrics(y_img, s_img)

        gt_masks, reg_weights = [], []
        total_regions = 0
        for p in group:
            mask = load_ground_truth_mask(
                args.data_root,
                p["row"],
                sample_index=p["index"],
                resize=resize,
                crop=crop,
                perturbation=args.perturbation,
                seed=args.seed,
                mask_mode=args.mask_mode,
            )
            if int(p["row"]["label"]) == 1 and not mask.any():
                empty_abnormal_masks += 1
            w, n_reg = region_weights_for_mask(mask)
            gt_masks.append(mask.reshape(-1))
            reg_weights.append(w.reshape(-1))
            total_regions += n_reg

        pix_res = pixel_metrics(
            np.concatenate(gt_masks),
            np.concatenate([p["map"].reshape(-1) for p in group]),
            np.concatenate(reg_weights),
            total_regions,
            max_fpr=0.30,
        )
        per_class[cat] = {k: round(v * 100.0, 4) for k, v in {**img_res, **pix_res}.items() if v is not None}
        for p in group:
            p.pop("map", None)
        gc.collect()

    metric_names = ("I-AUROC", "I-AP", "P-AUROC", "P-AP", "AUPRO")
    macro = {
        m: round(float(np.mean([per_class[c][m] for c in class_order if m in per_class[c]])), 2)
        for m in metric_names
    }
    routing_acc = round(100.0 * route_correct / len(test_rows), 2) if model.use_exemplars else None

    diag_summary: Dict[str, Any] = {"empty_abnormal_masks": empty_abnormal_masks}
    if args.diagnostics and model.use_exemplars:
        if diag_accum["scrm_total_tokens"] > 0:
            diag_summary["scrm_changed_pct"] = round(
                100.0 * diag_accum["scrm_changed_tokens"] / diag_accum["scrm_total_tokens"], 4
            )
        n_tok = diag_accum["gate_tokens"]
        if n_tok > 0:
            app_mean = diag_accum["gate_app_sum"] / n_tok
            res_mean = diag_accum["gate_res_sum"] / n_tok
            app_std = np.sqrt(np.maximum(0.0, diag_accum["gate_app_sq_sum"] / n_tok - app_mean ** 2))
            res_std = np.sqrt(np.maximum(0.0, diag_accum["gate_res_sq_sum"] / n_tok - res_mean ** 2))
            tv_mean = diag_accum["gate_tv_sum"] / n_tok
            tv_std = float(np.sqrt(max(0.0, diag_accum["gate_tv_sq_sum"] / n_tok - tv_mean ** 2)))
            diag_summary["degc_app_usage"] = [round(float(x), 4) for x in app_mean]
            diag_summary["degc_res_usage"] = [round(float(x), 4) for x in res_mean]
            diag_summary["degc_app_spatial_std"] = round(float(app_std.mean()), 4)
            diag_summary["degc_res_spatial_std"] = round(float(res_std.mean()), 4)
            diag_summary["degc_tv_mean"] = round(float(tv_mean), 4)
            diag_summary["degc_tv_std"] = round(tv_std, 4)
        if diag_accum["slot_counts"] is not None:
            used_slots = int((diag_accum["slot_counts"] > 0).sum())
            diag_summary["active_exemplar_slots"] = f"{used_slots}/{len(diag_accum['slot_counts'])}"

    route_str = f"{routing_acc:.2f}%" if routing_acc is not None else "N/A"
    print(
        f"\nEvaluation ({args.dataset}, variant={model.variant}, epoch={payload.get('epoch')}, "
        f"mask={args.mask_mode}, sigma={sigma}, pert={args.perturbation}, "
        f"routing_acc={route_str}, empty_abn_masks={empty_abnormal_masks}):"
    )
    print(f"{'Category':16s} | {'I-AUROC':>8s} | {'I-AP':>8s} | {'P-AUROC':>8s} | {'P-AP':>8s} | {'AUPRO':>8s}")
    print("-" * 70)
    for cat in class_order:
        row = per_class[cat]
        print(
            f"{cat:16s} | {row.get('I-AUROC', 0):8.2f} | {row.get('I-AP', 0):8.2f} | "
            f"{row.get('P-AUROC', 0):8.2f} | {row.get('P-AP', 0):8.2f} | {row.get('AUPRO', 0):8.2f}"
        )
    print("-" * 70)
    print(
        f"{'Macro-Avg':16s} | {macro['I-AUROC']:8.2f} | {macro['I-AP']:8.2f} | "
        f"{macro['P-AUROC']:8.2f} | {macro['P-AP']:8.2f} | {macro['AUPRO']:8.2f}"
    )
    if args.diagnostics:
        print(f"Diagnostics: {json.dumps(diag_summary, indent=2)}")

    if args.output_json:
        summary = {
            "dataset": args.dataset,
            "variant": model.variant,
            "epoch": payload.get("epoch"),
            "mask_mode": args.mask_mode,
            "smoothing_sigma": sigma,
            "perturbation": args.perturbation,
            "routing_accuracy_pct": routing_acc,
            "macro_pct": macro,
            "per_class_pct": per_class,
            "diagnostics": diag_summary,
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
