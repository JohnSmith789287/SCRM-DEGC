"""Single-image FP32 throughput, latency, and peak allocated VRAM profiler for StructRef-AD."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from structref_ad import (
    VARIANTS,
    EdgePCASCRMMatcher,
    StructRefADModel,
    StructuralExemplarBank,
    build_frozen_backbone,
    compute_global_descriptor,
    patch_scores_to_anomaly_maps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=str, choices=VARIANTS, default="full")
    parser.add_argument("--num-classes", type=int, default=15)
    parser.add_argument("--exemplars-per-class", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone-weights", type=str, default=None)
    return parser.parse_args()


def profile_mode(
    extractor,
    model: StructRefADModel,
    bank: StructuralExemplarBank,
    device: torch.device,
    use_edge_cache: bool,
    warmup: int,
    runs: int,
) -> dict:
    matcher = None
    if model.use_scrm:
        matcher = EdgePCASCRMMatcher.fit(exemplars=bank.exemplars, use_edge_cache=use_edge_cache)
    model.set_bank(bank if model.use_exemplars else None, matcher)
    model.eval()
    model.build_adapted_exemplar_cache()

    sample = torch.randn(1, 3, 288, 288)
    if device.type == "cuda":
        sample = sample.pin_memory()
        torch.cuda.reset_peak_memory_stats(device)

    def _forward_once() -> None:
        raw = extractor(sample.to(device, non_blocking=True))
        patch_probs, _ = model.predict_raw(raw)
        grid = extractor.grid or (36, 36)
        patch_scores_to_anomaly_maps(patch_probs.reshape(1, grid[0], grid[1]), size=(288, 288), sigma=4.0)

    with torch.inference_mode():
        for _ in range(warmup):
            _forward_once()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms = []
        total_start = time.perf_counter()
        for _ in range(runs):
            t0 = time.perf_counter()
            _forward_once()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_elapsed = time.perf_counter() - total_start

    peak_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    return {
        "cached": use_edge_cache,
        "median_ms": float(np.median(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "fps": float(runs / total_elapsed),
        "peak_alloc_mib": float(peak_mib),
        "edge_cache_mib": 0.0 if matcher is None else matcher.cache_bytes() / (1024 ** 2),
    }


def main() -> int:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    extractor = build_frozen_backbone(device=device, weights_path=args.backbone_weights)
    model = StructRefADModel.from_variant(args.variant).to(device).eval()

    total_slots = args.num_classes * args.exemplars_per_class
    exemplars = torch.randn(total_slots, 36 * 36, 1536, device=device)
    descriptors = compute_global_descriptor(exemplars)
    slot_class_ids = torch.arange(args.num_classes, device=device).repeat_interleave(args.exemplars_per_class)
    slot_sample_ids = torch.arange(total_slots, device=device)
    bank = StructuralExemplarBank(
        exemplars=exemplars,
        descriptors=descriptors,
        slot_class_ids=slot_class_ids,
        slot_sample_ids=slot_sample_ids,
        num_classes=args.num_classes,
        exemplars_per_class=args.exemplars_per_class,
    )

    modes = (False, True) if model.use_scrm else (False,)
    for use_cache in modes:
        res = profile_mode(extractor, model, bank, device, use_cache, args.warmup, args.runs)
        label = f"{args.variant} (cached)" if use_cache else f"{args.variant} (uncached)"
        print(
            f"{label:22s} | median={res['median_ms']:6.2f} ms | p95={res['p95_ms']:6.2f} ms | "
            f"FPS={res['fps']:6.2f} | peak_mem={res['peak_alloc_mib']:6.2f} MiB | "
            f"cache={res['edge_cache_mib']:6.2f} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
