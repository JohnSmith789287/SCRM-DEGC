"""Train a unified multi-class CRRE + SCRM + DEGC anomaly detection model."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from scrm_degc import (
    SCRMDEGCModel,
    SCRMMatcher,
    VARIANTS,
    build_frozen_backbone,
    compute_class_references,
    distance_guided_synthesis,
    dual_branch_bce_loss,
    save_checkpoint,
)
from scrm_degc.datasets import IndustrialImageDataset, scan_industrial_dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "dataset": "mvtec",
        "variant": "full",
        "epochs": 100,
        "batch_size": 32,
        "seed": 0,
        "workers": 4,
        "resize": 329,
        "crop": 288,
        "feature_dim": 1536,
        "hidden_dim": 64,
        "num_experts": 2,
        "adapter_lr": 1e-4,
        "adapter_weight_decay": 0.01,
        "head_lr": 2e-4,
        "head_weight_decay": 1e-5,
        "noise_std": 0.015,
        "synthesis_beta": 0.3,
        "smoothing_sigma": 4.0,
        "scrm_topk": 4,
        "scrm_pca_rank": 64,
        "scrm_pca_niter": 2,
        "scrm_pca_seed": 20261030,
        "scrm_cosine_slack": 0.02,
        "scrm_cost_ratio": 0.9,
    }
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    for key in ("dataset", "variant", "epochs", "batch_size", "seed", "workers"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


def train_one_step(
    model: SCRMDEGCModel,
    optimizers,
    raw_features: torch.Tensor,
    class_ids: torch.Tensor,
    noise: torch.Tensor,
    beta: float = 0.3,
) -> float:
    model.train()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    z = model.adapt(raw_features)
    # Single clean lookup shared across normal and synthetic paths; reference is detached.
    reference, _, _ = model.match_reference(z, class_ids=class_ids, collect_stats=False)
    synthetic = distance_guided_synthesis(z, reference, noise, beta=beta)

    # Concatenate normal and synthetic batches for joint training-mode BatchNorm updates.
    probs = model(
        torch.cat([z, synthetic], dim=0),
        torch.cat([reference, reference], dim=0),
    )
    loss = dual_branch_bce_loss(probs, num_normal=len(raw_features))
    if not torch.isfinite(loss):
        raise FloatingPointError("Encountered non-finite BCE training loss")

    loss.backward()
    for opt in optimizers:
        opt.step()
    return float(loss.detach())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--data-root", type=str, required=True, help="Root directory of MVTec-structured dataset")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save checkpoints and logs")
    parser.add_argument("--backbone-weights", type=str, default=None, help="Optional offline Wide ResNet-50-2 weights")
    parser.add_argument("--dataset", type=str, choices=("mvtec", "visa", "mpdd", "custom"), default=None)
    parser.add_argument("--variant", type=str, choices=VARIANTS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-every", type=int, default=10, help="Save intermediate checkpoint every N epochs (0=only last)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(int(cfg["seed"]))
    manifest = scan_industrial_dataset(args.data_root, dataset=cfg["dataset"])
    class_order: List[str] = manifest["class_order"]  # type: ignore[assignment]
    train_rows: List[Dict[str, Any]] = manifest["train"]  # type: ignore[assignment]

    print(f"Dataset: {cfg['dataset']} | classes: {len(class_order)} | normal train images: {len(train_rows)}")
    print(f"Variant: {cfg['variant']} | epochs: {cfg['epochs']} | batch_size: {cfg['batch_size']} | device: {device}")

    extractor = build_frozen_backbone(
        device=device,
        weights_path=args.backbone_weights,
        feature_dim=int(cfg["feature_dim"]),
        image_size=int(cfg["crop"]),
    )
    model = SCRMDEGCModel.from_variant(
        variant=cfg["variant"],
        feature_dim=int(cfg["feature_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
    ).to(device)

    optimizers = model.make_optimizers(
        adapter_lr=float(cfg["adapter_lr"]),
        adapter_wd=float(cfg["adapter_weight_decay"]),
        head_lr=float(cfg["head_lr"]),
        head_wd=float(cfg["head_weight_decay"]),
    )

    # Step 1: Build fixed unbiased sample-weighted class normal references under initial adapter A_0.
    t0 = time.monotonic()
    ref_banks = []
    with torch.no_grad():
        for cat in class_order:
            cat_rows = [r for r in train_rows if r["category"] == cat]
            cat_ds = IndustrialImageDataset(
                args.data_root, cat_rows, class_order, resize=int(cfg["resize"]), crop=int(cfg["crop"])
            )
            cat_loader = DataLoader(
                cat_ds,
                batch_size=int(cfg["batch_size"]),
                shuffle=False,
                num_workers=int(cfg["workers"]),
                pin_memory=device.type == "cuda",
            )

            def _cat_batches():
                for batch in cat_loader:
                    yield model.adapt(extractor(batch["image"]))

            ref_banks.append(compute_class_references(_cat_batches()))
    references = torch.stack(ref_banks).detach()
    grid = extractor.grid or (36, 36)
    print(f"Built fixed class references {tuple(references.shape)} in {time.monotonic() - t0:.2f}s")

    # Step 2: Fit fixed SCRM PCA basis U and pre-cache 8-neighbor reference edges if enabled.
    matcher = None
    if cfg["variant"] in ("crre_scrm", "full"):
        t_pca = time.monotonic()
        matcher = SCRMMatcher.fit(
            references=references,
            pca_rank=int(cfg["scrm_pca_rank"]),
            pca_niter=int(cfg["scrm_pca_niter"]),
            pca_seed=int(cfg["scrm_pca_seed"]),
            grid=grid,
            topk=int(cfg["scrm_topk"]),
            cost_ratio=float(cfg["scrm_cost_ratio"]),
            cosine_slack=float(cfg["scrm_cosine_slack"]),
            use_edge_cache=True,
        )
        print(
            f"Fitted SCRM PCA{cfg['scrm_pca_rank']} & pre-cached reference edges "
            f"({matcher.cache_bytes() / (1024 ** 2):.2f} MiB) in {time.monotonic() - t_pca:.2f}s"
        )
    model.set_references(references, matcher)

    # Step 3: Joint multi-class training loop.
    train_ds = IndustrialImageDataset(
        args.data_root, train_rows, class_order, resize=int(cfg["resize"]), crop=int(cfg["crop"])
    )
    shuffle_gen = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        drop_last=False,
        num_workers=int(cfg["workers"]),
        pin_memory=device.type == "cuda",
        generator=shuffle_gen,
    )

    history = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        ep_start = time.monotonic()
        loss_sum = 0.0
        for batch in train_loader:
            with torch.no_grad():
                raw = extractor(batch["image"])
            class_ids = batch["class_id"].to(device, non_blocking=True)
            noise = torch.normal(0.0, float(cfg["noise_std"]), raw.shape, device="cpu").to(device)
            loss_sum += train_one_step(
                model=model,
                optimizers=optimizers,
                raw_features=raw,
                class_ids=class_ids,
                noise=noise,
                beta=float(cfg["synthesis_beta"]),
            )

        mean_loss = loss_sum / len(train_loader)
        ep_sec = time.monotonic() - ep_start
        history.append({"epoch": epoch, "mean_bce": mean_loss, "seconds": round(ep_sec, 3)})
        print(f"Epoch {epoch:03d}/{int(cfg['epochs']):03d} | mean_bce={mean_loss:.5f} | time={ep_sec:.2f}s")

        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(out_dir / f"epoch_{epoch:03d}.pth", model, class_order, cfg["variant"], epoch, cfg)

    last_path = out_dir / "checkpoint_last.pth"
    save_checkpoint(last_path, model, class_order, cfg["variant"], int(cfg["epochs"]), cfg)
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Saved final checkpoint to {last_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
