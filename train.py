"""Train StructRef-AD multi-class industrial anomaly detection models (SimpleNet / SEB / SCRM / DEGC)."""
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

from structref_ad import (
    GATE_MODES,
    VARIANTS,
    EdgePCASCRMMatcher,
    StructRefADModel,
    StructuralExemplarBank,
    build_frozen_backbone,
    compute_global_descriptor,
    dual_branch_bce_loss,
    save_checkpoint,
    select_class_pose_clusters,
    synthesize_anomalies,
)
from structref_ad.datasets import IndustrialImageDataset, scan_industrial_dataset
from structref_ad.seb import SYNTHESIS_MODES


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
        "gate_hidden_dim": 32,
        "num_experts": 2,
        "gate_mode": "reference",
        "gate_bound": 2.0,
        "gate_balance_weight": 0.0,
        "residual_adapter": True,
        "multi_grid": True,
        "exemplars_per_class": 4,
        "cluster_topk": 1,
        "adapter_lr": 1e-4,
        "adapter_weight_decay": 0.01,
        "head_lr": 2e-4,
        "head_weight_decay": 1e-5,
        "lr_schedule": "cosine",
        "min_lr_ratio": 0.05,
        "noise_std": 0.015,
        "synthesis_mode": "isotropic",
        "synthesis_gamma": 0.25,
        "synthesis_scale_min": 0.7,
        "synthesis_scale_max": 1.5,
        "smoothing_sigma": 4.0,
        "scrm_topk": 4,
        "scrm_pca_rank": 64,
        "scrm_pca_niter": 4,
        "scrm_cosine_slack": 0.01,
        "scrm_cost_ratio": 0.85,
    }
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    cli_overrides = (
        "dataset",
        "variant",
        "epochs",
        "batch_size",
        "seed",
        "workers",
        "exemplars_per_class",
        "cluster_topk",
        "num_experts",
        "gate_mode",
        "gate_bound",
        "gate_balance_weight",
        "lr_schedule",
        "synthesis_mode",
        "synthesis_gamma",
        "noise_std",
        "scrm_topk",
        "scrm_cosine_slack",
        "scrm_cost_ratio",
    )
    for key in cli_overrides:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.no_residual_adapter:
        cfg["residual_adapter"] = False
    if args.single_grid:
        cfg["multi_grid"] = False
    return cfg


@torch.no_grad()
def build_exemplar_bank(
    extractor,
    data_root: str | Path,
    train_rows: List[Dict[str, Any]],
    class_order: List[str],
    num_exemplars: int,
    cluster_topk: int,
    resize: int,
    crop: int,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> StructuralExemplarBank:
    """Build R pose-cluster denoised prototype grids per class in frozen backbone space."""
    proto_grids: List[torch.Tensor] = []
    proto_descs: List[torch.Tensor] = []
    slot_class_ids: List[int] = []
    slot_sample_ids: List[int] = []

    for class_idx, cat in enumerate(class_order):
        cat_rows = [r for r in train_rows if r["category"] == cat]
        cat_ds = IndustrialImageDataset(data_root, cat_rows, class_order, resize=resize, crop=crop)
        cat_loader = DataLoader(
            cat_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )

        desc_chunks: List[torch.Tensor] = []
        for batch in cat_loader:
            raw = extractor(batch["image"])
            desc_chunks.append(compute_global_descriptor(raw).cpu())
        all_descs = torch.cat(desc_chunks, dim=0)

        medoids, cluster_members = select_class_pose_clusters(
            all_descs, num_exemplars=num_exemplars, cluster_topk=cluster_topk
        )

        # Extract frozen feature grids ONLY for the unique union of top-m cluster members
        unique_local = sorted({idx for members in cluster_members for idx in members})
        local_to_pos = {idx: pos for pos, idx in enumerate(unique_local)}
        sel_rows = [cat_rows[i] for i in unique_local]
        sel_ds = IndustrialImageDataset(data_root, sel_rows, class_order, resize=resize, crop=crop)
        sel_loader = DataLoader(
            sel_ds,
            batch_size=min(batch_size, max(1, len(sel_rows))),
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        grid_chunks = [extractor(b["image"]).detach().cpu() for b in sel_loader]
        unique_grids = torch.cat(grid_chunks, dim=0)  # [U, L, D] on CPU

        for medoid, members in zip(medoids, cluster_members):
            member_pos = [local_to_pos[i] for i in members]
            proto = unique_grids[member_pos].mean(dim=0, keepdim=True).to(device)  # [1, L, D]
            desc = compute_global_descriptor(proto)  # [1, 2D]
            proto_grids.append(proto)
            proto_descs.append(desc)
            slot_class_ids.append(class_idx)
            slot_sample_ids.append(int(cat_rows[medoid]["global_id"]) if len(members) == 1 else -1)

    return StructuralExemplarBank(
        exemplars=torch.cat(proto_grids, dim=0),
        descriptors=torch.cat(proto_descs, dim=0),
        slot_class_ids=torch.tensor(slot_class_ids, dtype=torch.long, device=device),
        slot_sample_ids=torch.tensor(slot_sample_ids, dtype=torch.long, device=device),
        num_classes=len(class_order),
        exemplars_per_class=num_exemplars,
        cluster_topk=cluster_topk,
    )


@torch.no_grad()
def build_exemplar_bank_from_cache(
    cached_raw: torch.Tensor,
    train_rows: List[Dict[str, Any]],
    class_order: List[str],
    num_exemplars: int,
    cluster_topk: int,
    batch_size: int,
    device: torch.device,
) -> StructuralExemplarBank:
    """Build R pose-cluster denoised prototype grids directly from cached frozen features [N, L, D]."""
    proto_grids: List[torch.Tensor] = []
    proto_descs: List[torch.Tensor] = []
    slot_class_ids: List[int] = []
    slot_sample_ids: List[int] = []

    for class_idx, cat in enumerate(class_order):
        cat_indices = [i for i, r in enumerate(train_rows) if r["category"] == cat]
        desc_chunks: List[torch.Tensor] = []
        for start in range(0, len(cat_indices), batch_size):
            batch_idx = cat_indices[start : start + batch_size]
            raw_chunk = cached_raw[batch_idx].to(device, non_blocking=True)
            desc_chunks.append(compute_global_descriptor(raw_chunk).cpu())
        all_descs = torch.cat(desc_chunks, dim=0)

        medoids, cluster_members = select_class_pose_clusters(
            all_descs, num_exemplars=num_exemplars, cluster_topk=cluster_topk
        )
        for medoid, members in zip(medoids, cluster_members):
            member_globals = [cat_indices[i] for i in members]
            proto = cached_raw[member_globals].mean(dim=0, keepdim=True).to(device)  # [1, L, D]
            desc = compute_global_descriptor(proto)
            proto_grids.append(proto)
            proto_descs.append(desc)
            slot_class_ids.append(class_idx)
            slot_sample_ids.append(int(train_rows[cat_indices[medoid]]["global_id"]) if len(members) == 1 else -1)

    return StructuralExemplarBank(
        exemplars=torch.cat(proto_grids, dim=0),
        descriptors=torch.cat(proto_descs, dim=0),
        slot_class_ids=torch.tensor(slot_class_ids, dtype=torch.long, device=device),
        slot_sample_ids=torch.tensor(slot_sample_ids, dtype=torch.long, device=device),
        num_classes=len(class_order),
        exemplars_per_class=num_exemplars,
        cluster_topk=cluster_topk,
    )


@torch.no_grad()
def extract_all_train_features(
    extractor,
    train_ds: IndustrialImageDataset,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen backbone features [N, L, D] once into pre-allocated CPU RAM (zero approximation)."""
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    n_total = len(train_ds)
    cached_raw: torch.Tensor | None = None
    all_class_ids = torch.empty(n_total, dtype=torch.long)
    all_sample_ids = torch.empty(n_total, dtype=torch.long)
    cursor = 0
    for batch in loader:
        raw = extractor(batch["image"]).detach().cpu()
        bsz = len(raw)
        if cached_raw is None:
            cached_raw = torch.empty((n_total, raw.shape[1], raw.shape[2]), dtype=torch.float32)
        cached_raw[cursor : cursor + bsz].copy_(raw)
        all_class_ids[cursor : cursor + bsz].copy_(batch["class_id"])
        all_sample_ids[cursor : cursor + bsz].copy_(batch["sample_id"])
        cursor += bsz
    assert cached_raw is not None and cursor == n_total
    return cached_raw, all_class_ids, all_sample_ids


@torch.no_grad()
def precompute_train_matches(
    model: StructRefADModel,
    cached_raw: torch.Tensor,
    all_class_ids: torch.Tensor,
    all_sample_ids: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor | None]:
    """Pre-compute exact deterministic per-patch (slot_id, position) matches in frozen backbone space."""
    n_total, tokens, _ = cached_raw.shape
    slot_ids = torch.empty((n_total, tokens), dtype=torch.long)
    positions = torch.empty((n_total, tokens), dtype=torch.long)
    edge_energy: torch.Tensor | None = None

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        raw = cached_raw[start:end].to(device, non_blocking=True)
        c_ids = all_class_ids[start:end].to(device, non_blocking=True)
        s_ids = all_sample_ids[start:end].to(device, non_blocking=True)
        out = model.match_exemplar(raw, class_ids=c_ids, sample_ids=s_ids, collect_stats=False)
        slot_ids[start:end].copy_(out["slot_ids"].cpu())
        positions[start:end].copy_(out["positions"].cpu())
        if out["edge_energy"] is not None:
            if edge_energy is None:
                edge_energy = torch.empty((n_total, tokens), dtype=torch.float32)
            edge_energy[start:end].copy_(out["edge_energy"].cpu())

    return {"slot_ids": slot_ids, "positions": positions, "edge_energy": edge_energy}


def train_one_step(
    model: StructRefADModel,
    optimizers,
    raw_features: torch.Tensor,
    class_ids: torch.Tensor,
    sample_ids: torch.Tensor,
    noise: torch.Tensor,
    synthesis_mode: str = "isotropic",
    synthesis_gamma: float = 0.25,
    synthesis_scale_min: float = 0.7,
    synthesis_scale_max: float = 1.5,
    gate_balance_weight: float = 0.02,
    precomputed_match: Dict[str, Any] | None = None,
) -> float:
    model.train()
    model.clear_adapted_exemplar_cache()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    z = model.adapt(raw_features)

    if not model.use_exemplars:
        synthetic = synthesize_anomalies(z, noise, mode="isotropic")
        logits, degc_out = model.logits_with_details(torch.cat([z, synthetic], dim=0), None)
    else:
        if precomputed_match is not None:
            match_out = precomputed_match
        else:
            match_out = model.match_exemplar(
                raw_features, class_ids=class_ids, sample_ids=sample_ids, collect_stats=False
            )
        reference = model.gather_adapted_reference(match_out["slot_ids"], match_out["positions"])
        synthetic = synthesize_anomalies(
            z,
            noise,
            mode=synthesis_mode,
            edge_energy=match_out["edge_energy"],
            gamma=synthesis_gamma,
            scale_min=synthesis_scale_min,
            scale_max=synthesis_scale_max,
        )
        logits, degc_out = model.logits_with_details(
            torch.cat([z, synthetic], dim=0),
            torch.cat([reference, reference], dim=0),
        )

    probs = torch.sigmoid(logits)
    bce_loss = dual_branch_bce_loss(probs, num_normal=len(raw_features))
    total_loss = bce_loss
    if degc_out is not None and gate_balance_weight > 0.0:
        total_loss = total_loss + float(gate_balance_weight) * degc_out["aux_loss"]

    if not torch.isfinite(total_loss):
        raise FloatingPointError("Encountered non-finite training loss")

    total_loss.backward()
    for opt in optimizers:
        opt.step()
    return float(bce_loss.detach())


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
    parser.add_argument("--exemplars-per-class", type=int, default=None, help="Pose cluster prototypes R per class")
    parser.add_argument("--cluster-topk", type=int, default=None, help="Nearest pose members m averaged per prototype")
    parser.add_argument("--num-experts", type=int, default=None, help="Shared lightweight experts E in DEGC")
    parser.add_argument("--gate-mode", type=str, choices=("reference", "res_only", "unconditioned", "static"), default=None)
    parser.add_argument("--gate-bound", type=float, default=None, help="Anti-saturation tanh logit bound")
    parser.add_argument("--gate-balance-weight", type=float, default=None, help="Per-view load balance aux weight")
    parser.add_argument("--lr-schedule", type=str, choices=("cosine", "constant"), default=None)
    parser.add_argument("--synthesis-mode", type=str, choices=SYNTHESIS_MODES, default=None)
    parser.add_argument("--synthesis-gamma", type=float, default=None)
    parser.add_argument("--noise-std", type=float, default=None)
    parser.add_argument("--scrm-topk", type=int, default=None)
    parser.add_argument("--scrm-cosine-slack", type=float, default=None)
    parser.add_argument("--scrm-cost-ratio", type=float, default=None)
    parser.add_argument("--no-residual-adapter", action="store_true", help="Disable identity skip in linear adapter")
    parser.add_argument("--single-grid", action="store_true", help="Restrict matching to 1 routed pose slot instead of R")
    parser.add_argument(
        "--cache-features",
        action="store_true",
        help="Cache frozen backbone features & deterministic frozen matches in RAM/VRAM (lossless speedup)",
    )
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

    print(
        f"Dataset: {cfg['dataset']} | classes: {len(class_order)} | normal train images: {len(train_rows)}\n"
        f"Variant: {cfg['variant']} | R={cfg['exemplars_per_class']} (cluster_topk={cfg['cluster_topk']}, "
        f"multi_grid={cfg['multi_grid']}) | synth={cfg['synthesis_mode']} | "
        f"DEGC(E={cfg['num_experts']}, mode={cfg['gate_mode']}, bound={cfg['gate_bound']}, "
        f"bal={cfg['gate_balance_weight']}) | lr={cfg['lr_schedule']} | "
        f"SCRM(K={cfg['scrm_topk']}, slack={cfg['scrm_cosine_slack']}, rho={cfg['scrm_cost_ratio']}) | "
        f"epochs={cfg['epochs']} | bs={cfg['batch_size']} | seed={cfg['seed']}"
    )

    extractor = build_frozen_backbone(
        device=device,
        weights_path=args.backbone_weights,
        feature_dim=int(cfg["feature_dim"]),
        image_size=int(cfg["crop"]),
    )
    model = StructRefADModel.from_variant(
        variant=cfg["variant"],
        feature_dim=int(cfg["feature_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        gate_hidden_dim=int(cfg["gate_hidden_dim"]),
        num_experts=int(cfg["num_experts"]),
        gate_mode=str(cfg["gate_mode"]),
        gate_bound=float(cfg["gate_bound"]),
        residual_adapter=bool(cfg["residual_adapter"]),
        multi_grid=bool(cfg["multi_grid"]),
    ).to(device)

    optimizers = model.make_optimizers(
        adapter_lr=float(cfg["adapter_lr"]),
        adapter_wd=float(cfg["adapter_weight_decay"]),
        head_lr=float(cfg["head_lr"]),
        head_wd=float(cfg["head_weight_decay"]),
    )
    schedulers = []
    if str(cfg["lr_schedule"]) == "cosine":
        min_ratio = float(cfg.get("min_lr_ratio", 0.05))
        schedulers = [
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, int(cfg["epochs"])), eta_min=opt.param_groups[0]["lr"] * min_ratio
            )
            for opt in optimizers
        ]

    train_ds = IndustrialImageDataset(
        args.data_root, train_rows, class_order, resize=int(cfg["resize"]), crop=int(cfg["crop"])
    )

    cached_raw: torch.Tensor | None = None
    cached_class_ids: torch.Tensor | None = None
    cached_sample_ids: torch.Tensor | None = None
    cached_matches: Dict[str, torch.Tensor | None] | None = None

    if args.cache_features:
        t_ext = time.monotonic()
        cached_raw, cached_class_ids, cached_sample_ids = extract_all_train_features(
            extractor=extractor,
            train_ds=train_ds,
            batch_size=int(cfg["batch_size"]),
            workers=int(cfg["workers"]),
            device=device,
        )
        ram_gib = cached_raw.numel() * cached_raw.element_size() / (1024 ** 3)
        print(
            f"Cached frozen backbone features {tuple(cached_raw.shape)} "
            f"({ram_gib:.2f} GiB CPU RAM) in {time.monotonic() - t_ext:.2f}s"
        )

    # Step 1 & 2: Build pose-cluster denoised prototype bank and fit Edge-PCA SCRM in frozen backbone space
    bank = None
    matcher = None
    if model.use_exemplars:
        t0 = time.monotonic()
        if cached_raw is not None:
            bank = build_exemplar_bank_from_cache(
                cached_raw=cached_raw,
                train_rows=train_rows,
                class_order=class_order,
                num_exemplars=int(cfg["exemplars_per_class"]),
                cluster_topk=int(cfg["cluster_topk"]),
                batch_size=int(cfg["batch_size"]),
                device=device,
            )
        else:
            bank = build_exemplar_bank(
                extractor=extractor,
                data_root=args.data_root,
                train_rows=train_rows,
                class_order=class_order,
                num_exemplars=int(cfg["exemplars_per_class"]),
                cluster_topk=int(cfg["cluster_topk"]),
                resize=int(cfg["resize"]),
                crop=int(cfg["crop"]),
                batch_size=int(cfg["batch_size"]),
                workers=int(cfg["workers"]),
                device=device,
            )
        grid = extractor.grid or (36, 36)
        print(
            f"Built pose-cluster prototype bank {tuple(bank.exemplars.shape)} "
            f"(cluster_topk={cfg['cluster_topk']}, {bank.memory_bytes() / (1024 ** 2):.2f} MiB) "
            f"in {time.monotonic() - t0:.2f}s"
        )

        need_matcher = model.use_scrm or (cfg["synthesis_mode"] == "edge_adaptive")
        if need_matcher:
            t_pca = time.monotonic()
            matcher = EdgePCASCRMMatcher.fit(
                exemplars=bank.exemplars,
                pca_rank=int(cfg["scrm_pca_rank"]),
                pca_niter=int(cfg["scrm_pca_niter"]),
                pca_seed=int(cfg["seed"]) + 1030,
                grid=grid,
                topk=int(cfg["scrm_topk"]),
                cost_ratio=float(cfg["scrm_cost_ratio"]),
                cosine_slack=float(cfg["scrm_cosine_slack"]),
                use_edge_cache=model.use_scrm,
            )
            print(
                f"Fitted Edge-PCA{cfg['scrm_pca_rank']} on 8-neighbor prototype edges "
                f"(cache={matcher.cache_bytes() / (1024 ** 2):.2f} MiB) in {time.monotonic() - t_pca:.2f}s"
            )
        model.set_bank(bank, matcher)

        if cached_raw is not None and cached_class_ids is not None and cached_sample_ids is not None:
            t_m = time.monotonic()
            cached_matches = precompute_train_matches(
                model=model,
                cached_raw=cached_raw,
                all_class_ids=cached_class_ids,
                all_sample_ids=cached_sample_ids,
                batch_size=int(cfg["batch_size"]),
                device=device,
            )
            print(f"Pre-computed exact frozen prototype matches in {time.monotonic() - t_m:.2f}s")

    # Step 3: Joint multi-class training loop
    shuffle_gen = torch.Generator().manual_seed(int(cfg["seed"]))
    noise_gen = torch.Generator(device=device).manual_seed(int(cfg["seed"]) + 7919)

    if cached_raw is not None:
        del extractor
        if device.type == "cuda":
            torch.cuda.empty_cache()
            free_vram, _ = torch.cuda.mem_get_info(0 if device.index is None else device.index)
            cache_bytes = cached_raw.numel() * cached_raw.element_size()
            if cache_bytes + 8 * (1024 ** 3) < free_vram:
                t_gpu = time.monotonic()
                cached_raw = cached_raw.to(device)
                if cached_class_ids is not None:
                    cached_class_ids = cached_class_ids.to(device)
                if cached_sample_ids is not None:
                    cached_sample_ids = cached_sample_ids.to(device)
                if cached_matches is not None:
                    cached_matches = {
                        k: (None if v is None else v.to(device)) for k, v in cached_matches.items()
                    }
                print(
                    f"Promoted cached features to GPU VRAM ({cache_bytes / (1024 ** 3):.2f} GiB) "
                    f"in {time.monotonic() - t_gpu:.2f}s"
                )

    train_loader = None
    if cached_raw is None:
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
    bsz = int(cfg["batch_size"])
    for epoch in range(1, int(cfg["epochs"]) + 1):
        ep_start = time.monotonic()
        loss_sum = 0.0
        num_batches = 0
        if cached_raw is not None and cached_class_ids is not None and cached_sample_ids is not None:
            perm = torch.randperm(len(cached_raw), generator=shuffle_gen)
            if cached_raw.device == device:
                perm = perm.to(device)
            for start in range(0, len(cached_raw), bsz):
                idx = perm[start : start + bsz]
                raw = cached_raw[idx]
                if raw.device != device:
                    raw = raw.to(device, non_blocking=True)
                class_ids = cached_class_ids[idx]
                if class_ids.device != device:
                    class_ids = class_ids.to(device, non_blocking=True)
                sample_ids = cached_sample_ids[idx]
                if sample_ids.device != device:
                    sample_ids = sample_ids.to(device, non_blocking=True)
                pre_match = None
                if cached_matches is not None:
                    ee = cached_matches["edge_energy"]
                    s_b = cached_matches["slot_ids"][idx]  # type: ignore[index]
                    p_b = cached_matches["positions"][idx]  # type: ignore[index]
                    e_b = None if ee is None else ee[idx]
                    pre_match = {
                        "slot_ids": s_b if s_b.device == device else s_b.to(device, non_blocking=True),
                        "positions": p_b if p_b.device == device else p_b.to(device, non_blocking=True),
                        "edge_energy": None
                        if e_b is None
                        else (e_b if e_b.device == device else e_b.to(device, non_blocking=True)),
                    }
                noise = torch.empty(raw.shape, dtype=torch.float32, device=device).normal_(
                    0.0, float(cfg["noise_std"]), generator=noise_gen
                )
                loss_sum += train_one_step(
                    model=model,
                    optimizers=optimizers,
                    raw_features=raw,
                    class_ids=class_ids,
                    sample_ids=sample_ids,
                    noise=noise,
                    synthesis_mode=str(cfg["synthesis_mode"]),
                    synthesis_gamma=float(cfg["synthesis_gamma"]),
                    synthesis_scale_min=float(cfg["synthesis_scale_min"]),
                    synthesis_scale_max=float(cfg["synthesis_scale_max"]),
                    gate_balance_weight=float(cfg["gate_balance_weight"]),
                    precomputed_match=pre_match,
                )
                num_batches += 1
        else:
            assert train_loader is not None
            for batch in train_loader:
                with torch.no_grad():
                    raw = extractor(batch["image"])
                class_ids = batch["class_id"].to(device, non_blocking=True)
                sample_ids = batch["sample_id"].to(device, non_blocking=True)
                noise = torch.empty(raw.shape, dtype=torch.float32, device=device).normal_(
                    0.0, float(cfg["noise_std"]), generator=noise_gen
                )
                loss_sum += train_one_step(
                    model=model,
                    optimizers=optimizers,
                    raw_features=raw,
                    class_ids=class_ids,
                    sample_ids=sample_ids,
                    noise=noise,
                    synthesis_mode=str(cfg["synthesis_mode"]),
                    synthesis_gamma=float(cfg["synthesis_gamma"]),
                    synthesis_scale_min=float(cfg["synthesis_scale_min"]),
                    synthesis_scale_max=float(cfg["synthesis_scale_max"]),
                    gate_balance_weight=float(cfg["gate_balance_weight"]),
                )
                num_batches += 1

        for sched in schedulers:
            sched.step()

        mean_loss = loss_sum / num_batches
        ep_sec = time.monotonic() - ep_start
        cur_lr = optimizers[1].param_groups[0]["lr"]
        history.append({"epoch": epoch, "mean_bce": mean_loss, "head_lr": cur_lr, "seconds": round(ep_sec, 3)})
        print(
            f"Epoch {epoch:03d}/{int(cfg['epochs']):03d} | mean_bce={mean_loss:.5f} | "
            f"lr={cur_lr:.2e} | time={ep_sec:.2f}s"
        )

        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(out_dir / f"epoch_{epoch:03d}.pth", model, class_order, epoch, cfg)

    last_path = out_dir / "checkpoint_last.pth"
    save_checkpoint(last_path, model, class_order, int(cfg["epochs"]), cfg)
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Saved final checkpoint to {last_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
