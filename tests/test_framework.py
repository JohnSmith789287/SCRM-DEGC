"""CPU unit test suite for StructRef-AD (SEB, Cross-Pose Edge-PCA SCRM, DEGC, metrics, datasets)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from structref_ad import (
    GATE_MODES,
    VARIANTS,
    DEGC,
    EdgePCASCRMMatcher,
    FrozenBackboneExtractor,
    ResidualFeatureAdapter,
    StructRefADModel,
    StructuralExemplarBank,
    compute_global_descriptor,
    dual_branch_bce_loss,
    load_checkpoint,
    patch_scores_to_anomaly_maps,
    save_checkpoint,
    select_class_pose_clusters,
    synthesize_anomalies,
)
from structref_ad.datasets import (
    IndustrialImageDataset,
    load_ground_truth_mask,
    scan_industrial_dataset,
)
from structref_ad.metrics import image_metrics, pixel_metrics, region_weights_for_mask
from structref_ad.scrm import EIGHT_NEIGHBOR_OFFSETS
from structref_ad.seb import select_class_medoids
from train import precompute_train_matches, train_one_step


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer3(self.layer2(self.stem(x)))


def _make_synthetic_bank(
    num_classes: int = 3,
    exemplars_per_class: int = 4,
    grid: Tuple[int, int] = (4, 5),
    dim: int = 32,
    cluster_topk: int = 16,
    seed: int = 123,
) -> StructuralExemplarBank:
    gen = torch.Generator().manual_seed(seed)
    slots = num_classes * exemplars_per_class
    tokens = grid[0] * grid[1]
    exemplars = torch.randn(slots, tokens, dim, generator=gen)
    for c in range(num_classes):
        shift = torch.zeros(1, 1, dim)
        shift[0, 0, c % dim] = 4.0
        exemplars[c * exemplars_per_class : (c + 1) * exemplars_per_class] += shift
    descriptors = compute_global_descriptor(exemplars)
    slot_class_ids = torch.arange(num_classes).repeat_interleave(exemplars_per_class)
    slot_sample_ids = torch.arange(slots) * 10 + 5 if cluster_topk == 1 else torch.full((slots,), -1, dtype=torch.long)
    return StructuralExemplarBank(
        exemplars=exemplars,
        descriptors=descriptors,
        slot_class_ids=slot_class_ids,
        slot_sample_ids=slot_sample_ids,
        num_classes=num_classes,
        exemplars_per_class=exemplars_per_class,
        cluster_topk=cluster_topk,
    )


def _oracle_multigrid_scrm_costs(
    raw_query: torch.Tensor,
    exemplars: torch.Tensor,
    pca_basis: torch.Tensor,
    cand_slots: torch.Tensor,
    cand_positions: torch.Tensor,
    grid: Tuple[int, int],
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent scalar float64 oracle for cross-pose multi-grid 8-neighbor projected edge cost."""
    h, w = grid
    q_proj = (raw_query.double() @ pca_basis.double()).numpy()
    e_proj = (exemplars.double() @ pca_basis.double()).numpy()
    c_slots = cand_slots.numpy()
    c_pos = cand_positions.numpy()
    B, L, K = c_pos.shape
    out_costs = np.full((B, L, K), np.inf, dtype=np.float64)
    out_info = np.zeros((B, L, K), dtype=bool)

    for b in range(B):
        for i in range(L):
            iy, ix = divmod(i, w)
            for k in range(K):
                s = int(c_slots[b, i, k])
                j = int(c_pos[b, i, k])
                jy, jx = divmod(j, w)
                num = 0.0
                den = 0.0
                cnt = 0
                for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
                    niy, nix = iy + dy, ix + dx
                    njy, njx = jy + dy, jx + dx
                    if 0 <= niy < h and 0 <= nix < w and 0 <= njy < h and 0 <= njx < w:
                        ni = niy * w + nix
                        nj = njy * w + njx
                        qe = q_proj[b, ni] - q_proj[b, i]
                        re = e_proj[s, nj] - e_proj[s, j]
                        num += float(np.sum((qe - re) ** 2))
                        den += float(np.sum(qe ** 2) + np.sum(re ** 2))
                        cnt += 1
                if cnt > 0 and den > eps:
                    out_info[b, i, k] = True
                    out_costs[b, i, k] = num / (den + eps)
    return out_costs, out_info


def test_frozen_backbone_extractor() -> None:
    torch.manual_seed(0)
    ext = FrozenBackboneExtractor(_TinyBackbone(), device="cpu", feature_dim=32, image_size=32)
    bn_means_before = [m.running_mean.clone() for m in ext.modules() if isinstance(m, nn.BatchNorm2d)]
    bn_vars_before = [m.running_var.clone() for m in ext.modules() if isinstance(m, nn.BatchNorm2d)]

    ext.train(True)
    assert not ext.training and not ext.backbone.training
    for p in ext.parameters():
        assert not p.requires_grad

    out = ext(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 64, 32) and ext.grid == (8, 8) and torch.isfinite(out).all()
    for b, a in zip(bn_means_before, [m.running_mean for m in ext.modules() if isinstance(m, nn.BatchNorm2d)]):
        assert torch.equal(b, a)
    for b, a in zip(bn_vars_before, [m.running_var for m in ext.modules() if isinstance(m, nn.BatchNorm2d)]):
        assert torch.equal(b, a)
    print("[PASS] test_frozen_backbone_extractor")


def test_pose_clusters_and_multigrid_routing() -> None:
    torch.manual_seed(1)
    descs = torch.randn(40, 64)
    medoids1, members1 = select_class_pose_clusters(descs, num_exemplars=4, cluster_topk=8)
    medoids2, members2 = select_class_pose_clusters(descs, num_exemplars=4, cluster_topk=8)
    assert medoids1 == medoids2 and members1 == members2
    assert len(medoids1) == 4 and len(set(medoids1)) == 4
    for med, mems in zip(medoids1, members1):
        assert 1 <= len(mems) <= 8 and med in mems and len(set(mems)) == len(mems)

    # Duplicate descriptor stress test
    dup_medoids, dup_members = select_class_pose_clusters(torch.ones(10, 64), num_exemplars=4, cluster_topk=4)
    assert len(dup_medoids) == 4 and len(set(dup_medoids)) == 4
    assert all(len(m) >= 1 for m in dup_members)
    assert len(select_class_medoids(torch.randn(2, 64), num_exemplars=4)) == 2

    # Multi-grid denoised routing (cluster_topk=16) returns all R slots [B, R]
    bank = _make_synthetic_bank(num_classes=3, exemplars_per_class=4, grid=(4, 4), dim=32, cluster_topk=16)
    query_slots = torch.tensor([0, 5, 11])
    raw_q = bank.exemplars[query_slots].clone()
    c_ids = bank.slot_class_ids[query_slots]

    cand_slots, pred_c = bank.route(raw_q, class_ids=None, multi_grid=True)
    assert cand_slots.shape == (3, 4) and torch.equal(pred_c, c_ids)
    assert torch.equal(cand_slots[0], torch.tensor([0, 1, 2, 3]))
    assert torch.equal(cand_slots[1], torch.tensor([4, 5, 6, 7]))
    assert torch.equal(cand_slots[2], torch.tensor([8, 9, 10, 11]))

    # Raw single-image bank (cluster_topk=1): leave-one-out self exclusion during training
    bank_raw = _make_synthetic_bank(num_classes=3, exemplars_per_class=4, grid=(4, 4), dim=32, cluster_topk=1)
    raw_q2 = bank_raw.exemplars[query_slots].clone()
    s_ids = bank_raw.slot_sample_ids[query_slots]
    loo_single, _ = bank_raw.route(raw_q2, class_ids=c_ids, sample_ids=s_ids, multi_grid=False)
    assert not (loo_single == query_slots).any(), "Single-grid LOO failed to exclude self"
    loo_multi, _ = bank_raw.route(raw_q2, class_ids=c_ids, sample_ids=s_ids, multi_grid=True)
    assert not (loo_multi == query_slots[:, None]).any(), "Multi-grid LOO failed to exclude self"
    print("[PASS] test_pose_clusters_and_multigrid_routing")


def test_multigrid_edge_pca_scrm_cached_vs_uncached_vs_oracle() -> None:
    for grid in ((4, 5), (4, 4), (1, 6), (6, 1)):
        bank = _make_synthetic_bank(num_classes=2, exemplars_per_class=3, grid=grid, dim=32, seed=42)
        tokens = grid[0] * grid[1]
        q = bank.exemplars[[0, 4]] + 0.05 * torch.randn(2, tokens, 32)
        cand_slots = torch.tensor([[0, 1, 2], [3, 4, 5]])  # Cross-pose 3-grid search!

        cached = EdgePCASCRMMatcher.fit(
            bank.exemplars,
            pca_rank=8,
            pca_niter=4,
            pca_seed=7,
            grid=grid,
            topk=4,
            cost_ratio=0.95,
            cosine_slack=0.15,
            use_edge_cache=True,
        )
        uncached = EdgePCASCRMMatcher(
            bank.exemplars,
            cached.pca_basis,
            grid=grid,
            topk=4,
            cost_ratio=0.95,
            cosine_slack=0.15,
            use_edge_cache=False,
        )

        sl_c, pos_c, ene_c, stats_c, det_c = cached.match(q, cand_slots, return_details=True, collect_stats=True)
        sl_u, pos_u, ene_u, stats_u, det_u = uncached.match(q, cand_slots, return_details=True, collect_stats=True)

        assert torch.equal(sl_c, sl_u) and torch.equal(pos_c, pos_u), f"Grid {grid}: cached vs uncached mismatch"
        assert torch.allclose(ene_c, ene_u, atol=1e-6)
        assert stats_c == stats_u
        assert torch.allclose(det_c["costs"], det_u["costs"], atol=1e-5, equal_nan=False)

        oracle_costs, oracle_info = _oracle_multigrid_scrm_costs(
            q, bank.exemplars, cached.pca_basis, det_c["cand_slots"], det_c["cand_positions"], grid
        )
        c_np = det_c["costs"].numpy()
        assert np.array_equal(np.isfinite(c_np), oracle_info), f"Grid {grid}: informative mask mismatch"
        if oracle_info.any():
            max_err = float(np.max(np.abs(c_np[oracle_info] - oracle_costs[oracle_info])))
            assert max_err < 1e-5, f"Grid {grid}: oracle cost error too large ({max_err})"

    # Mutation guard check
    bank = _make_synthetic_bank(num_classes=2, exemplars_per_class=2, grid=(4, 4), dim=32, seed=99)
    matcher = EdgePCASCRMMatcher.fit(bank.exemplars, pca_rank=8, grid=(4, 4), use_edge_cache=True)
    bank.exemplars.add_(1.0)
    raised = False
    try:
        matcher.match(torch.randn(1, 16, 32), torch.tensor([[0, 1]]))
    except RuntimeError:
        raised = True
    assert raised, "Stale cache RuntimeError did not trigger!"
    print("[PASS] test_multigrid_edge_pca_scrm_cached_vs_uncached_vs_oracle")


def test_residual_adapter_and_synthesis() -> None:
    torch.manual_seed(3)
    adapter = ResidualFeatureAdapter(feature_dim=32, residual=True)
    x = torch.randn(2, 16, 32)
    z = adapter(x)
    assert torch.equal(z, x)
    (z.square()).mean().backward()
    assert adapter.fc.weight.grad is not None and adapter.fc.weight.grad.abs().sum().item() > 0

    z2 = torch.randn(2, 16, 32, requires_grad=True)
    noise = torch.randn_like(z2)
    assert torch.allclose(synthesize_anomalies(z2, noise, mode="isotropic"), z2 + noise)

    edge_e = torch.linspace(0.1, 10.0, 16).unsqueeze(0).repeat(2, 1)
    syn_edge = synthesize_anomalies(z2, noise, mode="edge_adaptive", edge_energy=edge_e, gamma=0.25)
    delta_norm = (syn_edge - z2).norm(dim=-1) / noise.norm(dim=-1).clamp_min(1e-8)
    assert float(delta_norm[0, -1]) > float(delta_norm[0, 0])
    syn_edge.sum().backward()
    assert z2.grad is not None and torch.allclose(z2.grad, torch.ones_like(z2))
    print("[PASS] test_residual_adapter_and_synthesis")


def test_degc_gating_and_paper_param_counts() -> None:
    torch.manual_seed(4)
    z = torch.randn(2, 16, 32)
    ref = torch.randn(2, 16, 32)

    param_counts = {}
    for mode in GATE_MODES:
        degc = DEGC(feature_dim=32, hidden_dim=8, gate_hidden_dim=6, num_experts=4, gate_mode=mode, gate_bound=2.0)
        param_counts[mode] = sum(p.numel() for p in degc.parameters())
        out = degc(z, ref)
        assert out["delta"].shape == (2, 16) and torch.equal(out["delta"], torch.zeros(2, 16))
        assert out["gate_appearance"].shape == (2, 16, 4)
        assert torch.allclose(out["gate_appearance"].sum(dim=-1), torch.ones(2, 16), atol=1e-6)
        assert torch.allclose(out["gate_residual"].sum(dim=-1), torch.ones(2, 16), atol=1e-6)
        assert float(out["aux_loss"].item()) >= 0.0

        # Bounded per-token softmax cannot hard-saturate to 0.000 and is strictly batch-invariant
        if mode != "static":
            out_big = degc(z * 1e4, ref * 1e4)
            assert float(out_big["gate_appearance"].min().item()) > 0.005, "Bounded softmax collapsed to 0!"
            out_single = degc(z[:1], ref[:1])
            assert torch.allclose(out["gate_appearance"][:1], out_single["gate_appearance"], atol=1e-6)

        opt = torch.optim.AdamW(degc.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            o = degc(z, ref)
            loss = ((o["delta"] - 1.0) ** 2).mean() + 0.02 * o["aux_loss"]
            loss.backward()
            opt.step()
        if mode != "static":
            assert degc.gates is not None
            assert degc.gates[0][0].weight.grad is not None and degc.gates[0][0].weight.grad.abs().sum().item() > 0

    assert param_counts["reference"] == param_counts["res_only"]
    # Verify exact paper trainable parameter counts at full 1,536-D dimension
    full_ref = StructRefADModel.from_variant("full", gate_mode="reference")
    full_res = StructRefADModel.from_variant("full", gate_mode="res_only")
    full_sta = StructRefADModel.from_variant("full", gate_mode="static")
    seb_only = StructRefADModel.from_variant("seb")
    sn_only = StructRefADModel.from_variant("simplenet")
    assert sum(p.numel() for p in sn_only.parameters() if p.requires_grad) == 3_839_232
    assert sum(p.numel() for p in seb_only.parameters() if p.requires_grad) == 8_265_216
    assert sum(p.numel() for p in full_ref.parameters() if p.requires_grad) == 8_392_896
    assert sum(p.numel() for p in full_res.parameters() if p.requires_grad) == 8_392_896
    assert sum(p.numel() for p in full_sta.parameters() if p.requires_grad) == 8_380_032
    assert sum(p.numel() for p in full_ref.degc.parameters() if p.requires_grad) == 127_680
    print(f"[PASS] test_degc_gating_and_paper_param_counts (params: {param_counts})")


def test_all_variants_train_eval_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(5)
    grid = (4, 4)
    tokens = grid[0] * grid[1]
    dim = 32
    bank = _make_synthetic_bank(num_classes=3, exemplars_per_class=4, grid=grid, dim=dim, cluster_topk=16, seed=55)
    matcher_cached = EdgePCASCRMMatcher.fit(bank.exemplars, pca_rank=8, grid=grid, use_edge_cache=True)

    raw_batch = bank.exemplars[[0, 4, 8, 1]] + 0.03 * torch.randn(4, tokens, dim)
    c_ids = torch.tensor([0, 1, 2, 0])
    s_ids = torch.tensor([0, 1, 2, 3])
    noise = 0.015 * torch.randn_like(raw_batch)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        combos = [
            ("simplenet", "isotropic", "reference", True),
            ("seb", "isotropic", "reference", True),
            ("seb", "edge_adaptive", "reference", False),
            ("seb_degc", "isotropic", "reference", True),
            ("seb_scrm", "isotropic", "reference", True),
            ("full", "isotropic", "reference", True),
            ("full", "edge_adaptive", "reference", True),
            ("full", "isotropic", "res_only", True),
            ("full", "isotropic", "static", True),
        ]
        for idx, (variant, synth, gmode, mgrid) in enumerate(combos):
            model = StructRefADModel.from_variant(
                variant=variant,
                feature_dim=dim,
                hidden_dim=8,
                gate_hidden_dim=6,
                num_experts=4,
                gate_mode=gmode,
                multi_grid=mgrid,
            )
            if model.use_exemplars:
                need_m = model.use_scrm or (synth == "edge_adaptive")
                model.set_bank(bank, matcher_cached if need_m else None)
            opts = model.make_optimizers(adapter_lr=1e-3, head_lr=2e-3)

            for _ in range(2):
                loss_val = train_one_step(
                    model=model,
                    optimizers=opts,
                    raw_features=raw_batch,
                    class_ids=c_ids,
                    sample_ids=s_ids,
                    noise=noise,
                    synthesis_mode=synth,
                    gate_balance_weight=0.02,
                )
                assert np.isfinite(loss_val) and loss_val > 0.0

            model.eval()
            model.clear_adapted_exemplar_cache()
            probs_uncached, pred_uncached = model.predict_raw(raw_batch)
            model.build_adapted_exemplar_cache()
            probs_cached, pred_cached = model.predict_raw(raw_batch)
            assert torch.allclose(probs_uncached, probs_cached, atol=1e-6)
            if pred_uncached is not None:
                assert pred_cached is not None and torch.equal(pred_uncached, pred_cached)

            ckpt_path = tmp / f"ckpt_{idx}_{variant}.pth"
            save_checkpoint(ckpt_path, model, ["cls0", "cls1", "cls2"], epoch=2, config={"variant": variant})
            loaded, payload = load_checkpoint(ckpt_path, device="cpu", use_edge_cache=True)
            assert payload["epoch"] == 2 and loaded.multi_grid == mgrid and loaded.num_experts == 4
            probs_loaded, pred_loaded = loaded.predict_raw(raw_batch)
            assert torch.allclose(probs_cached, probs_loaded, atol=1e-6)
            if pred_cached is not None:
                assert pred_loaded is not None and torch.equal(pred_cached, pred_loaded)

            maps, scores = patch_scores_to_anomaly_maps(probs_loaded.reshape(4, grid[0], grid[1]), size=(32, 32), sigma=1.0)
            assert maps.shape == (4, 32, 32) and scores.shape == (4,)

    # Lossless precompute_train_matches == live match_exemplar bit-exact training check (multi-grid!)
    torch.manual_seed(999)
    m_live = StructRefADModel.from_variant("full", feature_dim=dim, hidden_dim=8, gate_hidden_dim=6, num_experts=4, multi_grid=True)
    m_live.set_bank(bank, matcher_cached)
    m_cache = StructRefADModel.from_variant("full", feature_dim=dim, hidden_dim=8, gate_hidden_dim=6, num_experts=4, multi_grid=True)
    m_cache.load_state_dict(m_live.state_dict())
    m_cache.set_bank(bank, matcher_cached)

    pre = precompute_train_matches(m_cache, raw_batch, c_ids, s_ids, batch_size=2, device=torch.device("cpu"))
    assert pre["slot_ids"] is not None and pre["slot_ids"].shape == (4, tokens)
    l_live = train_one_step(m_live, m_live.make_optimizers(), raw_batch, c_ids, s_ids, noise, synthesis_mode="edge_adaptive")
    l_cache = train_one_step(
        m_cache, m_cache.make_optimizers(), raw_batch, c_ids, s_ids, noise, synthesis_mode="edge_adaptive", precomputed_match=pre
    )
    assert np.isclose(l_live, l_cache, atol=1e-6)
    for p1, p2 in zip(m_live.parameters(), m_cache.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)

    print("[PASS] test_all_variants_train_eval_and_checkpoint_roundtrip")


def test_metrics_and_nearest_mask_preservation() -> None:
    y_img = np.array([False, False, True, True])
    assert np.isclose(image_metrics(y_img, np.array([0.1, 0.2, 0.8, 0.9]))["I-AUROC"], 1.0)
    assert np.isclose(image_metrics(y_img, np.array([0.5, 0.5, 0.5, 0.5]))["I-AUROC"], 0.5)

    mask = np.zeros((16, 16), dtype=bool)
    mask[2:4, 2:4] = True
    mask[10:12, 10:12] = True
    w, n_reg = region_weights_for_mask(mask)
    pm = pixel_metrics(mask, np.where(mask, 0.9, 0.1), w, n_reg, max_fpr=0.30)
    assert np.isclose(pm["P-AUROC"], 1.0) and np.isclose(pm["P-AP"], 1.0) and np.isclose(pm["AUPRO"], 1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        for sub in ("catA/train/good", "catA/test/good", "catA/test/crack", "catA/ground_truth/crack"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(np.full((1000, 1000, 3), 120, dtype=np.uint8))
        img.save(root / "catA/train/good/000.png")
        img.save(root / "catA/test/good/000.png")
        img.save(root / "catA/test/crack/000.png")
        thin_mask = np.zeros((1000, 1000), dtype=np.uint8)
        thin_mask[499:501, 450:550] = 255
        Image.fromarray(thin_mask).save(root / "catA/ground_truth/crack/000_mask.png")

        manifest = scan_industrial_dataset(root, dataset="custom")
        abn_row = [r for r in manifest["test"] if r["label"] == 1][0]
        assert load_ground_truth_mask(root, abn_row, mask_mode="nearest").any()
        assert not load_ground_truth_mask(root, abn_row, mask_mode="legacy_bilinear_int").any()
        ds = IndustrialImageDataset(root, manifest["test"], manifest["class_order"], perturbation="rotation", seed=0)
        assert ds[0]["image"].shape == (3, 288, 288)
    print("[PASS] test_metrics_and_nearest_mask_preservation")


def main() -> int:
    test_frozen_backbone_extractor()
    test_pose_clusters_and_multigrid_routing()
    test_multigrid_edge_pca_scrm_cached_vs_uncached_vs_oracle()
    test_residual_adapter_and_synthesis()
    test_degc_gating_and_paper_param_counts()
    test_all_variants_train_eval_and_checkpoint_roundtrip()
    test_metrics_and_nearest_mask_preservation()
    print("\nALL 7 STRUCTREF-AD UNIT TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
