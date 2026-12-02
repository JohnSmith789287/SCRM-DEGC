"""CPU unit tests for CRRE, SCRM (cached vs. uncached vs. float64 oracle), DEGC, and metrics."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrm_degc import (
    DEGC,
    EIGHT_NEIGHBOR_OFFSETS,
    FrozenBackboneExtractor,
    SCRMDEGCModel,
    SCRMMatcher,
    compute_class_references,
    distance_guided_synthesis,
    dual_branch_bce_loss,
    load_checkpoint,
    patch_scores_to_anomaly_maps,
    route_class,
    save_checkpoint,
)
from scrm_degc.metrics import image_metrics, pixel_metrics, region_weights_for_mask
from train import train_one_step


def scalar_cost_oracle(query: torch.Tensor, bank: torch.Tensor, positions: torch.Tensor, grid: tuple[int, int]):
    """Independent float64 coordinate-enumeration oracle for Eq. (4)."""
    batch, tokens, _ = query.shape
    h, w = grid
    costs = torch.full((batch, tokens), float("inf"), dtype=torch.float64)
    informative = torch.zeros((batch, tokens), dtype=torch.bool)
    for b in range(batch):
        for tok in range(tokens):
            src = int(positions[b, tok])
            num, den, cnt = 0.0, 0.0, 0
            for dy, dx in EIGHT_NEIGHBOR_OFFSETS:
                qy, qx = tok // w + dy, tok % w + dx
                ry, rx = src // w + dy, src % w + dx
                if 0 <= qy < h and 0 <= qx < w and 0 <= ry < h and 0 <= rx < w:
                    qe = query[b, qy * w + qx].double() - query[b, tok].double()
                    re = bank[b, ry * w + rx].double() - bank[b, src].double()
                    num += float((qe - re).square().sum())
                    den += float(qe.square().sum() + re.square().sum())
                    cnt += 1
            if cnt > 0 and den > 1e-12:
                informative[b, tok] = True
                costs[b, tok] = num / (den + 1e-12)
    return costs, informative


def test_degc_params_and_zero_init() -> None:
    degc = DEGC(feature_dim=1536, hidden_dim=64, num_experts=2)
    param_count = sum(p.numel() for p in degc.parameters())
    assert param_count == 115584, f"Expected 115,584 DEGC params, got {param_count}"

    z = torch.randn(2, 16, 1536)
    c = torch.randn(2, 16, 1536)
    out = degc(z, c)
    assert torch.all(out["delta"] == 0.0), "Zero-initialized readout must output exact 0 at init"
    assert torch.allclose(out["gate_appearance"].sum(dim=-1), torch.ones(2, 16), atol=1e-6)
    assert torch.allclose(out["gate_residual"].sum(dim=-1), torch.ones(2, 16), atol=1e-6)


def test_crre_reference_and_batch_invariant_routing() -> None:
    g = torch.Generator().manual_seed(0)
    b1 = torch.randn(3, 16, 8, generator=g)
    b2 = torch.randn(5, 16, 8, generator=g)
    ref = compute_class_references([b1, b2])
    expected = torch.cat([b1, b2], dim=0).double().mean(dim=0).float()
    assert torch.allclose(ref, expected, atol=1e-6)

    refs = torch.randn(4, 16, 8, generator=g)
    q = refs[[2, 0, 3]] + 0.05 * torch.randn(3, 16, 8, generator=g)
    batch_ids = route_class(q, refs)
    single_ids = torch.cat([route_class(q[i : i + 1], refs) for i in range(len(q))])
    assert torch.equal(batch_ids, single_ids)
    assert batch_ids.tolist() == [2, 0, 3]


def test_scrm_cached_vs_uncached_vs_oracle() -> None:
    g = torch.Generator().manual_seed(42)
    for grid in ((4, 5), (4, 4), (1, 6), (6, 1)):
        tokens = grid[0] * grid[1]
        refs = torch.randn(3, tokens, 12, generator=g)
        basis = torch.randn(12, 6, generator=g)
        ids = torch.tensor([0, 2, 1])
        query = refs[ids] + 0.15 * torch.randn(3, tokens, 12, generator=g)

        uncached = SCRMMatcher(refs, basis, grid=grid, topk=4, use_edge_cache=False)
        cached = SCRMMatcher(refs, basis, grid=grid, topk=4, use_edge_cache=True)

        m_u, id_u, st_u, det_u = uncached.match(query, ids, return_details=True)
        m_c, id_c, st_c, det_c = cached.match(query, ids, return_details=True)

        assert torch.equal(m_u, m_c)
        assert torch.equal(id_u, id_c)
        assert torch.equal(det_u["chosen"], det_c["chosen"])
        assert torch.equal(det_u["candidates"], det_c["candidates"])
        assert torch.allclose(det_u["costs"], det_c["costs"], rtol=1e-5, atol=1e-6)
        assert st_u["changed"] == st_c["changed"]

        # Compare against independent float64 scalar oracle
        q_proj = query @ basis
        bank_proj = (refs @ basis)[ids]
        for k in range(4):
            o_cost, o_info = scalar_cost_oracle(q_proj, bank_proj, det_c["candidates"][:, :, k], grid)
            c_cost = det_c["costs"][:, :, k]
            assert torch.equal(torch.isfinite(c_cost), o_info)
            if o_info.any():
                assert (c_cost[o_info].double() - o_cost[o_info]).abs().max().item() < 2e-6

    # Verify cache invalidation guard catches in-place reference mutation
    refs = torch.randn(2, 16, 8)
    basis = torch.randn(8, 4)
    matcher = SCRMMatcher(refs, basis, grid=(4, 4), use_edge_cache=True)
    matcher.references[0, 0].add_(1.0)
    try:
        matcher.match(refs, torch.tensor([0, 1]))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when cached references are mutated in-place")


def test_training_step_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(0)
    model = SCRMDEGCModel.from_variant("full", feature_dim=16, hidden_dim=8)
    refs = torch.randn(3, 16, 16)
    matcher = SCRMMatcher.fit(refs, pca_rank=8, grid=(4, 4), topk=4, use_edge_cache=True)
    model.set_references(refs, matcher)
    opts = model.make_optimizers()

    raw = torch.randn(2, 16, 16)
    ids = torch.tensor([0, 2])
    noise = torch.normal(0.0, 0.015, raw.shape)
    loss = train_one_step(model, opts, raw, ids, noise, beta=0.3)
    assert math.isfinite(loss) and loss > 0.0

    # Verify synthesis, readout, and checkpoint roundtrip
    model.eval()
    probs, pred_ids = model.predict_raw(raw)
    maps, scores = patch_scores_to_anomaly_maps(probs.reshape(2, 4, 4), size=(32, 32), sigma=1.0)
    assert maps.shape == (2, 32, 32) and scores.shape == (2,)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "test.pth"
        save_checkpoint(ckpt, model, ["c0", "c1", "c2"], "full", epoch=1, config={"crop": 32})
        reloaded, payload = load_checkpoint(ckpt, device="cpu", use_edge_cache=True)
        probs2, pred_ids2 = reloaded.predict_raw(raw)
        assert torch.allclose(probs, probs2, atol=1e-6)
        assert torch.equal(pred_ids, pred_ids2)
        assert payload["variant"] == "full"


def test_metrics() -> None:
    y_img = np.array([0, 0, 1, 1], dtype=bool)
    s_img = np.array([0.1, 0.2, 0.8, 0.9])
    res = image_metrics(y_img, s_img)
    assert res["I-AUROC"] == 1.0 and res["I-AP"] == 1.0

    mask = np.zeros((16, 16), dtype=bool)
    mask[4:8, 4:8] = True
    weights, count = region_weights_for_mask(mask)
    assert count == 1
    score_map = np.where(mask, 0.95, 0.05)
    p_res = pixel_metrics(mask, score_map, weights, count, max_fpr=0.30)
    assert p_res["P-AUROC"] == 1.0 and p_res["P-AP"] == 1.0 and p_res["AUPRO"] == 1.0


def test_frozen_backbone_extractor() -> None:
    from torchvision import models

    bb = models.resnet18(weights=None).eval()
    extractor = FrozenBackboneExtractor(bb, device="cpu", feature_dim=64, image_size=64)
    before_bn = {k: v.clone() for k, v in bb.state_dict().items() if "running_" in k}
    extractor.train(True)  # Must stay strictly frozen in eval mode
    out = extractor(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 8 * 8, 64) and extractor.grid == (8, 8)
    assert all(torch.equal(v, bb.state_dict()[k]) for k, v in before_bn.items())


if __name__ == "__main__":
    test_frozen_backbone_extractor()
    test_degc_params_and_zero_init()
    test_crre_reference_and_batch_invariant_routing()
    test_scrm_cached_vs_uncached_vs_oracle()
    test_training_step_and_checkpoint_roundtrip()
    test_metrics()
    print("ALL SCRM-DEGC UNIT TESTS PASSED!")
