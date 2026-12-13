"""Tests for WKT vectorization, submission validation, losses, and end-to-end training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shapely.geometry import LineString

from hotosm_roads.config import TrainConfig, VectorizeConfig
from hotosm_roads.dataset import generate_synthetic_dataset
from hotosm_roads.infer import predict_submission
from hotosm_roads.losses import RoadTopologyLoss
from hotosm_roads.metrics import evaluate_predictions
from hotosm_roads.train import train_one_fold
from hotosm_roads.wkt_utils import (
    EMPTY_WKT,
    _bridge_nearby_endpoints,
    mask_to_multilinestring_wkt,
    rasterize_road_target,
    validate_submission,
)


def test_mask_to_wkt_roundtrip_t_junction() -> None:
    gt = "MULTILINESTRING ((20 100, 200 100), (110 20, 110 100))"
    target = rasterize_road_target(gt, height=220, width=220, metres_per_pixel=0.3, half_width_m=1.0)
    pred_wkt = mask_to_multilinestring_wkt(
        target,
        metres_per_pixel=0.3,
        cfg=VectorizeConfig(prob_threshold=0.5, hysteresis_low=0.3),
    )
    assert pred_wkt.startswith("MULTILINESTRING (")
    res = evaluate_predictions(
        gt_wkts=[gt],
        pred_wkts=[pred_wkt],
        tile_shapes=[(220, 220)],
        metres_per_pixel=[0.3],
    )
    assert res.buffered_f1 > 0.85
    assert res.apls > 0.80
    assert res.topo_f1 > 0.75


def test_empty_prob_map_returns_empty_wkt() -> None:
    probs = np.zeros((64, 64), dtype=np.float32)
    assert mask_to_multilinestring_wkt(probs, metres_per_pixel=0.3) == EMPTY_WKT


def test_validate_submission_catches_format_errors() -> None:
    bad_df = pd.DataFrame(
        {
            "ID": ["ID_1"],
            "geometry": ["LINESTRING (0 0, 10 10)"],
            "metres_per_pixel": [0.3],
        }
    )
    errors = validate_submission(bad_df, expected_ids=["ID_1"])
    assert len(errors) == 2

    good_df = pd.DataFrame(
        {
            "ID": ["ID_1", "ID_2"],
            "geometry": ["MULTILINESTRING ((0 0, 10 10))", EMPTY_WKT],
            "metres_per_pixel": ["", ""],
        }
    )
    assert validate_submission(good_df, expected_ids=["ID_1", "ID_2"]) == []


def test_road_topology_loss_backward() -> None:
    loss_fn = RoadTopologyLoss()
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = torch.zeros(2, 1, 64, 64)
    targets[:, :, 30:34, 8:56] = 1.0
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_end_to_end_synthetic_train_and_infer(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    generate_synthetic_dataset(data_dir, num_train=10, num_test=4, tile_size=128, seed=7)

    cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=out_dir,
        use_fallback_unet=True,
        image_size=128,
        batch_size=2,
        epochs=1,
        num_workers=0,
        n_folds=4,
        fold=0,
        use_tta=False,
        seed=7,
    )
    result = train_one_fold(cfg, group_col="region", eval_every=1, device_str="cpu")
    ckpt = Path(str(result["checkpoint"]))
    assert ckpt.is_file()
    assert (out_dir / "oof_fold0.csv").is_file()
    assert (out_dir / "oof_probs_fold0.npz").is_file()

    sub_path = out_dir / "submission.csv"
    predict_submission(
        data_dir=data_dir,
        checkpoint_paths=[ckpt],
        output_csv=sub_path,
        batch_size=2,
        num_workers=0,
        use_tta=False,
        device_str="cpu",
    )
    sub_df = pd.read_csv(sub_path, keep_default_na=False)
    assert list(sub_df.columns) == ["ID", "geometry", "metres_per_pixel"]
    assert len(sub_df) == 4


def test_collinear_bridging_and_empty_gating() -> None:
    # Two collinear segments with a 6px gap should bridge
    collinear = [LineString([(10, 50), (40, 50)]), LineString([(46, 50), (80, 50)])]
    bridged = _bridge_nearby_endpoints(collinear, max_gap_px=10.0, max_angle_deg=45.0)
    assert len(bridged) == 3

    # Two parallel streets 6px apart ending at x=40 should NOT bridge sideways
    parallel = [LineString([(10, 50), (40, 50)]), LineString([(10, 56), (40, 56)])]
    not_bridged = _bridge_nearby_endpoints(parallel, max_gap_px=10.0, max_angle_deg=45.0)
    assert len(not_bridged) == 2

    # Short noise blob should be gated to EMPTY by min_total_length_m
    probs = np.zeros((64, 64), dtype=np.float32)
    probs[30:35, 30:36] = 0.9
    wkt = mask_to_multilinestring_wkt(
        probs,
        metres_per_pixel=0.3,
        cfg=VectorizeConfig(min_component_area_px=4, min_total_length_m=10.0),
    )
    assert wkt == EMPTY_WKT


def test_scaled_subpixel_rasterization() -> None:
    gt = "MULTILINESTRING ((10 128, 246 128))"
    mask_512 = rasterize_road_target(
        gt,
        height=512,
        width=512,
        metres_per_pixel=0.3,
        half_width_m=1.0,
        scale_x=2.0,
        scale_y=2.0,
    )
    assert mask_512.shape == (512, 512)
    # Centerline should sit at y=256 and stay empty far away
    assert mask_512[256, 256] == 1.0
    assert mask_512[100, 256] == 0.0
