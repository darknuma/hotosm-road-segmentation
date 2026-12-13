"""Unit tests for the local 50% Buffered F1 + 30% APLS + 20% TOPO F1 scorer."""

from __future__ import annotations

import pytest

from hotosm_roads.metrics import compute_tile_apls, compute_tile_topo_f1, evaluate_predictions
from hotosm_roads.wkt_utils import EMPTY_WKT


def test_exact_match_scores_one() -> None:
    gt = "MULTILINESTRING ((10 100, 200 100), (100 10, 100 200))"
    res = evaluate_predictions(
        gt_wkts=[gt, EMPTY_WKT],
        pred_wkts=[gt, EMPTY_WKT],
        tile_shapes=[(256, 256), (256, 256)],
        metres_per_pixel=[0.25, 0.25],
    )
    assert res.buffered_f1 == pytest.approx(1.0)
    assert res.apls == pytest.approx(1.0)
    assert res.topo_f1 == pytest.approx(1.0)
    assert res.score == pytest.approx(1.0)
    assert res.num_apls_tiles == 1


def test_buffered_f1_respects_one_metre_scale() -> None:
    gt = "MULTILINESTRING ((20 50, 180 50))"
    # Shifted by 2 pixels: at 0.4 m/px => 0.8 m (<= 1.0 m -> F1 == 1.0)
    pred_within = "MULTILINESTRING ((20 52, 180 52))"
    res_in = evaluate_predictions(
        gt_wkts=[gt],
        pred_wkts=[pred_within],
        tile_shapes=[(200, 200)],
        metres_per_pixel=[0.4],
    )
    assert res_in.buffered_f1 == pytest.approx(1.0)

    # Shifted by 2 pixels: at 0.8 m/px => 1.6 m (> 1.0 m -> F1 == 0.0)
    res_out = evaluate_predictions(
        gt_wkts=[gt],
        pred_wkts=[pred_within],
        tile_shapes=[(200, 200)],
        metres_per_pixel=[0.8],
    )
    assert res_out.buffered_f1 == pytest.approx(0.0)


def test_broken_road_gap_penalizes_apls() -> None:
    gt = "MULTILINESTRING ((10 100, 220 100))"
    # 30 px gap in the middle disconnects the two halves
    broken_pred = "MULTILINESTRING ((10 100, 100 100), (130 100, 220 100))"
    apls_intact = compute_tile_apls(gt, gt, metres_per_pixel=0.3)
    apls_broken = compute_tile_apls(gt, broken_pred, metres_per_pixel=0.3)
    assert apls_intact == pytest.approx(1.0)
    assert apls_broken is not None and apls_broken < 0.7


def test_hallucinated_roads_penalize_topo_f1() -> None:
    gt = "MULTILINESTRING ((20 50, 180 50))"
    pred_with_fp = "MULTILINESTRING ((20 50, 180 50), (20 180, 180 180))"
    topo_exact = compute_tile_topo_f1(gt, gt, metres_per_pixel=0.3)
    topo_fp = compute_tile_topo_f1(gt, pred_with_fp, metres_per_pixel=0.3)
    assert topo_exact == pytest.approx(1.0)
    assert topo_fp is not None and topo_fp < 0.75
