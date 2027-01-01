"""人群密度监测与聚集预警的单元测试。"""
import numpy as np
import pytest

from server.services.crowd import (CLS_PEDESTRIAN, CLS_PEOPLE, FrameSeries, LocalDensitySmoother,
                                    analyze, level_of)


def _box(x1, y1, x2, y2, cid, conf=0.9):
    return (x1, y1, x2, y2, cid, conf)


# ---------------------------------------------------------------- 分级

@pytest.mark.parametrize("density,key", [
    (0.0, "normal"),
    (0.99, "normal"),
    (1.0, "watch"),
    (1.99, "watch"),
    (2.0, "warn"),
    (3.99, "warn"),
    (4.0, "danger"),
    (9.5, "danger"),
])
def test_level_boundaries(density, key):
    lv = level_of(density)
    assert lv["key"] == key
    # 只有「警戒」及以上是预警事件
    assert lv["alert"] is (key in ("warn", "danger"))


def test_level_none_when_uncalibrated():
    """未标定（density=None）时返回 None，绝不给假结论。"""
    assert level_of(None) is None


# ---------------------------------------------------------------- 单帧统计

def test_count_only_people_classes():
    """行人 + 人群算人，车不算。"""
    boxes = [
        _box(0, 0, 10, 10, CLS_PEDESTRIAN),
        _box(0, 0, 10, 10, CLS_PEDESTRIAN),
        _box(0, 0, 10, 10, CLS_PEOPLE),
        _box(0, 0, 10, 10, 3),          # car
        _box(0, 0, 10, 10, 3),          # car
    ]
    r = analyze(boxes, 100, 100)
    assert r["count"] == 3
    assert r["count_pedestrian"] == 2
    assert r["count_people"] == 1


def test_people_weight_applied():
    """people 是「密集人群」框，按 weight 折算；原始计数仍分别上报。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEOPLE)] * 5
    r = analyze(boxes, 100, 100, people_weight=3.0)
    assert r["count_people"] == 5
    assert r["count"] == 15


def test_people_weight_invalid_falls_back_to_one():
    boxes = [_box(0, 0, 10, 10, CLS_PEOPLE)] * 4
    for bad in (0, -1, None):
        r = analyze(boxes, 100, 100, people_weight=bad)
        assert r["count"] == 4


def test_uncalibrated_gives_no_density():
    """显式关闭自动估算时，没给面积 -> density/level 都是 None，但人数和占比照常给。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 10
    r = analyze(boxes, 100, 100, auto_gsd=False)
    assert r["calibrated"] is False
    assert r["density"] is None
    assert r["level"] is None
    assert r["count"] == 10
    assert r["area_m2"] is None
    assert r["message"]
    assert 0 < r["occupancy_ratio"] < 1


def test_area_m2_calibration():
    """10 人 / 100 m² = 0.1 人/m² -> 正常。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 10
    r = analyze(boxes, 100, 100, area_m2=100.0)
    assert r["calibrated"] is True
    assert r["density"] == pytest.approx(0.1, abs=1e-3)
    assert r["level"]["key"] == "normal"
    assert r["area_m2"] == pytest.approx(100.0)
    assert r["message"] is None


def test_meters_per_px_calibration():
    """100×100 px、1 px = 0.1 m -> 画面 10×10 = 100 m²。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 10
    r = analyze(boxes, 100, 100, meters_per_px=0.1)
    assert r["area_m2"] == pytest.approx(100.0, abs=1e-2)
    assert r["density"] == pytest.approx(0.1, abs=1e-3)


def test_area_m2_wins_over_meters_per_px():
    """两个都给时以 area_m2 为准，避免口径含糊。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 10
    r = analyze(boxes, 100, 100, area_m2=50.0, meters_per_px=0.1)
    assert r["area_m2"] == pytest.approx(50.0)
    assert r["density"] == pytest.approx(0.2, abs=1e-3)


def test_custom_thresholds():
    """阈值可配置：把 watch 调到 0.05，同样的 0.1 人/m² 就该升级。"""
    boxes = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 10
    r = analyze(boxes, 100, 100, area_m2=100.0, watch=0.05, warn=0.5, danger=1.0)
    assert r["density"] == pytest.approx(0.1, abs=1e-3)
    assert r["level"]["key"] == "watch"


def test_occupancy_ratio_is_scale_invariant():
    """占比只跟框面积有关，跟画面分辨率无关。"""
    boxes = [_box(0, 0, 50, 50, CLS_PEDESTRIAN)] * 4   # 4 × 2500 = 10000 px²
    a = analyze(boxes, 200, 200)      # 10000 / 40000 = 0.25
    b = analyze(boxes, 400, 400)      # 框不变，画面变大 -> 占比变小
    assert a["occupancy_ratio"] == pytest.approx(0.25, abs=1e-3)
    assert b["occupancy_ratio"] == pytest.approx(10000 / 160000, abs=1e-3)


def test_empty_boxes():
    r = analyze([], 640, 640, area_m2=100.0)
    assert r["count"] == 0
    assert r["density"] == 0.0
    assert r["level"]["key"] == "normal"
    assert r["occupancy_ratio"] == 0.0


def test_accepts_numpy_boxes():
    """推理管线给的是 ndarray，必须能吃。"""
    arr = np.array([
        [0, 0, 10, 10, CLS_PEDESTRIAN, 0.9],
        [0, 0, 10, 10, CLS_PEOPLE, 0.8],
    ], dtype=float)
    r = analyze(arr, 100, 100, area_m2=10.0)
    assert r["count"] == 2
    assert r["density"] == pytest.approx(0.2, abs=1e-3)


# ---------------------------------------------------------------- 视频序列

def test_series_empty():
    s = FrameSeries(max_points=10)
    r = s.summary()
    assert r["frames"] == 0
    assert r["peak_count"] == 0
    assert r["peak_density"] is None
    assert r["calibrated"] is False
    assert r["series_count"] == []


def test_series_peak_and_alert_ratio():
    s = FrameSeries(max_points=300)
    # 10 帧：3 帧正常、2 帧关注、3 帧警戒、2 帧危险 -> 预警 5/10
    plan = [
        (5, 0.5, "normal"), (5, 0.5, "normal"), (5, 0.5, "normal"),
        (10, 1.5, "watch"), (10, 1.5, "watch"),
        (20, 3.0, "warn"), (20, 3.0, "warn"), (20, 3.0, "warn"),
        (40, 6.0, "danger"), (40, 6.0, "danger"),
    ]
    for n, d, k in plan:
        s.add(n, d, level_of(d))
    r = s.summary()
    assert r["frames"] == 10
    assert r["peak_count"] == 40
    assert r["peak_density"] == pytest.approx(6.0, abs=1e-3)
    assert r["peak_level"]["key"] == "danger"
    assert r["peak_level"]["alert"] is True
    assert r["alert_frames"] == 5
    assert r["alert_ratio"] == pytest.approx(0.5, abs=1e-3)
    assert r["calibrated"] is True


def test_series_peak_level_is_highest_not_last():
    """峰值等级取历史最高，不是最后一帧，最后一帧人散了也不能把预警抹掉。"""
    s = FrameSeries()
    s.add(40, 6.0, level_of(6.0))
    s.add(2, 0.2, level_of(0.2))
    assert s.summary()["peak_level"]["key"] == "danger"


def test_series_uncalibrated_has_no_density_curve():
    s = FrameSeries()
    for n in (1, 2, 3):
        s.add(n, None, None)
    r = s.summary()
    assert r["frames"] == 3
    assert r["peak_count"] == 3
    assert r["calibrated"] is False
    assert r["series_density"] == []
    assert r["series_count"] == [1, 2, 3]


def test_series_thinning_keeps_bounds():
    """超长视频在线抽稀：序列有界、首尾保留，峰值统计不受抽稀影响。"""
    s = FrameSeries(max_points=10)
    for i in range(1000):
        s.add(i, float(i) / 100.0, level_of(float(i) / 100.0))
    r = s.summary()
    assert 2 <= len(r["series_count"]) <= 10
    assert len(r["series_density"]) == len(r["series_count"])
    assert r["series_count"][0] == 0
    assert r["series_count"][-1] == 999
    assert r["frames"] == 1000
    assert r["peak_count"] == 999
    assert r["peak_density"] == pytest.approx(9.99)
    # 序列对象内部内存有界（不随帧数增长）
    assert len(s._counts.values) <= 10
    assert s._counts.stride > 1


def test_series_max_points_floor():
    """max_points 给得太小会被抬到 10，防止除零/退化。"""
    s = FrameSeries(max_points=1)
    for i in range(50):
        s.add(1, 1.0, level_of(1.0))
    r = s.summary()
    assert 2 <= len(r["series_count"]) <= 10
    assert r["frames"] == 50
    assert r["avg_count"] == 1.0


def test_series_memory_is_bounded():
    """长视频逐帧累积后内部序列仍不超过上限（不会线性涨内存）。"""
    s = FrameSeries(max_points=300)
    for i in range(50000):
        s.add(100 + (i % 7), 1.0 + (i % 5), level_of(1.0 + (i % 5)))
    assert len(s._counts.values) <= 300
    assert len(s._densities.values) <= 300
    r = s.summary()
    assert r["frames"] == 50000
    assert len(r["series_count"]) <= 300
    assert r["peak_count"] == 106
    assert r["avg_count"] == pytest.approx(103.0, abs=1e-6)


def _local_cell(peak: float) -> dict:
    grid = [[0.0] * 4 for _ in range(4)]
    grid[3][0] = peak
    return {"calibrated": True, "densities": grid, "peak_density": peak}


def test_smoother_ema_and_hysteresis():
    """EMA 平滑峰值；连续 confirm 帧越线才告警，连续 release 帧回落才解除。"""
    sm = LocalDensitySmoother(alpha=0.5, confirm=3, release=2)

    # 首帧 2.0 达 warn，但还没连续 3 帧 -> 不告警
    out = []
    for _ in range(2):
        r = sm.update(_local_cell(2.0))
        out.append(r)
    assert [x["alert"] for x in out] == [False, False]

    # 第 3 帧达到 confirm -> 告警生效
    r = sm.update(_local_cell(2.0))
    assert r["alert"] is True
    assert r["peak_level"]["key"] == "warn"
    assert r["peak_density"] == pytest.approx(2.0)

    # 峰值突然降到 0：EMA 未立刻归零，但即使低于阈值也需 release 帧才解除
    r = sm.update(_local_cell(0.0))
    assert r["alert"] is True
    assert r["peak_density"] < 2.0

    # 再给一帧低值：连续 release=2 帧，解除
    for _ in range(3):
        r = sm.update(_local_cell(0.0))
    assert r["alert"] is False


def test_smoother_ignores_uncalibrated():
    sm = LocalDensitySmoother()
    assert sm.update({"calibrated": False, "densities": None}) is None
    assert sm.update(None) is None


def test_auto_gsd_estimate_from_boxes():
    """未填面积时按行人框宽度估算 GSD 并给出密度（结果明确标注 estimated）。"""
    boxes = [_box(i * 30, 10, i * 30 + 20, 30, CLS_PEDESTRIAN) for i in range(10)]
    r = analyze(boxes, 1280, 720)  # 不给 area/mpp
    # 中位数框宽 20px -> GSD = 0.45/20 = 0.0225 m/px
    assert r["area_estimated"] is True
    assert r["gsd_m_per_px"] == pytest.approx(0.0225, abs=1e-6)
    assert r["gsd_quality"] == "good"
    assert r["gsd_n_boxes"] == 10
    assert r["calibrated"] is True
    area = 1280 * 720 * 0.0225 ** 2
    assert r["density"] == pytest.approx(10 / area, abs=1e-3)
    assert "估算" in (r["message"] or "")
    # 局部网格同样有密度，且带估算标记
    assert r["local"]["calibrated"] is True
    assert r["local"]["estimated"] is True


def test_auto_gsd_priority_manual_area_wins():
    """给了 area_m2 时以手填为准，不再估算。"""
    boxes = [_box(i * 30, 10, i * 30 + 20, 30, CLS_PEDESTRIAN) for i in range(10)]
    r = analyze(boxes, 1280, 720, area_m2=100.0)
    assert r["area_estimated"] is False
    assert r["gsd_m_per_px"] is None
    assert r["density"] == pytest.approx(0.1, abs=1e-3)


def test_auto_gsd_min_boxes_and_people_only():
    """行人框太少、或只有 people 多人框时不估算（people 宽度不可靠）。"""
    few = [_box(0, 0, 10, 10, CLS_PEDESTRIAN)] * 3
    r = analyze(few, 1280, 720)
    assert r["area_estimated"] is False
    assert r["calibrated"] is False

    ppl = [_box(0, 0, 10, 10, CLS_PEOPLE)] * 30
    r2 = analyze(ppl, 1280, 720)
    assert r2["area_estimated"] is False
    assert r2["calibrated"] is False


def test_auto_gsd_quality_flag():
    """框宽差异大（IQR/中位数高）时标记可信度，供前端提示。"""
    widths = [10] * 6 + [60] * 4          # 中位数 10，IQR/median 很大 -> poor
    boxes = [_box(0, 0, float(w), 30, CLS_PEDESTRIAN) for w in widths]
    r = analyze(boxes, 1280, 720)
    assert r["area_estimated"] is True
    assert r["gsd_quality"] == "poor"


def test_tilted_view_perspective_correction():
    """斜拍（梯形）：远端框小、近端框大 -> 按行估算 GSD 并分行计算面积。

    上边 0.45m 能放 12 个框（远，GSD 大），下边只能放 4 个框的 3 倍宽（近，GSD 小）。
    同样 10 人/格，近处格密度应远高于远处格。
    """
    top = [_box(100, 10, 112, 40, CLS_PEDESTRIAN) for _ in range(10)]    # 宽 12px，y2=40（第 0 带）
    bottom = [_box(100, 660, 136, 690, CLS_PEDESTRIAN) for _ in range(10)]  # 宽 36px，y2=690（最后一带）
    r = analyze(top + bottom, 1280, 720, local_cols=4, local_rows=4)

    assert r["area_estimated"] is True
    assert r["perspective_corrected"] is True
    assert r["gsd_far_m_per_px"] == pytest.approx(0.0375, abs=2e-3)   # 远
    assert r["gsd_near_m_per_px"] == pytest.approx(0.0125, abs=2e-3)  # 近
    assert r["gsd_near_m_per_px"] < r["gsd_far_m_per_px"]
    # 近处格面积小 -> 密度更高；峰值格应在底部行
    loc = r["local"]
    assert loc["densities"][3][0] > loc["densities"][0][0]
    assert loc["peak_cell"]["row"] == 3
    assert loc["peak_density"] > 0.5


def test_auto_gsd_filters_bad_aspect_ratio():
    """宽高比异常的框（只露头/严重遮挡）不参与宽度中位数，避免把 GSD 拉偏。"""
    good = [_box(i * 30, 0, i * 30 + 18, 50, CLS_PEDESTRIAN) for i in range(10)]  # 18x50，比例 0.36
    bad = [_box(i * 30, 0, i * 30 + 80, 40, CLS_PEDESTRIAN) for i in range(10)]   # 80x40，比例 2.0
    r = analyze(good + bad, 1280, 720)

    assert r["area_estimated"] is True
    assert r["gsd_m_per_px"] == pytest.approx(0.45 / 18, abs=1e-6)
    assert r["gsd_n_boxes"] == 10
    assert r["gsd_method"] == "width"


def test_auto_gsd_height_prior_fallback():
    """框宽不足 1px 不可靠时改用身高先验兜底（1.65m / 框高中位数）。"""
    boxes = [_box(i * 20, 0, i * 20 + 0.8, 4.0, CLS_PEDESTRIAN) for i in range(10)]
    r = analyze(boxes, 1280, 720)

    assert r["area_estimated"] is True
    assert r["gsd_method"] == "height"
    assert r["gsd_m_per_px"] == pytest.approx(1.65 / 4.0, abs=1e-6)
