"""局部人群密度（Rust 加速 + Python 回退）的单元测试。"""
import pytest

from server.services.crowd import analyze, level_of
from server.services.local_density import (
    CLS_PEDESTRIAN,
    CLS_PEOPLE,
    library_available,
    local_density,
)


def _box(x1, y1, x2, y2, cid=CLS_PEDESTRIAN, conf=0.9):
    return (x1, y1, x2, y2, cid, conf)


# ---------------------------------------------------------------- 核心算法

def test_peak_in_corner_not_averaged_away():
    """8 人挤在左下角、画面其余为空：全局密度很低，但局部峰值应触发预警。"""
    boxes = [_box(5, 60, 15, 90) for _ in range(8)]
    r = local_density(boxes, 100, 100, area_m2=100.0, cols=4, rows=4)

    # 100 m² / 16 格 = 6.25 m²/格；8 人 / 6.25 = 1.28 人/m²
    assert r["grid"] == {"cols": 4, "rows": 4}
    assert r["cell_area_m2"] == pytest.approx(6.25)
    assert r["counts"][3][0] == pytest.approx(8.0)
    assert r["densities"][3][0] == pytest.approx(1.28, abs=1e-3)
    assert r["peak_density"] == pytest.approx(1.28, abs=1e-3)
    assert r["peak_cell"]["row"] == 3
    assert r["peak_cell"]["col"] == 0
    assert r["peak_level"]["key"] == "watch"
    # 全局平均 8/100 = 0.08
    assert r["global_density"] == pytest.approx(0.08, abs=1e-3)
    assert r["concentration"] == pytest.approx(16.0, abs=1e-2)
    assert r["peak_share"] == pytest.approx(1.0)
    assert r["occupied_cells"] == 1
    assert r["total_cells"] == 16


def test_foot_point_assignment():
    """按 bbox 底边中点（脚的位置）归格，而不是中心点。"""
    # 盒子中心 y=20（第 0 行）但底边 y=30（第 1 行）
    r = local_density([_box(45, 10, 55, 30)], 100, 100, area_m2=100.0, cols=4, rows=4)
    assert r["peak_cell"]["row"] == 1
    assert r["peak_cell"]["col"] == 2


def test_uncalibrated_gives_counts_but_no_density():
    r = local_density([_box(5, 60, 15, 90)] * 8, 100, 100, cols=4, rows=4)
    assert r["calibrated"] is False
    assert r["densities"] is None
    assert r["peak_density"] is None
    assert r["global_density"] is None
    assert r["peak_level"] is None
    assert r["counts"][3][0] == pytest.approx(8.0)
    assert r["peak_count"] == pytest.approx(8.0)
    assert r["message"]


def test_people_weight_applied_locally():
    boxes = [
        _box(5, 60, 15, 90, CLS_PEOPLE),
        _box(5, 60, 15, 90, CLS_PEOPLE),
        _box(5, 60, 15, 90, CLS_PEDESTRIAN),
    ]
    r = local_density(boxes, 100, 100, area_m2=100.0, people_weight=3.0,
                      cols=4, rows=4)
    # 2 个 people × 3 + 1 个 pedestrian = 7
    assert r["counts"][3][0] == pytest.approx(7.0)
    assert r["total_weighted"] == pytest.approx(7.0)
    assert r["count_people"] == 2
    assert r["count_pedestrian"] == 1
    assert r["peak_density"] == pytest.approx(7.0 / 6.25, abs=1e-3)


def test_other_classes_ignored_and_empty():
    boxes = [_box(45, 70, 55, 90, 3), _box(45, 70, 55, 90, 9)]  # car / others
    r = local_density(boxes, 100, 100, area_m2=100.0)
    assert r["total_weighted"] == 0
    assert r["peak_density"] == 0
    assert r["peak_level"]["key"] == "normal"
    assert r["peak_cell"] is None

    r2 = local_density([], 100, 100, area_m2=100.0)
    assert r2["total_weighted"] == 0
    assert r2["peak_level"]["key"] == "normal"


def test_grid_shape_and_custom_grid():
    r = local_density([_box(5, 60, 15, 90)], 100, 100, area_m2=50.0, cols=2, rows=1)
    assert r["grid"] == {"cols": 2, "rows": 1}
    assert len(r["counts"]) == 1 and len(r["counts"][0]) == 2
    # 50 m² / 2 格 = 25 m²/格
    assert r["cell_area_m2"] == pytest.approx(25.0)
    assert r["densities"][0][0] == pytest.approx(1 / 25, abs=1e-3)


def test_rust_and_python_engines_agree():
    boxes = ([_box(5, 60, 15, 90) for _ in range(6)]
             + [_box(80, 10, 95, 40, CLS_PEOPLE) for _ in range(2)])
    py = local_density(boxes, 100, 100, area_m2=80.0, people_weight=2.0,
                       cols=4, rows=4, engine="python")
    rs = local_density(boxes, 100, 100, area_m2=80.0, people_weight=2.0,
                       cols=4, rows=4, engine="rust")
    assert py["engine"] == "python"
    # 没装 Rust 库时 engine="rust" 会回退
    assert rs["engine"] == ("rust" if library_available() else "python")
    for key in ("cell_area_m2", "total_weighted", "peak_density",
                "global_density", "peak_share", "concentration"):
        assert py[key] == pytest.approx(rs[key], abs=1e-6)
    assert py["counts"] == rs["counts"]
    assert py["peak_cell"] == rs["peak_cell"]
    assert py["peak_level"] == rs["peak_level"]


def test_malformed_boxes_are_tolerated_like_python_fallback():
    """异常输入（5 元组 / NaN / Inf / 非法坐标）不能把请求打崩，且与回退口径一致。"""
    # 旧调用方可能只传 5 元组：Rust 转换失败应自动回退，而不是抛 500
    r = local_density([(5, 60, 15, 90, CLS_PEDESTRIAN)], 100, 100, area_m2=100.0)
    assert r["total_weighted"] == pytest.approx(1.0)
    assert r["engine"] in ("rust", "python")

    # class_id = NaN 不能因 NaN as i32 == 0 被当成 pedestrian
    r2 = local_density([(5, 60, 15, 90, float("nan"), 0.9)], 100, 100, area_m2=100.0)
    assert r2["total_weighted"] == 0.0

    # class_id = inf 跳过
    r3 = local_density([(5, 60, 15, 90, float("inf"), 0.9)], 100, 100, area_m2=100.0)
    assert r3["total_weighted"] == 0.0

    # 坐标 NaN：跳过且不计数
    r4 = local_density([(float("nan"), 60, 15, 90, CLS_PEDESTRIAN, 0.9)],
                       100, 100, area_m2=100.0)
    assert r4["total_weighted"] == 0.0
    assert r4["count_pedestrian"] == 0

    # people_weight=inf 回退为 1.0，不产生 inf/nan 输出
    r5 = local_density([(5, 60, 15, 90, CLS_PEOPLE, 0.9)], 100, 100,
                       area_m2=100.0, people_weight=float("inf"))
    assert r5["total_weighted"] == pytest.approx(1.0)


def test_rust_engine_is_actually_used_when_available():
    if not library_available():
        pytest.skip("本机未构建 Rust 动态库，跳过引擎断言")
    r = local_density([_box(5, 60, 15, 90)], 100, 100, area_m2=100.0, engine="rust")
    assert r["engine"] == "rust"


# ---------------------------------------------------------------- 接入 crowd.analyze

def test_crowd_analyze_risk_uses_local_peak():
    """全局等级 normal，但局部峰值达到 watch -> risk_level 取局部，且不改变原 level/density。"""
    boxes = [_box(5, 60, 15, 90) for _ in range(8)]
    r = analyze(boxes, 100, 100, area_m2=100.0, local_cols=4, local_rows=4)
    # 既有字段保持原语义（兼容旧调用方）
    assert r["density"] == pytest.approx(0.08, abs=1e-3)
    assert r["level"]["key"] == "normal"
    # 新增局部字段
    assert r["local"]["peak_density"] == pytest.approx(1.28, abs=1e-3)
    assert r["local"]["peak_level"]["key"] == "watch"
    assert r["risk_level"]["key"] == "watch"
    assert r["risk_basis"] == "local_peak"
    assert r["alert"] is False  # watch 仍不算预警事件（按既有定义 warn 起算）


def test_crowd_analyze_local_escalates_to_warn_and_danger():
    # 4×4 网格，单格 6.25 m²：16 人 -> 2.56 人/m² -> warn
    boxes = [_box(5, 60, 15, 90) for _ in range(16)]
    r = analyze(boxes, 100, 100, area_m2=100.0)
    assert r["level"]["key"] == "normal"     # 全局 0.16
    assert r["local"]["peak_level"]["key"] == "warn"
    assert r["risk_level"]["key"] == "warn"
    assert r["alert"] is True

    # 32 人 -> 5.12 人/m² -> danger
    r2 = analyze([_box(5, 60, 15, 90) for _ in range(32)], 100, 100, area_m2=100.0)
    assert r2["risk_level"]["key"] == "danger"
    assert r2["risk_basis"] == "local_peak"


def test_crowd_analyze_uncalibrated_local_is_counts_only():
    r = analyze([_box(5, 60, 15, 90)] * 4, 100, 100)
    assert r["calibrated"] is False
    assert r["local"]["calibrated"] is False
    assert r["local"]["peak_level"] is None
    assert r["risk_level"] is None
    assert r["risk_basis"] is None


def test_crowd_analyze_local_disabled():
    r = analyze([_box(5, 60, 15, 90)] * 8, 100, 100, area_m2=100.0, local_enabled=False)
    assert r["local"] is None
    assert r["risk_level"]["key"] == r["level"]["key"]
    assert r["risk_basis"] == "global"


def test_crowd_analyze_uniform_scene_global_wins():
    """均匀分布时局部峰值不比全局更高等级，risk_basis 保持 global。"""
    boxes = []
    for row in range(4):
        for col in range(4):
            # 每个格子均匀放 1 人（放在格子底部，保证落在对应行）
            x = col * 25 + 10
            y = row * 25 + 10
            boxes.append(_box(x, y - 8, x + 6, y + 8))
    r = analyze(boxes, 100, 100, area_m2=100.0)
    assert r["local"]["peak_density"] == pytest.approx(r["density"], abs=1e-6)
    assert r["risk_basis"] == "global"


# ---------------------------------------------------------------- FrameSeries

def test_frame_series_tracks_local_peak():
    from server.services.crowd import FrameSeries

    s = FrameSeries(max_points=100)
    s.add(4, 0.16, level_of(0.16), local_peak_density=1.28, local_level=level_of(1.28))
    s.add(6, 0.24, level_of(0.24), local_peak_density=2.56, local_level=level_of(2.56))
    s.add(2, 0.08, level_of(0.08), local_peak_density=0.64, local_level=level_of(0.64))
    r = s.summary()
    assert r["peak_local_density"] == pytest.approx(2.56)
    assert r["peak_local_level"]["key"] == "warn"
    assert r["local_alert_frames"] == 1
    assert r["local_alert_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert r["series_local_density"] == [1.28, 2.56, 0.64]
    # 旧字段不受影响
    assert r["peak_density"] == pytest.approx(0.24)
    assert r["peak_level"]["key"] == "normal"


def test_frame_series_local_level_without_density_still_reported():
    """只传 local_level 不传密度时，等级也应被记录（不因 densities 为空返回 None）。"""
    from server.services.crowd import FrameSeries

    s = FrameSeries()
    s.add(1, 0.1, level_of(0.1), local_level=level_of(2.5))
    r = s.summary()
    assert r["peak_local_level"]["key"] == "warn"
    assert r["peak_local_density"] is None


def test_frame_series_without_local_stays_backward_compatible():
    from server.services.crowd import FrameSeries

    s = FrameSeries()
    s.add(1, 0.1, level_of(0.1))
    r = s.summary()
    assert r["peak_local_density"] is None
    assert r["peak_local_level"] is None
    assert r["series_local_density"] == []
    assert r["local_alert_frames"] == 0


def test_plaza_crowd_hotspot_detected_despite_low_global():
    """广场 200 人、190 人挤在左下角：全局密度正常，但局部峰值应触发预警。"""
    crowd = [_box(80, 680, 120, 700) for _ in range(190)]
    crowd += [_box(1000, 120, 1040, 150) for _ in range(10)]
    assert len(crowd) == 200

    r = analyze(crowd, 1280, 720, area_m2=800.0, local_cols=4, local_rows=4)
    # 全局：200 / 800 = 0.25 人/m² -> 正常
    assert r["density"] == pytest.approx(0.25)
    assert r["level"]["key"] == "normal"
    # 局部：左下格 190 / 50 = 3.8 人/m² -> 警戒
    assert r["local"]["peak_density"] == pytest.approx(3.8)
    assert r["local"]["peak_level"]["key"] == "warn"
    assert r["local"]["peak_cell"]["row"] == 3
    assert r["local"]["peak_cell"]["col"] == 0
    assert r["risk_level"]["key"] == "warn"
    assert r["risk_basis"] == "local_peak"
    assert r["alert"] is True


def test_row_areas_trapz():
    """row_areas：每行整行面积不同 -> 各行密度按各自面积算，峰值按密度选。"""
    boxes = [_box(5, 10, 15, 20), _box(5, 660, 15, 690)]
    ra = [200.0, 150.0, 100.0, 50.0]
    py = local_density(boxes, 100, 100, row_areas=ra, cols=4, rows=4, engine="python")
    rs = local_density(boxes, 100, 100, row_areas=ra, cols=4, rows=4, engine="rust")
    for r in (py, rs):
        assert r["calibrated"] is True
        assert r["densities"][0][0] == pytest.approx(0.02, abs=1e-4)   # 1/(200/4)
        assert r["densities"][3][0] == pytest.approx(0.08, abs=1e-4)   # 1/(50/4)
        assert r["peak_cell"]["row"] == 3
        assert r["global_density"] == pytest.approx(2 / 500, abs=1e-6)
    assert py["counts"] == rs["counts"]
    assert py["densities"] == rs["densities"]
