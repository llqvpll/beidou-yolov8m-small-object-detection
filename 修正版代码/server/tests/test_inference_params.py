"""推理层参数测试：切片开关透传与人群密度请求级覆盖。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]  # 修正版代码/
sys.path.insert(0, str(ROOT))

from server.config import Settings
from server.services.inference import InferenceService


def _service(**kw) -> InferenceService:
    """用最小假依赖构造推理服务（不加载模型、不碰串口）。"""
    s = Settings(**kw)
    registry = SimpleNamespace(
        is_real=lambda: True, device="cpu", error=None,
        get_model=lambda: None, loaded_variant="v4",
    )
    beidou = SimpleNamespace(
        gsd=lambda: (0.0, False, None),
        info=lambda: {},
        geo_map=lambda *a, **k: (None, None),
    )
    return InferenceService(registry, beidou, s)


# ============================ 切片开关 ============================ #
def test_predict_auto_uses_slice_when_requested():
    """请求切片且服务端启用时必须走切片推理（图片与视频共用的统一入口）。"""
    inf = _service(SLICE_ENABLED=True, SLICE_ENGINE="builtin")
    calls: list[str] = []
    inf._predict_slice = lambda *a, **k: calls.append("slice") or [(0, 0, 1, 1, 0, 0.9)]
    inf._predict_standard = lambda *a, **k: calls.append("standard") or []

    boxes, engine = inf._predict_auto(None, None, 0.25, 0.45, 640, 300, True)

    assert engine == "slice"
    assert calls == ["slice"]
    assert boxes == [(0, 0, 1, 1, 0, 0.9)]


def test_predict_auto_standard_when_not_requested():
    inf = _service(SLICE_ENABLED=True)
    calls: list[str] = []
    inf._predict_slice = lambda *a, **k: calls.append("slice") or []
    inf._predict_standard = lambda *a, **k: calls.append("standard") or []

    _, engine = inf._predict_auto(None, None, 0.25, 0.45, 640, 300, False)

    assert engine == "standard"
    assert calls == ["standard"]


def test_predict_auto_standard_when_slice_disabled():
    """服务端关掉切片时，即使请求切片也必须走标准推理。"""
    inf = _service(SLICE_ENABLED=False)
    calls: list[str] = []
    inf._predict_slice = lambda *a, **k: calls.append("slice") or []
    inf._predict_standard = lambda *a, **k: calls.append("standard") or []

    _, engine = inf._predict_auto(None, None, 0.25, 0.45, 640, 300, True)

    assert engine == "standard"
    assert calls == ["standard"]


def test_predict_auto_falls_back_when_slice_fails():
    """内置切片抛异常时回退标准推理，不能让整帧失败。"""
    inf = _service(SLICE_ENABLED=True, SLICE_ENGINE="builtin")
    calls: list[str] = []

    def _boom(*a, **k):
        calls.append("slice")
        raise RuntimeError("boom")

    inf._predict_slice = _boom
    inf._predict_standard = lambda *a, **k: calls.append("standard") or []

    _, engine = inf._predict_auto(None, None, 0.25, 0.45, 640, 300, True)

    assert engine == "standard"
    assert calls == ["slice", "standard"]


def test_predict_auto_falls_back_to_builtin_when_sahi_fails():
    """sahi 不可用时回退内置切片，而不是直接退到标准推理。"""
    inf = _service(SLICE_ENABLED=True, SLICE_ENGINE="sahi")
    calls: list[str] = []

    def _boom(*a, **k):
        calls.append("sahi")
        raise RuntimeError("sahi 未安装")

    inf._predict_sahi = _boom
    inf._predict_slice = lambda *a, **k: calls.append("slice") or []
    inf._predict_standard = lambda *a, **k: calls.append("standard") or []

    _, engine = inf._predict_auto(None, None, 0.25, 0.45, 640, 300, True)

    assert engine == "slice"
    assert calls == ["sahi", "slice"]


def test_predict_video_passes_slice_and_crowd_to_video_pass(tmp_path):
    """视频入口必须把切片开关与人群密度覆盖项继续传给逐帧处理。

    回归：此前 predict_video 根本没有 slice 参数，视频切片开关在链路中途被丢弃。
    """
    inf = _service()
    seen: dict = {}

    def _fake_pass(model, input_path, out_path, fourcc, conf, iou, imgsz, max_det,
                   progress_cb, area_m2=None, meters_per_px=None, slice_=False,
                   crowd_overrides=None):
        seen["slice_"] = slice_
        seen["crowd_overrides"] = crowd_overrides
        return {
            "total": 0, "frames": 1, "readback_frames": 1, "avg_per_frame": 0.0,
            "max_per_frame": 0, "class_count": [], "fps": 25.0, "size": [64, 64],
            "codec": fourcc, "requested_codec": fourcc, "bytes": 2048, "crowd": None,
        }

    inf._video_pass = _fake_pass
    out = inf.predict_video("in.mp4", tmp_path, slice_=True,
                            crowd_overrides={"local_cols": 8})

    assert seen["slice_"] is True
    assert seen["crowd_overrides"] == {"local_cols": 8}
    assert out["stats"]["frames"] == 1# ============================ 人群密度参数覆盖 ============================ #
def test_crowd_kwargs_defaults_from_settings():
    inf = _service()
    s = inf.settings
    kw = inf._crowd_kwargs()

    assert kw["local_enabled"] == s.CROWD_LOCAL_ENABLED
    assert kw["local_cols"] == s.CROWD_LOCAL_GRID_COLS
    assert kw["local_rows"] == s.CROWD_LOCAL_GRID_ROWS
    assert kw["auto_gsd"] == s.CROWD_AUTO_GSD
    assert kw["person_width_m"] == s.CROWD_PERSON_WIDTH_M
    assert kw["min_gsd_boxes"] == s.CROWD_AUTO_GSD_MIN_BOXES
    assert kw["gsd_bands"] == s.CROWD_AUTO_GSD_BANDS
    assert kw["gsd_min_per_band"] == s.CROWD_AUTO_GSD_MIN_PER_BAND
    assert (kw["watch"], kw["warn"], kw["danger"]) == (s.CROWD_WATCH, s.CROWD_WARN, s.CROWD_DANGER)


def test_crowd_kwargs_overrides_only_explicit_values():
    """显式给出的键覆盖全局；None 表示未给出，必须沿用全局配置。"""
    inf = _service()
    s = inf.settings
    kw = inf._crowd_kwargs({"local_cols": 8, "auto_gsd": False, "local_rows": None})

    assert kw["local_cols"] == 8
    assert kw["auto_gsd"] is False
    assert kw["local_rows"] == s.CROWD_LOCAL_GRID_ROWS


def test_crowd_kwargs_ignores_unknown_keys():
    inf = _service()
    kw = inf._crowd_kwargs({"bogus": 1})
    assert "bogus" not in kw


def test_crowd_kwargs_none_equals_empty():
    inf = _service()
    assert inf._crowd_kwargs(None) == inf._crowd_kwargs({})


# ============================ 接口层参数接受 ============================ #
def test_detect_json_accepts_crowd_overrides(client):
    r = client.post("/api/v1/detect/json", json={
        "image": "data:image/jpeg;base64,/9j/4AAQ",
        "local_cols": 8, "local_rows": 6, "auto_gsd": False,
        "person_width_m": 0.5, "gsd_bands": 12, "gsd_min_per_band": 4,
        "min_gsd_boxes": 10, "local_enabled": True,
    })
    assert r.status_code == 200, r.text


def test_detect_multipart_accepts_crowd_overrides(client):
    r = client.post(
        "/api/v1/detect",
        data={"local_cols": 8, "auto_gsd": "false", "gsd_bands": 12},
        files={"file": ("x.jpg", b"\xff\xd8\xff", "image/jpeg")},
    )
    assert r.status_code == 200, r.text


def test_video_accepts_slice_and_crowd_form_fields(client):
    """演示模式下视频会被拒（不支持视频推理），但参数解析必须通过（不能是 422）。"""
    r = client.post(
        "/api/v1/video",
        data={"slice": "true", "local_cols": 8, "auto_gsd": "false"},
        files={"file": ("v.mp4", b"\x00" * 16, "video/mp4")},
    )
    assert r.status_code != 422, r.text
