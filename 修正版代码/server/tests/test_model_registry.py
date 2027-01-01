"""模型后端判定与导出权重候选发现测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 修正版代码/
sys.path.insert(0, str(ROOT))

from server.config import Settings
from server.services.model_registry import ModelRegistry


def test_detect_backend_by_suffix():
    assert ModelRegistry.detect_backend("best.pt") == "pytorch"
    assert ModelRegistry.detect_backend("C:/x/best.onnx") == "onnx"
    assert ModelRegistry.detect_backend("best.engine") == "tensorrt"
    assert ModelRegistry.detect_backend("best.trt") == "tensorrt"
    assert ModelRegistry.detect_backend("model.xml") == "openvino"
    assert ModelRegistry.detect_backend("best.tflite") == "tflite"


def test_weights_candidates_discovers_exported_onnx_and_engine(tmp_path):
    """导出的 best.onnx / best.engine（weights 或 weights/export）应自动进入候选，且 pt 优先。"""
    weights = tmp_path / "visdrone_v4" / "weights"
    (weights / "export").mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"x")
    (weights / "best.onnx").write_bytes(b"x")
    (weights / "export" / "best.engine").write_bytes(b"x")

    s = Settings(
        RUNS_DIRS=str(tmp_path), RUN_NAMES="visdrone_v4",
        FALLBACK_RUN_NAMES="", EXTRA_WEIGHTS="", WEIGHTS="",
    )
    cands = s.weights_candidates
    names = [Path(c).name for c in cands]

    assert names[0] == "best.pt"          # 默认仍优先 PyTorch 权重
    assert "best.onnx" in names
    assert "best.engine" in names         # weights/export/ 里的 engine 也被发现
    assert any(Path(c).parent.name == "export" for c in cands)


def test_weights_candidates_ignores_missing_export(tmp_path):
    """没有导出文件时不往候选里塞不存在的 onnx / engine 路径。"""
    s = Settings(
        RUNS_DIRS=str(tmp_path), RUN_NAMES="visdrone_v4",
        FALLBACK_RUN_NAMES="", EXTRA_WEIGHTS="", WEIGHTS="",
    )
    cands = s.weights_candidates
    assert all(not c.endswith(".onnx") and not c.endswith(".engine") for c in cands)
    assert any(c.endswith("best.pt") for c in cands)


def test_models_endpoint_exposes_backend(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    data = r.json()
    assert "backend" in data
    assert "model_info" in data


def test_status_model_has_backend_field(client):
    r = client.get("/api/v1/status")
    assert r.status_code == 200
    model = r.json()["model"]
    assert "backend" in model
    assert "format" in model
