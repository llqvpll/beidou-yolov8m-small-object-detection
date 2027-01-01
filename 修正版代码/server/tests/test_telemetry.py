"""运行指标（/metrics）与响应压缩（gzip）测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 修正版代码/
sys.path.insert(0, str(ROOT))

from server.core import telemetry


def test_metrics_endpoint_exposes_counters(client):
    """访问接口后 /metrics 必须给出 Prometheus 文本格式的计数与耗时。"""
    telemetry.reset_metrics()
    assert client.get("/api/v1/status").status_code == 200

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "text/plain" in m.headers.get("content-type", "")

    body = m.text
    assert "# TYPE bds_http_requests_total counter" in body
    assert "# TYPE bds_http_request_duration_seconds summary" in body
    assert 'path="/status"' in body          # 取路由模板，不含前缀与参数值
    assert "bds_http_request_duration_seconds_count{" in body


def test_metrics_records_error_status(client):
    """未匹配路由（404）也要计数，且路径归一为 other 避免标签基数爆炸。"""
    telemetry.reset_metrics()
    assert client.get("/api/v1/definitely-not-a-route").status_code == 404

    body = client.get("/metrics").text
    assert 'status="404"' in body
    assert 'path="other"' in body


def test_large_static_assets_are_gzipped(client):
    """首页 HTML 较大，带 Accept-Encoding: gzip 时应返回压缩体。"""
    r = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200
    assert r.headers.get("content-encoding") == "gzip"
    assert "Accept-Encoding" in r.headers.get("vary", "")
