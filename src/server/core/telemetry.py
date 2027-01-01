"""运行指标：HTTP 请求计数与耗时，Prometheus 文本格式导出（零依赖）。

只统计 HTTP 层（方法 / 路由模板 / 状态码），路径取路由模板而非真实 URL，
避免路径参数（job_id 等）打爆标签基数。
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict

_LOCK = threading.Lock()
_REQUESTS: dict[tuple[str, str, str], int] = defaultdict(int)
_DURATION_SUM: dict[tuple[str, str, str], float] = defaultdict(float)
_DURATION_COUNT: dict[tuple[str, str, str], int] = defaultdict(int)


def record_http(method: str, path: str, status: int, duration_s: float) -> None:
    """记录一次 HTTP 请求。"""
    key = (method or "GET", path or "other", str(status))
    with _LOCK:
        _REQUESTS[key] += 1
        _DURATION_SUM[key] += max(0.0, duration_s)
        _DURATION_COUNT[key] += 1


def reset_metrics() -> None:
    """清空计数器（测试用）。"""
    with _LOCK:
        _REQUESTS.clear()
        _DURATION_SUM.clear()
        _DURATION_COUNT.clear()


def render_prometheus() -> str:
    """渲染为 Prometheus 文本暴露格式。"""
    with _LOCK:
        requests = dict(_REQUESTS)
        dsum = dict(_DURATION_SUM)
        dcount = dict(_DURATION_COUNT)

    lines = [
        "# HELP bds_http_requests_total 已处理的 HTTP 请求总数",
        "# TYPE bds_http_requests_total counter",
    ]
    for (method, path, status), n in sorted(requests.items()):
        labels = f'method="{method}",path="{path}",status="{status}"'
        lines.append(f"bds_http_requests_total{{{labels}}} {n}")

    lines += [
        "# HELP bds_http_request_duration_seconds HTTP 请求耗时（秒）",
        "# TYPE bds_http_request_duration_seconds summary",
    ]
    for key in sorted(dsum):
        method, path, status = key
        labels = f'method="{method}",path="{path}",status="{status}"'
        lines.append(
            f"bds_http_request_duration_seconds_sum{{{labels}}} {dsum[key]:.6f}")
        lines.append(
            f"bds_http_request_duration_seconds_count{{{labels}}} {dcount[key]}")

    return "\n".join(lines) + "\n"


class TelemetryMiddleware:
    """纯 ASGI 中间件：统计每个 HTTP 请求的方法、路由模板、状态码与耗时。"""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status = [500]

        async def _send(message):
            if message.get("type") == "http.response.start":
                status[0] = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            route = scope.get("route")
            path = getattr(route, "path", None) or "other"
            record_http(
                scope.get("method", "GET"),
                path,
                status[0],
                time.perf_counter() - start,
            )
