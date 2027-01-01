"""依赖注入：把配置 / 单例服务（模型注册表、推理、北斗、任务库）注入路由。"""
from __future__ import annotations

from fastapi import Form

from ..config import Settings, get_settings
from ..services.beidou import BeidouService
from ..services.inference import InferenceService
from ..services.jobs import JobStore
from ..services.metrics import MetricsService
from ..services.model_registry import ModelRegistry
from ..services.track_store import TrackService

_registry: ModelRegistry | None = None
_beidou: BeidouService | None = None
_inference: InferenceService | None = None
_store: JobStore | None = None
_metrics: MetricsService | None = None
_track: TrackService | None = None


def get_settings_dep() -> Settings:
    return get_settings()


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry(get_settings())
        _registry.ensure_ready()
    return _registry


def get_beidou() -> BeidouService:
    global _beidou
    if _beidou is None:
        _beidou = BeidouService(get_settings())
    return _beidou


def get_inference() -> InferenceService:
    global _inference
    if _inference is None:
        _inference = InferenceService(get_registry(), get_beidou(), get_settings())
    return _inference


def get_job_store() -> JobStore:
    global _store
    if _store is None:
        _store = JobStore(get_settings())
        _store.load()
    return _store


def get_metrics() -> MetricsService:
    """训练指标服务（只读解析已加载权重所属 run 的训练产物）。"""
    global _metrics
    if _metrics is None:
        _metrics = MetricsService(get_registry(), get_settings())
    return _metrics


def get_track() -> TrackService:
    """存储卡日志轨迹服务（离线：一次导入，按时刻查询）。"""
    global _track
    if _track is None:
        _track = TrackService(get_settings())
    return _track


def crowd_form_overrides(
    local_enabled: bool | None = Form(None),
    local_cols: int | None = Form(None),
    local_rows: int | None = Form(None),
    auto_gsd: bool | None = Form(None),
    person_width_m: float | None = Form(None),
    min_gsd_boxes: int | None = Form(None),
    gsd_bands: int | None = Form(None),
    gsd_min_per_band: int | None = Form(None),
) -> dict:
    """从表单读取人群密度 / 局部密度可选覆盖项。

    键名与 ``crowd.analyze`` 的关键字参数一一对应；未给出的字段为 ``None``，
    在推理侧被忽略、沿用全局配置，从而实现「按请求微调、不改环境变量」。
    """
    return {
        "local_enabled": local_enabled,
        "local_cols": local_cols,
        "local_rows": local_rows,
        "auto_gsd": auto_gsd,
        "person_width_m": person_width_m,
        "min_gsd_boxes": min_gsd_boxes,
        "gsd_bands": gsd_bands,
        "gsd_min_per_band": gsd_min_per_band,
    }
