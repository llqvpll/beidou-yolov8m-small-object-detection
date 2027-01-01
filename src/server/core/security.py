"""可选的 API Key 鉴权（默认关闭）。"""
from __future__ import annotations

from fastapi import Header, Request

from ..config import get_settings
from .errors import UnauthorizedError


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if not settings.ENABLE_AUTH:
        return
    if not settings.API_KEY:
        # 配置了开启却没设 key，属于部署错误：拒绝一切写请求，避免“假安全”
        raise UnauthorizedError("服务端未配置 APP_API_KEY，拒绝写操作")
    if x_api_key != settings.API_KEY:
        raise UnauthorizedError()
