"""存储卡日志的导入与查询（离线路线）。"""
from __future__ import annotations

import logging
from pathlib import Path

from ..config import Settings
from .gnss_track import NmeaTrack, epoch_from_utc, utc_from_epoch

log = logging.getLogger("server.track")

# 导入的日志允许的扩展名。不做白名单限制，但给个提示用的常见集合。
_COMMON_SUFFIXES = {".txt", ".log", ".nmea", ".csv", ".dat", ".bin", ".gpx"}


class TrackService:
    """进程内保存一份"当前导入的日志轨迹"。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.track: NmeaTrack | None = None
        self.name: str | None = None
        self.error: str | None = None
        # 抽稀序列缓存。state() 会被前端在导入后立刻调用一次，
        # 而一天 1 Hz 的日志有 8.6 万个点，每次重算内联表纯属浪费。
        # 轨迹对象一换（load/clear）就作废。
        self._scrub: tuple[list[dict], int, list[list[dict]]] | None = None

    # ------------------------------------------------------------ 导入
    def load(self, path: str | Path, name: str | None = None) -> dict:
        """解析日志并返回导入回执（含诊断），不抛异常。"""
        p = Path(path)
        self.name = name or p.name
        try:
            track = NmeaTrack.load(str(p))
        except OSError as exc:
            self.track = None
            self._scrub = None
            self.error = f"读不到日志文件：{exc}"
            log.warning("导入轨迹失败: %s", exc)
            return {
                "ok": False, "name": self.name, "error": self.error,
                "diagnose": None, "summary": None,
            }
        self.track = track
        self._scrub = None
        self.error = None
        diag = track.diagnose()
        log.info("导入轨迹 %s：%d 个定位点，时间戳格式 %s，跳过 %d 行",
                 self.name, track.count, track.stamp_kind, track.skipped_lines)
        return {
            "ok": diag["ok"],
            "name": self.name,
            "error": None,
            "diagnose": diag,
            "summary": track.summary(),
        }

    def clear(self) -> None:
        self.track = None
        self.name = None
        self.error = None
        self._scrub = None

    # ------------------------------------------------------------ 查询
    def state(self) -> dict:
        """当前状态：摘要 + 诊断 + 抽稀折线 + 本地插值序列。界面刷新时一次拿全。"""
        if self.track is None:
            return {
                "loaded": False, "name": None, "error": self.error,
                "summary": None, "diagnose": None, "polyline": [],
                "scrub": [], "scrub_stride": 1, "scrub_sats": [],
            }
        if self._scrub is None:
            self._scrub = self.track.scrub_points()
        points, stride, sats = self._scrub
        return {
            "loaded": True,
            "name": self.name,
            "error": self.error,
            "summary": self.track.summary(),
            "diagnose": self.track.diagnose(),
            "polyline": self.track.polyline(),
            "scrub": points,
            "scrub_stride": stride,
            "scrub_sats": sats,
        }

    def at(self, t_video: float, *, interpolate: bool = True) -> dict | None:
        """按视频时间轴取定位帧。"""
        if self.track is None:
            return None
        return self.track.at_video_time(t_video, interpolate=interpolate)

    def at_log_time(self, t_log: float, *, interpolate: bool = True) -> dict | None:
        if self.track is None:
            return None
        return self.track.at(t_log, interpolate=interpolate)

    # ------------------------------------------------------------ 对齐
    def align(
        self,
        *,
        origin_s: float | None = None,
        delta_s: float | None = None,
        utc: str | None = None,
    ) -> dict:
        """设定视频与日志的对齐方式。三种入参只应给一个。"""
        if self.track is None:
            return {"ok": False, "error": "还没有导入日志。", "summary": None}

        used = None
        if utc:
            epoch = epoch_from_utc(utc)
            if epoch is None:
                return {"ok": False, "error": f"时间格式认不出：{utc}（需要 ISO，如 2026-09-17T04:00:00Z）",
                        "summary": self.track.summary()}
            self.track.align(epoch)
            used = "utc"
        elif origin_s is not None:
            self.track.align(origin_s)
            used = "origin_s"
        elif delta_s is not None:
            self.track.align_by_delta(delta_s)
            used = "delta_s"
        else:
            self.track.align(None)
            used = "reset"

        out = self.track.summary()
        return {"ok": True, "used": used, "summary": out,
                "origin_utc": utc_from_epoch(self.track.origin_s) if self.track.absolute else None}

    # ------------------------------------------------------------ 工具
    @staticmethod
    def known_suffix(name: str | None) -> bool:
        return Path(name or "").suffix.lower() in _COMMON_SUFFIXES
