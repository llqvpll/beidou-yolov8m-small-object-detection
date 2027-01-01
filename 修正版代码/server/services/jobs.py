"""视频任务管理：内存 + JSON 持久化的任务库，及异步处理协程。"""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import Settings
from ..schemas.video import JobStatus, VideoJob
from .inference import InferenceService

log = logging.getLogger("server.jobs")


class JobStore:
    def __init__(self, settings: Settings) -> None:
        self.dir = settings.OUTPUT_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path = self.dir / "jobs.json"
        self._jobs: dict[str, VideoJob] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._max_items = int(getattr(settings, "JOB_MAX_ITEMS", 200))
        self._ttl_hours = int(getattr(settings, "JOB_TTL_HOURS", 72))
        self._prune_output = bool(getattr(settings, "JOB_PRUNE_OUTPUT", False))
        # 同时处理的视频任务上限；超出的任务保持 queued 等待，不抢占 GPU/CPU。
        self._sem = asyncio.Semaphore(
            max(1, int(getattr(settings, "VIDEO_MAX_CONCURRENT", 1))))

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._sem

    def load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            for j in data:
                self._jobs[j["job_id"]] = VideoJob(**j)
            # 启动即修剪内存中的过期/超量记录（不写盘，留待下次 create/update 落盘）
            self._prune()
        except Exception as e:  # noqa: BLE001
            log.warning("任务库加载失败（忽略）：%s", e)

    def _persist(self) -> None:
        # 先淘汰过期/超量的已结束任务，保持 jobs.json 有界，避免全量重写越来越大。
        self._prune()
        try:
            payload = json.dumps([j.model_dump() for j in self._jobs.values()], default=str)
            # 原子写：先写临时文件再替换，避免进程中途崩溃把任务库写成半个 JSON。
            tmp = self._path.with_name(self._path.name + ".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(self._path)
        except Exception as e:  # noqa: BLE001
            log.warning("任务库持久化失败：%s", e)

    def _prune(self) -> int:
        """淘汰过期 / 超量的已结束任务（进行中 / 排队中的任务永不淘汰）。返回删除条数。"""
        finished = [j for j in self._jobs.values()
                    if j.status in (JobStatus.completed, JobStatus.failed)]
        removed: list[VideoJob] = []

        if self._ttl_hours > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=self._ttl_hours)
            for j in finished:
                ts = j.updated_at or j.created_at
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts <= cutoff:
                    removed.append(j)

        if self._max_items > 0:
            over = len(self._jobs) - len(removed) - self._max_items
            if over > 0:
                removed_ids = {j.job_id for j in removed}
                rest = sorted((j for j in finished if j.job_id not in removed_ids),
                              key=lambda j: j.created_at)
                removed.extend(rest[:over])

        for j in removed:
            self._jobs.pop(j.job_id, None)
            self._tasks.pop(j.job_id, None)
            if self._prune_output:
                shutil.rmtree(self.dir / j.job_id, ignore_errors=True)
        return len(removed)

    def create(self, job_id: str, params: dict) -> VideoJob:
        now = datetime.now(timezone.utc)
        job = VideoJob(
            job_id=job_id, status=JobStatus.queued, created_at=now, updated_at=now,
            params=params, progress={"done": 0, "total": 0}, result={}, error=None,
        )
        self._jobs[job_id] = job
        self._persist()
        return job

    def get(self, job_id: str) -> VideoJob | None:
        return self._jobs.get(job_id)

    def update(self, job_id: str, **fields) -> VideoJob | None:
        job = self._jobs.get(job_id)
        if not job:
            return None
        for k, v in fields.items():
            setattr(job, k, v)
        job.updated_at = datetime.now(timezone.utc)
        self._persist()
        return job

    def list(self, limit: int = 20) -> list[VideoJob]:
        items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return items[:limit]

    def register_task(self, job_id: str, task: asyncio.Task) -> None:
        self._tasks[job_id] = task

    def unregister_task(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)


async def run_video_job(
    job_id: str,
    input_path: str,
    params: dict,
    inference: InferenceService,
    store: JobStore,
) -> None:
    """后台协程：跑视频推理并更新任务状态。

    并发上限由 ``store.semaphore`` 控制：拿不到槽位的任务保持 ``queued``，
    拿到后才置 ``processing``，避免多任务同时抢 GPU/CPU。
    """
    try:
        async with store.semaphore:
            store.update(job_id, status=JobStatus.processing)

            last = {"t": 0.0, "done": -1}

            def progress(done: int, total: int = 0) -> None:
                # 总帧数由推理侧从视频容器读出（比路由层的预估更准）。
                # 逐帧写 jobs.json 会造成大量磁盘 IO，这里限到约 2 次/秒；
                # 首帧与最后一帧始终写入。
                now = time.monotonic()
                total_n = total or params.get("frames") or 0
                if done != total_n and now - last["t"] < 0.5:
                    return
                last["t"] = now
                store.update(job_id, progress={"done": done, "total": total_n})

            out = await asyncio.to_thread(
                inference.predict_video,
                input_path,
                store.dir / job_id,
                conf=params.get("conf", 0.25),
                iou=params.get("iou", 0.45),
                imgsz=params.get("imgsz", 640),
                max_det=params.get("max_det", 300),
                progress_cb=progress,
                area_m2=params.get("area_m2"),
                meters_per_px=params.get("meters_per_px"),
                slice_=params.get("slice", False),
                crowd_overrides=params.get("crowd"),
            )
            video_url = None
            if out["output"]:
                fname = Path(out["output"]).name
                video_url = f"/api/v1/files/{job_id}/{fname}"
            store.update(
                job_id,
                status=JobStatus.completed,
                progress={"done": out["stats"]["frames"], "total": out["stats"]["frames"]},
                result={
                    "video_url": video_url,
                    "stats": out["stats"],
                    "codec": out.get("codec"),
                    "container": out.get("container"),
                },
            )
            log.info("视频任务完成 %s：%s 帧 / %s 目标 / %s",
                     job_id, out["stats"]["frames"], out["stats"]["total"], out.get("codec"))
    except Exception as e:  # noqa: BLE001
        log.exception("视频任务失败 %s", job_id)
        store.update(job_id, status=JobStatus.failed, error=str(e))
    finally:
        store.unregister_task(job_id)
