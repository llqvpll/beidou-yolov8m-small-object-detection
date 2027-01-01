"""视频任务库与任务协程测试。"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 修正版代码/
sys.path.insert(0, str(ROOT))

from server.config import Settings
from server.schemas.video import JobStatus, VideoJob
from server.services.jobs import JobStore, run_video_job


def _store(tmp_path, **kw):
    return JobStore(Settings(OUTPUT_DIR=tmp_path, **kw))


def test_persist_is_atomic_and_leaves_no_tmp(tmp_path):
    """落盘必须原子替换：写完不留临时文件，且 jobs.json 始终可解析。"""
    store = _store(tmp_path)
    store.create("a", {"conf": 0.25})

    assert (tmp_path / "jobs.json").exists()
    assert not list(tmp_path.glob("jobs.json.tmp")), "临时文件未清理"
    data = json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))
    assert [j["job_id"] for j in data] == ["a"]


def test_prune_drops_finished_over_max_items(tmp_path):
    """已结束任务超出配额时按创建时间淘汰最旧的，任务库保持有界。"""
    store = _store(tmp_path, JOB_MAX_ITEMS=3)
    for i in range(5):
        store.create(f"j{i}", {})
        store.update(f"j{i}", status=JobStatus.completed)

    assert len(store._jobs) == 3
    assert set(store._jobs) == {"j2", "j3", "j4"}


def test_prune_keeps_active_jobs(tmp_path):
    """排队中 / 进行中的任务永不淘汰，只压缩已结束的部分。"""
    store = _store(tmp_path, JOB_MAX_ITEMS=2)
    store.create("active", {})
    store.update("active", status=JobStatus.processing)
    for i in range(4):
        store.create(f"done{i}", {})
        store.update(f"done{i}", status=JobStatus.completed)

    assert "active" in store._jobs
    assert store._jobs["active"].status == JobStatus.processing
    assert len(store._jobs) <= 3  # 1 个活跃 + 至多 2 个已结束


def test_prune_drops_expired_by_ttl(tmp_path):
    """超过保留时长的已结束任务在下次写入时被淘汰。"""
    store = _store(tmp_path, JOB_TTL_HOURS=1)
    old = VideoJob(
        job_id="old", status=JobStatus.completed,
        created_at=datetime.now(timezone.utc) - timedelta(hours=5),
        updated_at=datetime.now(timezone.utc) - timedelta(hours=5),
        params={}, progress={"done": 1, "total": 1}, result={}, error=None,
    )
    store._jobs["old"] = old
    store.create("fresh", {})  # 触发 prune + 落盘

    assert "old" not in store._jobs
    assert "fresh" in store._jobs


def test_prune_output_removes_dir_when_enabled(tmp_path):
    """开启 JOB_PRUNE_OUTPUT 时，淘汰任务会连带删除其输出目录。"""
    store = _store(tmp_path, JOB_MAX_ITEMS=1, JOB_PRUNE_OUTPUT=True)
    store.create("j0", {})
    store.update("j0", status=JobStatus.completed)
    out_dir = tmp_path / "j0"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "result.mp4").write_bytes(b"x")

    store.create("j1", {})
    store.update("j1", status=JobStatus.completed)

    assert "j0" not in store._jobs
    assert not out_dir.exists()


def test_prune_keeps_output_dir_by_default(tmp_path):
    """默认不删结果文件：任务记录被淘汰后，输出目录仍保留。"""
    store = _store(tmp_path, JOB_MAX_ITEMS=1)
    store.create("j0", {})
    store.update("j0", status=JobStatus.completed)
    out_dir = tmp_path / "j0"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "result.mp4").write_bytes(b"x")

    store.create("j1", {})
    store.update("j1", status=JobStatus.completed)

    assert "j0" not in store._jobs
    assert out_dir.exists()


def test_run_video_job_passes_slice_and_crowd(tmp_path):
    """视频任务的 slice 与人群密度覆盖项必须真正透传给推理层。

    回归：此前 slice 被存进 params 却没有传给 predict_video，视频切片开关等于失效。
    """
    store = _store(tmp_path)

    class _FakeInference:
        def __init__(self) -> None:
            self.kwargs = None

        def predict_video(self, input_path, output_dir, **kw):
            self.kwargs = kw
            return {
                "output": None,
                "stats": {"frames": 2, "total": 3},
                "codec": "avc1",
                "container": ".mp4",
            }

    fake = _FakeInference()
    params = {"conf": 0.3, "slice": True, "crowd": {"local_cols": 8}}
    store.create("job1", params)
    asyncio.run(run_video_job("job1", "in.mp4", params, fake, store))

    assert fake.kwargs is not None, "predict_video 未被调用"
    assert fake.kwargs["slice_"] is True
    assert fake.kwargs["crowd_overrides"] == {"local_cols": 8}
    assert store.get("job1").status == JobStatus.completed


def test_run_video_job_defaults_slice_false(tmp_path):
    """未请求切片时必须显式传 False，而不是漏传。"""
    store = _store(tmp_path)

    class _FakeInference:
        def __init__(self) -> None:
            self.kwargs = None

        def predict_video(self, input_path, output_dir, **kw):
            self.kwargs = kw
            return {
                "output": None,
                "stats": {"frames": 1, "total": 0},
                "codec": "avc1",
                "container": ".mp4",
            }

    fake = _FakeInference()
    params = {"conf": 0.25}
    store.create("job2", params)
    asyncio.run(run_video_job("job2", "in.mp4", params, fake, store))

    assert fake.kwargs["slice_"] is False
    assert fake.kwargs["crowd_overrides"] is None


def _make_concurrency_probe():
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _Fake:
        def predict_video(self, input_path, output_dir, **kw):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.12)
            with lock:
                state["active"] -= 1
            return {
                "output": None,
                "stats": {"frames": 1, "total": 0},
                "codec": "avc1",
                "container": ".mp4",
            }

    return _Fake, state


def test_video_jobs_respect_concurrency_limit(tmp_path):
    """同时只允许 VIDEO_MAX_CONCURRENT 个视频任务进入处理，其余保持排队。"""
    store = _store(tmp_path, VIDEO_MAX_CONCURRENT=1)
    fake_cls, state = _make_concurrency_probe()

    async def _run():
        store.create("a", {})
        store.create("b", {})
        await asyncio.gather(
            run_video_job("a", "in.mp4", {}, fake_cls(), store),
            run_video_job("b", "in.mp4", {}, fake_cls(), store),
        )

    asyncio.run(_run())
    assert state["peak"] == 1, f"并发数超过上限：{state['peak']}"
    assert store.get("a").status == JobStatus.completed
    assert store.get("b").status == JobStatus.completed


def test_video_jobs_overlap_when_limit_allows(tmp_path):
    """上限为 2 时两个任务可以真正重叠执行（验证信号量未误串行化）。"""
    store = _store(tmp_path, VIDEO_MAX_CONCURRENT=2)
    fake_cls, state = _make_concurrency_probe()

    async def _run():
        store.create("a", {})
        store.create("b", {})
        await asyncio.gather(
            run_video_job("a", "in.mp4", {}, fake_cls(), store),
            run_video_job("b", "in.mp4", {}, fake_cls(), store),
        )

    asyncio.run(_run())
    assert state["peak"] == 2
    assert store.get("a").status == JobStatus.completed
    assert store.get("b").status == JobStatus.completed


def test_queued_job_stays_queued_while_waiting(tmp_path):
    """拿不到槽位的任务在等待期间必须仍是 queued，不能提前显示 processing。"""
    store = _store(tmp_path, VIDEO_MAX_CONCURRENT=1)
    gate = threading.Event()

    class _SlowFake:
        def predict_video(self, input_path, output_dir, **kw):
            gate.wait(timeout=2.0)
            return {
                "output": None,
                "stats": {"frames": 1, "total": 0},
                "codec": "avc1",
                "container": ".mp4",
            }

    async def _run():
        store.create("a", {})
        store.create("b", {})
        task_a = asyncio.create_task(run_video_job("a", "in.mp4", {}, _SlowFake(), store))
        await asyncio.sleep(0.05)
        task_b = asyncio.create_task(run_video_job("b", "in.mp4", {}, _SlowFake(), store))
        await asyncio.sleep(0.05)
        # a 占着唯一的槽位在跑，b 必须还在排队
        assert store.get("a").status == JobStatus.processing
        assert store.get("b").status == JobStatus.queued
        gate.set()
        await asyncio.gather(task_a, task_b)

    asyncio.run(_run())
    assert store.get("a").status == JobStatus.completed
    assert store.get("b").status == JobStatus.completed
