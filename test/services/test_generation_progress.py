"""验证长任务可观测性、跨线程隔离和重复提交的真实调度边界。"""

import threading
import time
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from app.config import config
from app.controllers.manager.memory_manager import InMemoryTaskManager
from app.models import const
from app.models.schema import VideoParams
from app.services import generation_progress as progress
from app.services import state as sm
from app.services import webui_task
from app.utils import utils


@pytest.fixture
def isolated_jobs(monkeypatch):
    store = sm.MemoryState()
    monkeypatch.setattr(sm, "state", store)
    monkeypatch.setattr(webui_task, "_active_submissions", {})
    monkeypatch.setattr(webui_task, "_task_manager", InMemoryTaskManager(1, 10))
    return store


def test_simultaneous_identical_submissions_start_only_one_real_worker(isolated_jobs, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def generate(task_id, **kwargs):
        calls.append(task_id)
        entered.set()
        assert release.wait(10)
        isolated_jobs.update_task(task_id, state=const.TASK_STATE_COMPLETE, progress=100)

    monkeypatch.setattr(webui_task.tm, "start", generate)
    params = VideoParams(video_subject="same content")
    try:
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(
                lambda task_id: webui_task.submit_generation(task_id, params, capture_logs=False),
                ["first-click", "second-click"],
            ))
        assert entered.wait(5)
        assert results[0] == results[1]
        assert calls == [results[0]]
        assert webui_task._task_manager.queue_size() == 0
        assert webui_task.is_generation_active(results[0])
    finally:
        release.set()
        deadline = time.monotonic() + 5
        while webui_task._active_submissions and time.monotonic() < deadline:
            time.sleep(0.01)
    assert not webui_task._active_submissions
    # 完成之后同样的内容可以有意重新生成，不会永久去重。
    assert webui_task.submit_generation("intentional-new-job", params, capture_logs=False) == "intentional-new-job"


def test_failed_submission_releases_duplicate_reservation(isolated_jobs):
    params = VideoParams(video_subject="test")
    with patch.object(webui_task._task_manager, "add_task", side_effect=RuntimeError("queue unavailable")):
        with pytest.raises(RuntimeError):
            webui_task.submit_generation("failed-submit", params)
    assert not webui_task._active_submissions
    assert isolated_jobs.get_task("failed-submit")["state"] == const.TASK_STATE_FAILED


def test_changed_generation_settings_are_not_deduplicated(isolated_jobs):
    params = VideoParams(video_subject="test")
    with patch.object(webui_task._task_manager, "add_task") as enqueue:
        first = webui_task.submit_generation("first", params)
        second = webui_task.submit_generation("duplicate", params)
        with patch.dict(config.app, {"llm_provider": "different-provider"}):
            third = webui_task.submit_generation("changed", params)
    assert first == second == "first"
    assert third == "changed"
    assert enqueue.call_count == 2


def test_preview_staging_paths_do_not_bypass_duplicate_guard(isolated_jobs):
    preview = {"script":"same script", "voice_name":"test-voice", "duration":3,
               "voice_rate":1, "voice_volume":1, "audio_file":"/tasks/first/audio.mp3",
               "audio_digest":"a" * 64}
    params = VideoParams(video_subject="same content")
    with patch.object(webui_task._task_manager, "add_task") as enqueue:
        first = webui_task.submit_generation("first", params, voice_preview=preview)
        second = webui_task.submit_generation("second", params,
            voice_preview=dict(preview, audio_file="/tasks/second/audio.mp3"))
        third = webui_task.submit_generation("different-audio", params,
            voice_preview=dict(preview, duration=4))
    assert first == second
    assert third == "different-audio"
    assert enqueue.call_count == 2


@pytest.mark.parametrize("with_digest", [True, False])
def test_different_preview_audio_is_not_merged_even_with_matching_metadata(isolated_jobs, tmp_path, with_digest):
    """相同时长与文案不代表相同音频；用两个真实 MP3 复现错误合并。"""
    import hashlib
    import subprocess

    previews = []
    for frequency in (440, 880):
        audio = tmp_path / f"voice-{frequency}.mp3"
        subprocess.run([utils.get_ffmpeg_binary(), "-y", "-v", "error", "-f", "lavfi",
            "-i", f"sine=frequency={frequency}:duration=1", str(audio)], check=True)
        previews.append({"script":"same script", "voice_name":"test-voice", "duration":1,
            "voice_rate":1, "voice_volume":1, "audio_file":str(audio),
            "audio_digest":hashlib.sha256(audio.read_bytes()).hexdigest()})
    assert previews[0]["audio_digest"] != previews[1]["audio_digest"]
    if not with_digest:
        for preview in previews:
            preview.pop("audio_digest")
    params = VideoParams(video_subject="same content")
    with patch.object(webui_task._task_manager, "add_task") as enqueue:
        first = webui_task.submit_generation("first-audio", params, voice_preview=previews[0])
        second = webui_task.submit_generation("second-audio", params, voice_preview=previews[1])
    assert first != second
    assert enqueue.call_count == 2


def test_parallel_real_downloads_publish_activity_from_worker_threads(isolated_jobs, monkeypatch, tmp_path):
    """并发素材下载要携带任务上下文，验证真实 HTTP 下载和 FFmpeg 校验。"""
    import subprocess
    from app.models.schema import MaterialInfo
    from app.services import material

    source = tmp_path / "source.mp4"
    subprocess.run([utils.get_ffmpeg_binary(), "-y", "-v", "error", "-f", "lavfi",
        "-i", "color=c=blue:s=160x90:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    payload = source.read_bytes()
    activities = []
    publish = isolated_jobs.patch_task

    def record(task_id, **fields):
        activities.append((task_id, dict(fields["generation_activity"])))
        return publish(task_id, **fields)

    monkeypatch.setattr(isolated_jobs, "patch_task", record)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    isolated_jobs.update_task("parallel")
    try:
        with patch.dict(config.app, {"material_concurrency":2}):
            with progress.task_scope("parallel"):
                progress.stage("materials")
                result = material._download_materials_in_parallel(
                    [("",MaterialInfo(url=f"{base}/a.mp4")),("",MaterialInfo(url=f"{base}/b.mp4"))],
                    str(tmp_path/"downloads"),
                )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    assert len(result) == 2
    assert any(a["phase"] == "downloading" for _, a in activities)
    assert any(a["phase"] == "verifying" for _, a in activities)
    assert {task_id for task_id, _ in activities} == {"parallel"}


def test_first_status_read_failure_still_registers_automatic_refresh():
    """真实 Streamlit 运行时必须在首次状态读取失败后仍登记定时 Fragment。"""
    from pathlib import Path

    entry = Path(__file__).resolve().parents[2]/"webui"/"Main.py"
    script = f'''
import ast
from pathlib import Path
from types import SimpleNamespace
import streamlit as st
from loguru import logger
from app.models import const
from streamlit.runtime.scriptrunner import get_script_run_ctx
def unavailable(_task_id):
    raise OSError("state store temporarily unavailable")
sm = SimpleNamespace(state=SimpleNamespace(get_task=unavailable))
webui_task = SimpleNamespace(TASK_LOG_REFRESH_INTERVAL_SECONDS=.5, is_generation_active=lambda _id: True)
tr = lambda key: key
_current_generation_task_id = lambda: "recovering"
_normalize_task_state = lambda value: value
_remove_active_generation_task = lambda _id: None
_render_generation_task_snapshot = lambda *_args: st.info("running")
nodes = [n for n in ast.parse(Path({str(entry)!r}).read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name in {{"_render_current_generation_task", "_render_running_generation_task"}}]
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), {str(entry)!r}, "exec"))
_render_current_generation_task()
st.session_state["refresh_fragment_count"] = len(get_script_run_ctx().fragment_storage._fragments)
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert app.session_state["refresh_fragment_count"] == 1


def test_persisted_processing_job_can_be_untracked_after_service_restart(isolated_jobs, tmp_path, monkeypatch):
    """持久状态还在、当前服务已没有执行线程时，不能永远锁住生成按钮。"""
    from pathlib import Path

    monkeypatch.setattr(utils, "task_dir", lambda *_a, **_k: str(tmp_path))
    job = str(uuid4())
    isolated_jobs.update_task(job, generation_submitted_at=time.time()-600,
        generation_activity={"phase":"generating", "remote_id":"existing-paid-task"})
    assert not webui_task.is_generation_active(job)
    entry = Path(__file__).resolve().parents[2]/"webui"/"Main.py"
    with patch.object(config, "try_save_config", return_value=True):
        app = AppTest.from_file(str(entry), default_timeout=60)
        app.query_params["generation_task"] = job
        app.run()
        assert not app.exception
        assert app.button(key="generate_video_button").disabled
        app.button(key=f"stop_tracking_generation_{job}").click().run()
        assert not app.exception
        assert not app.button(key="generate_video_button").disabled
        assert not app.session_state["current_generation_task_id"]
        assert "generation_task" not in app.query_params
    assert isolated_jobs.get_task(job)["state"] == const.TASK_STATE_PROCESSING
    assert isolated_jobs.get_task(job)["generation_activity"]["remote_id"] == "existing-paid-task"
