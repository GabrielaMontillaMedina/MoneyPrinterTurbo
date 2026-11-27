import ast
import os
import re
import threading
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from app.models import const
from app.models.schema import VideoParams
from app.services import webui_task
from app.utils import logging_utils


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _attribute_name(node):
    """把 ``module.function`` 形式的 AST 调用还原为稳定字符串。"""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        names.append(node.id)
    return ".".join(reversed(names))


def _log_record(file_path, message="generation finished"):
    """构造 ``format_log_record`` 需要的最小 loguru 记录。"""
    return {
        "file": SimpleNamespace(name=os.path.basename(file_path), path=file_path),
        "message": message,
    }


def test_submit_generation_returns_while_pipeline_is_still_running():
    """后台流水线未结束时，提交函数必须已经返回，让 Streamlit 完成本次渲染。"""
    task_id = "background-submit-test"
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocking_start(**_kwargs):
        started.set()
        release.wait(timeout=5)
        finished.set()
        return {"videos": ["/tmp/final-1.mp4"]}

    params = VideoParams(video_subject="异步生成测试")
    try:
        with (
            patch.object(webui_task.tm, "start", side_effect=blocking_start),
            patch.object(
                webui_task.config,
                "runtime_config_lock",
                return_value=nullcontext(),
            ),
        ):
            started_at = time.monotonic()
            webui_task.submit_generation(task_id, params, capture_logs=False)
            elapsed = time.monotonic() - started_at

            assert started.wait(timeout=2)
            assert elapsed < 0.5
            assert not finished.is_set()
            task = webui_task.sm.state.get_task(task_id)
            assert task["state"] == const.TASK_STATE_PROCESSING
    finally:
        release.set()
        assert finished.wait(timeout=2)
        webui_task.sm.state.delete_task(task_id)


def test_submit_generation_copies_params_before_starting_worker():
    """页面后续 rerun 或流水线内部修改参数时，不能反向污染当前表单对象。"""
    params = VideoParams(video_subject="参数隔离测试")
    with patch.object(webui_task._task_manager, "add_task") as add_task:
        webui_task.submit_generation("copied-params-test", params, capture_logs=False)

    submitted_params = add_task.call_args.kwargs["params"]
    assert submitted_params == params
    assert submitted_params is not params
    webui_task.sm.state.delete_task("copied-params-test")


def test_scheduling_failure_is_saved_as_terminal_task_state():
    """队列或线程启动失败时不能让任务管理器永久停留在“生成中”。"""
    task_id = "scheduling-failure-test"
    params = VideoParams(video_subject="调度失败测试")
    with patch.object(
        webui_task._task_manager,
        "add_task",
        side_effect=RuntimeError("worker unavailable"),
    ):
        with pytest.raises(RuntimeError, match="worker unavailable"):
            webui_task.submit_generation(task_id, params, capture_logs=False)

    task = webui_task.sm.state.get_task(task_id)
    assert task["state"] == const.TASK_STATE_FAILED
    assert task["failed_stage"] == "scheduling"
    assert task["error"] == "RuntimeError: worker unavailable"
    webui_task.sm.state.delete_task(task_id)


def test_worker_logs_are_available_without_streamlit_session_state():
    """后台日志写入线程安全缓存，页面只需轮询快照即可恢复实时日志。"""
    task_id = "captured-log-test"
    with webui_task._task_logs_lock:
        webui_task._task_logs.pop(task_id, None)

    def logged_start(**_kwargs):
        logger.info("unique background task log")
        return {"videos": ["/tmp/final-1.mp4"]}

    with (
        patch.object(webui_task.tm, "start", side_effect=logged_start),
        patch.object(
            webui_task.config,
            "runtime_config_lock",
            return_value=nullcontext(),
        ),
    ):
        result = webui_task._run_generation(
            task_id,
            VideoParams(video_subject="日志测试"),
            capture_logs=True,
        )

    assert result == {"videos": ["/tmp/final-1.mp4"]}
    records = webui_task.get_task_logs(task_id)
    assert len(records) == 1
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO \| "
        r'"\./test/services/test_webui_task\.py:\d+": logged_start '
        r"- unique background task log",
        records[0],
    )


def test_bound_helper_thread_logs_reach_the_task_log():
    """
    并行下载、片段编码和 ffmpeg 心跳都在任务启动的辅助线程里写日志。只按工作
    线程 ID 过滤时这些记录会被丢弃，WebUI 在耗时最长的阶段反而没有任何输出。
    经 bind_log_scope 绑定的辅助线程必须计入所属任务，未绑定的线程仍然排除，
    否则同时运行的 API 任务日志会混进来。
    """
    task_id = "helper-thread-log-test"
    with webui_task._task_logs_lock:
        webui_task._task_logs.pop(task_id, None)

    def logged_start(**_kwargs):
        bound = threading.Thread(
            target=logging_utils.bind_log_scope(
                lambda: logger.info("bound helper thread log")
            )
        )
        unrelated = threading.Thread(
            target=lambda: logger.info("unrelated thread log")
        )
        for thread in (bound, unrelated):
            thread.start()
        for thread in (bound, unrelated):
            thread.join()
        return {"videos": []}

    with (
        patch.object(webui_task.tm, "start", side_effect=logged_start),
        patch.object(
            webui_task.config,
            "runtime_config_lock",
            return_value=nullcontext(),
        ),
    ):
        webui_task._run_generation(
            task_id,
            VideoParams(video_subject="辅助线程日志"),
            capture_logs=True,
        )

    messages = "\n".join(webui_task.get_task_logs(task_id))
    assert "bound helper thread log" in messages
    assert "unrelated thread log" not in messages


def test_bind_log_scope_follows_nested_helpers_and_is_released():
    """
    辅助线程再启动的线程（例如并行片段里的心跳）也要归属最初的任务线程。
    线程结束后必须解除绑定：线程 ID 会被系统复用，残留的映射会把之后无关
    线程的日志错误地算进旧任务。
    """
    root_thread_id = threading.get_ident()
    seen = {}

    def inner():
        seen["inner_scope"] = logging_utils.log_scope_thread_id()

    def outer():
        seen["outer_thread_id"] = threading.get_ident()
        seen["outer_scope"] = logging_utils.log_scope_thread_id()
        nested = threading.Thread(target=logging_utils.bind_log_scope(inner))
        nested.start()
        nested.join()

    helper = threading.Thread(target=logging_utils.bind_log_scope(outer))
    helper.start()
    helper.join()

    assert seen["outer_scope"] == root_thread_id
    assert seen["inner_scope"] == root_thread_id
    assert (
        logging_utils.log_scope_thread_id(seen["outer_thread_id"])
        == seen["outer_thread_id"]
    )
    assert logging_utils.log_scope_thread_id() == root_thread_id


def test_bind_log_scope_runs_inline_calls_without_rebinding():
    """同一线程内直接调用包装后的函数时保持原样返回值，不改动作用域。"""
    bound = logging_utils.bind_log_scope(lambda value: value * 2)

    assert bound(21) == 42
    assert logging_utils.log_scope_thread_id() == threading.get_ident()


def test_log_paths_stay_posix_style_on_every_platform():
    """
    调用位置必须始终显示为 ``./app/services/task.py``。

    Windows 的 ``os.path.relpath`` 返回反斜杠分隔的路径，直接拼接会输出
    ``./app\\services\\task.py``，同一份日志在不同系统上格式不一致，也无法
    和上面按正斜杠断言的后台日志回归测试对齐。
    """
    record = _log_record(
        os.path.join(logging_utils.PROJECT_ROOT, "app", "services", "task.py")
    )

    logging_utils.format_log_record(record)

    assert record["file"].path == "./app/services/task.py"


def test_log_messages_shorten_only_the_complete_project_root():
    """
    同级目录（如 ``<root>-backup``、``<root>2``）只是与项目根路径前缀相同，
    不能被改写成 ``.-backup`` 这类错误路径；项目内路径仍应缩短。
    """
    root = logging_utils.PROJECT_ROOT
    record = _log_record(
        os.path.join(root, "app", "services", "task.py"),
        message=(
            f"saved {root}{os.sep}storage{os.sep}a.mp4, "
            f"backup {root}-backup{os.sep}final.mp4, copy {root}2{os.sep}b.mp4, "
            f"root {root}"
        ),
    )

    logging_utils.format_log_record(record)

    assert record["message"] == (
        f"saved .{os.sep}storage{os.sep}a.mp4, "
        f"backup {root}-backup{os.sep}final.mp4, copy {root}2{os.sep}b.mp4, "
        "root ."
    )


def test_log_paths_on_another_mount_do_not_discard_the_record():
    """
    映射盘或 ``subst`` 盘启动时不能让整条日志消失。

    这种部署下调用栈里的路径仍在 ``X:``，而 ``PROJECT_ROOT`` 已被 realpath
    解析回 ``C:``，``os.path.relpath`` 会抛出 ``ValueError``。loguru 捕获
    格式化异常后会丢弃记录，终端和 WebUI 日志面板会同时变空。
    """
    absolute_path = os.path.join(
        logging_utils.PROJECT_ROOT, "app", "services", "task.py"
    )
    record = _log_record(absolute_path)

    with patch.object(
        logging_utils.os.path,
        "relpath",
        side_effect=ValueError("path is on mount 'X:', start on mount 'C:'"),
    ):
        log_format = logging_utils.format_log_record(record)

    assert log_format == logging_utils.LOG_RECORD_FORMAT
    assert record["file"].path == absolute_path


def test_log_paths_outside_the_project_keep_the_absolute_path():
    """项目目录之外的文件保持绝对路径，避免输出 ``./../..`` 这类回溯路径。"""
    outside_path = os.path.join(
        os.path.dirname(logging_utils.PROJECT_ROOT), "site-packages", "worker.py"
    )
    record = _log_record(outside_path)

    logging_utils.format_log_record(record)

    assert record["file"].path == outside_path


def test_terminal_logger_reload_preserves_task_log_handler():
    """热重载只能替换终端 handler，不能清空后台任务的日志 sink。"""
    previous_handler_id = logging_utils._terminal_handler_id
    try:
        with (
            patch.object(logging_utils.logger, "remove") as remove,
            patch.object(logging_utils.logger, "add", return_value=456) as add,
        ):
            logging_utils._terminal_handler_id = 123
            handler_id = logging_utils.configure_terminal_logger(
                sink=object(),
                level="DEBUG",
                colorize=True,
            )

        assert handler_id == 456
        remove.assert_called_once_with(123)
        add.assert_called_once()
        assert logging_utils._terminal_handler_id == 456
    finally:
        logging_utils._terminal_handler_id = previous_handler_id


def test_worker_wrapper_failure_is_saved_instead_of_leaving_processing_state():
    """日志或配置包装层异常也必须转换成可查询的失败终态。"""
    task_id = "worker-wrapper-failure-test"
    with (
        patch.object(webui_task.tm, "start", side_effect=RuntimeError("lock failed")),
        patch.object(
            webui_task.config,
            "runtime_config_lock",
            return_value=nullcontext(),
        ),
    ):
        result = webui_task._run_generation(
            task_id,
            VideoParams(video_subject="工作线程失败测试"),
            capture_logs=False,
        )

    assert result["state"] == const.TASK_STATE_FAILED
    assert result["failed_stage"] == "webui_worker"
    task = webui_task.sm.state.get_task(task_id)
    assert task["state"] == const.TASK_STATE_FAILED
    assert task["error"] == "RuntimeError: lock failed"
    webui_task.sm.state.delete_task(task_id)
