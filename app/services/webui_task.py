import copy
import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

from loguru import logger

from app.config import config
from app.controllers.manager.memory_manager import InMemoryTaskManager
from app.models import const
from app.models.schema import VideoParams
from app.services import cancellation, exporter
from app.services import state as sm
from app.services import task as tm
from app.utils.logging_utils import (
    format_log_record,
    log_scope_thread_id,
    runtime_log_filter,
)


# WebUI 的配置保存在进程级全局字典中。并发数固定为 1，保证同一条视频从头到尾
# 使用同一套 Provider 与语音配置。
_task_manager = InMemoryTaskManager(
    max_concurrent_tasks=1,
    max_queued_tasks=max(1, int(config.app.get("max_queued_tasks", 100))),
)
_task_logs: dict[str, deque[str]] = {}
_task_logs_lock = threading.RLock()
_MAX_LOG_TASKS = 20
_MAX_LOG_RECORDS_PER_TASK = 1000
_submission_lock = threading.RLock()
_active_submissions: dict[str, str] = {}


def is_busy() -> bool:
    """True mientras haya un video en cola o generándose."""
    with _submission_lock:
        return bool(_active_submissions)


def _submission_signature(params, preview):
    # 仅保留摘要。相同内容在完成后允许再次生成；只合并仍在排队或执行的重复提交。
    payload = {
        "params": params.model_dump(mode="json", warnings=False),
        "settings": config.snapshot_config_with_pending(config.app),
        "voice_preview": {
            key: preview[key]
            for key in ("script", "voice_name", "voice_rate", "voice_volume", "duration", "params", "audio_digest")
            if key in preview
        } if preview else None,
    }
    if preview and not preview.get("audio_digest"):
        payload["voice_preview"]["audio_file"] = preview.get("audio_file")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


def _append_task_log(task_id: str, message: str) -> None:
    """按任务保存有限数量的日志，供 Streamlit Fragment 安全轮询。"""
    with _task_logs_lock:
        records = _task_logs.get(task_id)
        if records is None:
            if len(_task_logs) >= _MAX_LOG_TASKS:
                oldest_task_id = next(iter(_task_logs))
                _task_logs.pop(oldest_task_id, None)
            records = deque(maxlen=_MAX_LOG_RECORDS_PER_TASK)
            _task_logs[task_id] = records
        records.append(message.rstrip())


def get_task_logs(task_id: str) -> list[str]:
    """返回日志快照，避免页面渲染期间持有后台线程使用的锁。"""
    with _task_logs_lock:
        return list(_task_logs.get(task_id, ()))


def split_for_terms(script: str, words_per_chunk: int = 220) -> list[str]:
    """Divide el guion en tramos (por párrafos) para pedir referencias en orden narrativo."""
    paragraphs = [p.strip() for p in (script or "").split("\n") if p.strip()]
    chunks, current = [], []
    for paragraph in paragraphs:
        current.append(paragraph)
        if sum(len(p.split()) for p in current) >= words_per_chunk:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


CANCELLED_STAGE = "cancelled"


def cancel_generation(task_id: str) -> None:
    """Pide cancelar un video en cola o en marcha. Vuelve al momento; el trabajo se detiene enseguida."""
    cancellation.request(task_id)
    task = sm.state.get_task(task_id) or {}
    activity = dict(task.get("generation_activity") or {})
    activity.update(phase="cancelling", updated_at=time.time())
    sm.state.update_task(task_id, generation_activity=activity)
    # Las codificaciones largas de ffmpeg no pasan por puntos de control: se detienen aparte.
    threading.Thread(target=cancellation.kill_ffmpeg_children, name="cancel-ffmpeg", daemon=True).start()


def _finish_cancelled(task_id: str) -> dict:
    """Deja el trabajo como cancelado y borra sus archivos temporales (clips a medio montar)."""
    task_directory = None
    try:
        from app.utils import utils

        task_directory = utils.task_dir(task_id)
        for name in os.listdir(task_directory):
            if name.startswith(("temp-clip-", ".ffmpeg-concat-", "ffmpeg-concat-", ".final-")) or (
                    name.startswith("combined-") and name.endswith(".mp4")):
                try:
                    os.remove(os.path.join(task_directory, name))
                except OSError:
                    pass
    except OSError:
        pass
    result = {"task_id": task_id, "state": const.TASK_STATE_FAILED, "failed_stage": CANCELLED_STAGE,
              "error": "Cancelado por ti"}
    sm.state.update_task(task_id, state=const.TASK_STATE_FAILED, failed_stage=CANCELLED_STAGE,
                         error="Cancelado por ti", error_key=None,
                         generation_activity={"phase": "cancelled", "updated_at": time.time()})
    cancellation.clear(task_id)
    logger.info(f"video cancelled: task_id={task_id}")
    return result


def _publish(task_id: str, phase: str, progress: float, detail: str = "") -> None:
    now = time.time()
    sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=progress,
                         generation_activity={"phase": phase, "detail": detail, "updated_at": now,
                                              "started_at": now})


def _terms_by_chunk(task_id: str, params: VideoParams) -> list[str]:
    """Referencias visuales tramo a tramo (guiones largos), con progreso visible."""
    from app.services import llm

    chunks = split_for_terms(params.video_script)
    total = max(len(chunks), 1)
    # En la nube (Groq) varios tramos a la vez; Ollama local, de uno en uno (una sola GPU).
    workers = 3 if str(config.app.get("llm_provider", "")).lower() == "groq" else 1
    results: list[list[str]] = [[] for _ in chunks]
    done = 0
    _publish(task_id, "terms", 1, f"tramo 0 de {len(chunks)}")

    def work(index: int) -> list[str]:
        if cancellation.is_cancelled(task_id):
            return []
        try:
            return llm.generate_terms_resilient(params.video_subject, chunks[index], amount=3,
                                                match_script_order=True)
        except Exception as exc:  # un tramo sin referencias no detiene el video
            logger.warning(f"no se pudieron sacar referencias del tramo {index + 1}: {exc}")
            return []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, i): i for i in range(len(chunks))}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            done += 1
            cancellation.check(task_id)
            _publish(task_id, "terms", 1 + 4 * done / total, f"tramo {done} de {len(chunks)}")
    terms = [t for group in results for t in group]          # mantiene el orden del guion
    unique = list(dict.fromkeys(t.strip() for t in terms if t and t.strip()))
    sm.state.update_task(task_id, chunk_terms=unique)
    return unique


def _run_generation(
    task_id: str,
    params: VideoParams,
    capture_logs: bool,
    voice_preview: dict | None = None,
    chunked_terms: bool = False,
    export_to: tuple[str, str] | None = None,
) -> dict:
    """在后台线程中执行视频流水线，并只收集本任务线程的日志。"""
    log_handler_id = None
    worker_thread_id = threading.get_ident()
    try:
        if capture_logs:
            log_handler_id = logger.add(
                lambda message: _append_task_log(task_id, str(message)),
                level=0,
                format=format_log_record,
                colorize=False,
                filter=lambda record: (
                    log_scope_thread_id(record["thread"].id) == worker_thread_id
                    and runtime_log_filter(record)
                ),
            )

        # 生成期间持有配置锁，防止中途修改 Provider 或语音配置。
        if cancellation.is_cancelled(task_id):          # cancelado mientras esperaba en la cola
            return _finish_cancelled(task_id)
        with config.runtime_config_lock():
            sm.state.update_task(task_id, generation_started_at=time.time())
            if chunked_terms and (params.video_script or "").strip() and not params.video_terms:
                params.video_terms = _terms_by_chunk(task_id, params) or None
            result = tm.start(task_id=task_id, params=params, voice_preview=voice_preview)
        if cancellation.is_cancelled(task_id):
            # ffmpeg detenido a mitad: el motor lo vio como un error, pero fue una cancelación.
            return _finish_cancelled(task_id)
        if isinstance(result, dict) and result.get("videos"):
            # Copia legible en la carpeta de destino del usuario; un fallo aquí no
            # invalida el video, que sigue en storage/tasks.
            if export_to:
                export_dir = exporter.export_into(export_to[0], result["videos"][0], export_to[1])
            else:
                export_dir = exporter.export_task(task_id, result["videos"], params.video_subject)
            if export_dir:
                sm.state.update_task(task_id, export_dir=export_dir)
                result["export_dir"] = export_dir
        return result
    except cancellation.TaskCancelled:
        return _finish_cancelled(task_id)
    except Exception as exc:
        if cancellation.is_cancelled(task_id):
            return _finish_cancelled(task_id)
        # 任何后台线程异常都必须留下终态，不能让界面永久显示“生成中”。
        error = f"{type(exc).__name__}: {exc}"
        failure = {
            "task_id": task_id,
            "state": const.TASK_STATE_FAILED,
            "progress": 0,
            "failed_stage": "webui_worker",
            "error": error,
        }
        sm.state.update_task(
            task_id,
            state=failure["state"],
            progress=failure["progress"],
            failed_stage=failure["failed_stage"],
            error=failure["error"],
        )
        logger.exception(
            f"unexpected WebUI generation worker failure, task_id={task_id}, error={exc}"
        )
        return failure
    finally:
        with _submission_lock:
            for signature, active_id in list(_active_submissions.items()):
                if active_id == task_id:
                    del _active_submissions[signature]
        if log_handler_id is not None:
            try:
                logger.remove(log_handler_id)
            except ValueError:
                logger.debug(f"WebUI task log handler already removed: task_id={task_id}")


def submit_generation(
    task_id: str,
    params: VideoParams,
    capture_logs: bool = True,
    voice_preview: dict | None = None,
    chunked_terms: bool = False,
    export_to: tuple[str, str] | None = None,
) -> str:
    """
    登记并提交 WebUI 视频生成任务，调用后立即返回。

    ``export_to``: (carpeta, nombre sin extensión) para exportar el video a una carpeta concreta
    (los shorts de un mismo lote van juntos).

    ``chunked_terms``: las referencias por tramo se calculan en el trabajo en segundo plano (no en la
    página), así sobreviven a recargas y cambios de pestaña y su progreso se ve en la barra.

    任务状态在线程启动前写入，浏览器刷新也能查询到任务。
    """
    task_params = params.model_copy(deep=True)
    voice_preview_snapshot = copy.deepcopy(voice_preview) if voice_preview else None
    signature = _submission_signature(task_params, voice_preview_snapshot)
    # 同一锁内查重并预占，两个标签页同时点击也只会真正入队一次。
    with _submission_lock:
        existing = _active_submissions.get(signature)
        if existing:
            return existing
        if task_id in _active_submissions.values():
            return task_id
        _active_submissions[signature] = task_id
    try:
        _enqueue_generation(task_id, task_params, capture_logs, voice_preview_snapshot, chunked_terms,
                            export_to)
    except Exception:
        with _submission_lock:
            if _active_submissions.get(signature) == task_id:
                del _active_submissions[signature]
        raise
    return task_id


def _enqueue_generation(task_id, task_params, capture_logs, voice_preview_snapshot, chunked_terms=False,
                        export_to=None):
    submitted_at = time.time()
    sm.state.update_task(
        task_id,
        state=const.TASK_STATE_PROCESSING,
        progress=0,
        video_subject=task_params.video_subject or task_params.video_script or task_id,
        generation_submitted_at=submitted_at,
        generation_activity={"phase": "queued", "started_at": submitted_at,
                             "updated_at": submitted_at},
    )
    try:
        _task_manager.add_task(
            _run_generation,
            task_id=task_id,
            params=task_params,
            capture_logs=capture_logs,
            voice_preview=voice_preview_snapshot,
            chunked_terms=chunked_terms,
            export_to=export_to,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_FAILED,
            progress=0,
            failed_stage="scheduling",
            error=error,
        )
        logger.exception(
            f"failed to submit WebUI generation task, task_id={task_id}, error={exc}"
        )
        raise
