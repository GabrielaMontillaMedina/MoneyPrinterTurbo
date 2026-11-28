"""Cancelación de videos en curso.

El video se genera en un hilo de la app y un hilo de Python no se puede matar desde fuera, así que la
cancelación es cooperativa:

1. `request(task_id)` marca el trabajo como cancelado.
2. El motor llama a `check()` en cada paso, tramo, clip y actualización de progreso; si el trabajo
   está cancelado, lanza `TaskCancelled` (hereda de BaseException para atravesar los `except Exception`
   que protegen cada paso y no confundirse con un error normal).
3. Las codificaciones largas de ffmpeg (unir clips, codificación final) no avisan hasta terminar:
   `kill_ffmpeg_children()` detiene los ffmpeg de este proceso para que fallen al momento, y los
   reintentos con otro codificador comprueban antes la cancelación.
"""

from __future__ import annotations

import os
import subprocess
import threading

from loguru import logger

_cancelled: set[str] = set()
_lock = threading.Lock()


class TaskCancelled(BaseException):
    """El usuario canceló el video."""


def request(task_id: str) -> None:
    with _lock:
        _cancelled.add(task_id)


def is_cancelled(task_id: str | None) -> bool:
    with _lock:
        return bool(task_id) and task_id in _cancelled


def clear(task_id: str) -> None:
    with _lock:
        _cancelled.discard(task_id)


def check(task_id: str | None = None) -> None:
    """Lanza TaskCancelled si el trabajo (o el del hilo actual) fue cancelado."""
    if task_id is None:
        from app.services import generation_progress

        reporter = generation_progress._current.get()
        task_id = getattr(reporter, "task_id", None)
    if is_cancelled(task_id):
        raise TaskCancelled(task_id)


def _child_ffmpeg_pids(parent: int) -> list[int]:
    """PIDs de los ffmpeg descendientes de `parent` (sin dependencias externas)."""
    pids: list[int] = []
    try:
        if os.name == "nt":
            script = (
                "$all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, Name; "
                f"$todo = @({parent}); $seen = @{{}}; "
                "while ($todo.Count) { $p = $todo[0]; $todo = @($todo | Select-Object -Skip 1); "
                "foreach ($c in $all | Where-Object { $_.ParentProcessId -eq $p }) { "
                "if (-not $seen[$c.ProcessId]) { $seen[$c.ProcessId] = 1; $todo += $c.ProcessId; "
                "if ($c.Name -like 'ffmpeg*') { $c.ProcessId } } } }"
            )
            out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                                 text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW).stdout
        else:
            out = subprocess.run(["pgrep", "-P", str(parent), "ffmpeg"], capture_output=True, text=True,
                                 timeout=10).stdout
        pids = [int(line) for line in out.split() if line.strip().isdigit()]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning(f"could not list ffmpeg processes to cancel: {exc}")
    return pids


def kill_ffmpeg_children() -> int:
    """Detiene los ffmpeg lanzados por esta app. Devuelve cuántos se detuvieron."""
    killed = 0
    for pid in _child_ffmpeg_pids(os.getpid()):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.kill(pid, 9)
            killed += 1
        except (OSError, subprocess.SubprocessError):
            pass
    if killed:
        logger.info(f"cancel: stopped {killed} ffmpeg process(es)")
    return killed


__all__ = ["TaskCancelled", "request", "is_cancelled", "clear", "check", "kill_ffmpeg_children"]
