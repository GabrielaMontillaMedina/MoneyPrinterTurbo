"""Carpeta de destino de Splicer: videos con nombres legibles y gestión de la caché.

El motor guarda cada trabajo en storage/tasks/<id> (el id lo usan la API y el
estado). Al terminar, Splicer exporta el resultado a la carpeta de destino del
usuario con un nombre legible:

    <destino>/2026-11-27 · La caída del Imperio romano/
        La caída del Imperio romano.mp4
        La caída del Imperio romano.srt
        Shorts 18-42/01 · Título del short.mp4 …

Se usa un enlace duro cuando el destino está en el mismo disco (no ocupa espacio
extra) y una copia cuando no.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from loguru import logger

from app.config import config
from app.utils import utils

_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
CACHE_DIRS = ("cache_videos", "cache_material_search", "temp")


def default_output_dir() -> Path:
    return Path.home() / "Videos" / "Splicer"


def output_dir() -> Path:
    configured = str(config.app.get("output_dir", "") or "").strip()
    return Path(configured).expanduser() if configured else default_output_dir()


def safe_name(text: str, limit: int = 80) -> str:
    name = _INVALID.sub("", str(text or "")).strip().rstrip(". ")
    name = re.sub(r"\s+", " ", name)
    return (name[:limit].rstrip(" .") or "Video sin título")


def folder_for(topic: str, when: float) -> Path:
    """Carpeta legible de un video: «AAAA-MM-DD · Título»."""
    date = time.strftime("%Y-%m-%d", time.localtime(when))
    return output_dir() / f"{date} · {safe_name(topic, 70)}"


def _place(source: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)          # mismo disco: sin duplicar espacio
    except OSError:
        shutil.copy2(source, target)     # otro disco o sistema sin enlaces duros
    return target


def task_topic(task_dir: str) -> str:
    try:
        with open(os.path.join(task_dir, "script.json"), encoding="utf-8") as fh:
            params = json.load(fh).get("params") or {}
        return params.get("video_subject", "") if isinstance(params, dict) else ""
    except (OSError, ValueError):
        return ""


def export_task(task_id: str, videos: list[str], subject: str = "") -> str | None:
    """Exporta los videos terminados de una tarea. Devuelve la carpeta o None."""
    videos = [v for v in videos or [] if v and os.path.isfile(v)]
    if not videos:
        return None
    try:
        task_directory = utils.task_dir(task_id)
        topic = subject or task_topic(task_directory) or task_id[:8]
        folder = folder_for(topic, os.path.getmtime(videos[0]))
        base = safe_name(topic)
        for index, video in enumerate(videos, start=1):
            suffix = "" if len(videos) == 1 else f" ({index})"
            _place(video, folder / f"{base}{suffix}.mp4")
        srt = os.path.join(task_directory, "subtitle.srt")
        if os.path.isfile(srt):
            _place(srt, folder / f"{base}.srt")
        logger.info(f"video exported to {folder}")
        return str(folder)
    except OSError as exc:
        logger.warning(f"could not export task {task_id} to the output folder: {exc}")
        return None


def export_into(folder: str, video: str, name: str) -> str | None:
    """Exporta un video a una carpeta concreta (los shorts de un lote van juntos)."""
    if not video or not os.path.isfile(video):
        return None
    try:
        target = Path(folder)
        _place(video, target / f"{name}.mp4")
        srt = os.path.join(os.path.dirname(video), "subtitle.srt")
        if os.path.isfile(srt):
            _place(srt, target / f"{name}.srt")
        return str(target)
    except OSError as exc:
        logger.warning(f"could not export {video} to {folder}: {exc}")
        return None


def export_shorts(topic: str, source_video: str, outputs: list[dict]) -> str | None:
    """Exporta los shorts/vertical junto al video de origen, en una subcarpeta con hora."""
    files = [o for o in outputs or [] if os.path.isfile(o.get("path", ""))]
    if not files:
        return None
    try:
        when = os.path.getmtime(source_video) if os.path.isfile(source_video) else time.time()
        folder = folder_for(topic or Path(source_video).stem, when) / time.strftime("Shorts %H-%M")
        for index, item in enumerate(files, start=1):
            title = safe_name(item.get("title") or f"Short {index}", 60)
            _place(item["path"], folder / f"{index:02d} · {title}.mp4")
        logger.info(f"shorts exported to {folder}")
        return str(folder)
    except OSError as exc:
        logger.warning(f"could not export shorts to the output folder: {exc}")
        return None


def _export_folders_of(final_video: str) -> list[Path]:
    """Carpetas de la carpeta de destino que contienen este video (enlace duro o copia exportada)."""
    out = output_dir()
    if not out.is_dir():
        return []
    task_directory = os.path.dirname(final_video)
    topic = task_topic(task_directory)
    expected = folder_for(topic, os.path.getmtime(final_video)) if topic else None
    found = []
    for folder in out.iterdir():
        if not folder.is_dir():
            continue
        for video in folder.glob("*.mp4"):
            try:
                same = os.path.samefile(video, final_video)
            except OSError:
                same = False
            # Copia (otro disco): misma carpeta y nombre que habría puesto export_task.
            if same or (expected is not None and folder == expected and video.name == f"{safe_name(topic)}.mp4"):
                found.append(folder)
                break
    return found


def delete_video(final_video: str) -> int:
    """Borra un video terminado: su trabajo en storage/tasks y su carpeta exportada (con sus shorts).

    Devuelve los bytes liberados en disco. No toca el historial de clips usados ni la caché.
    """
    task_root = Path(utils.task_dir()).resolve()
    task_directory = Path(final_video).resolve().parent
    if task_directory.parent != task_root:
        raise ValueError(f"not a task video: {final_video}")
    folders = _export_folders_of(str(task_directory / Path(final_video).name))
    free_before = shutil.disk_usage(task_root).free
    errors = []
    for path in [*folders, task_directory]:
        shutil.rmtree(path, onerror=lambda _f, p, exc: errors.append(f"{Path(p).name}: {exc[1]}"))
    if errors:
        logger.warning(f"some files could not be deleted: {errors[:3]}")
    freed = max(0, shutil.disk_usage(task_root).free - free_before)
    logger.info(f"video deleted: task={task_directory.name}, export_folders={len(folders)}, freed={freed} bytes")
    return freed


def open_folder(path: str | Path) -> bool:
    from app import desktop_storage

    path = Path(path)
    if not path.exists():
        return False
    desktop_storage.open_directory(path)
    return True


def pick_folder(current: str | Path) -> str:
    from app import desktop_storage

    if not desktop_storage.can_pick_directory():
        return ""
    return desktop_storage.pick_directory(Path(current))


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def cache_size() -> int:
    return sum(_dir_size(Path(utils.storage_dir(d))) for d in CACHE_DIRS if os.path.isdir(utils.storage_dir(d)))


def clear_cache() -> int:
    """Vacía clips descargados, búsquedas guardadas y temporales. Devuelve bytes liberados."""
    freed = 0
    for name in CACHE_DIRS:
        directory = Path(utils.storage_dir(name))
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            try:
                size = _dir_size(child) if child.is_dir() else child.stat().st_size
                shutil.rmtree(child) if child.is_dir() else child.unlink()
                freed += size
            except OSError as exc:
                logger.warning(f"could not remove cache entry {child.name}: {exc}")
    return freed


def human_size(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f} {unit}" if unit in ("B", "KB") else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} GB"
