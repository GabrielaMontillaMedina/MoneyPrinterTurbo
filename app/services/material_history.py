"""Historial de clips de stock ya usados en videos anteriores.

Con temas parecidos (galaxias, animales...) las búsquedas devuelven los mismos primeros
resultados, y sin memoria cada video repetía los mismos clips. Aquí se anota cada clip
descargado para un video y, en las búsquedas siguientes, los ya usados pasan al final:
solo se reutilizan si no hay suficientes clips nuevos para cubrir la narración.

El historial es un apoyo: si no se puede leer o escribir, el video sigue igual que antes.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Iterable, List

from loguru import logger

from app.utils import utils

_lock = threading.Lock()
_FILE_NAME = "material_history.json"


def _history_path() -> str:
    return os.path.join(utils.storage_dir(), _FILE_NAME)


def _key(provider: Any, asset_id: Any) -> str | None:
    provider, asset_id = str(provider or "").strip().lower(), str(asset_id or "").strip()
    return f"{provider}:{asset_id}" if provider and asset_id else None


def item_key(item) -> str | None:
    """Clave estable de un MaterialInfo: proveedor + id del clip (la URL de descarga puede cambiar)."""
    source = item.source_info if isinstance(getattr(item, "source_info", None), dict) else {}
    return _key(getattr(item, "provider", "") or source.get("provider"), source.get("asset_id"))


def _load() -> dict[str, float]:
    try:
        with open(_history_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(f"material history unreadable, ignoring it: {type(exc).__name__}")
        return {}


def used_keys() -> set[str]:
    with _lock:
        return set(_load())


def prefer_unused(items: List[Any]) -> List[Any]:
    """Los clips nunca usados primero (en su orden); los ya usados al final, del más antiguo al más reciente."""
    with _lock:
        history = _load()
    if not history:
        return list(items)
    fresh, used = [], []
    for item in items:
        key = item_key(item)
        (used if key and key in history else fresh).append(item)
    used.sort(key=lambda item: history.get(item_key(item), 0.0))
    return fresh + used


def mark_used(records: Iterable[dict]) -> None:
    """Anota los clips descargados para un video (registros de _material_source_record)."""
    keys = [k for k in (_key(r.get("provider"), r.get("asset_id")) for r in records) if k]
    if not keys:
        return
    now = time.time()
    with _lock:
        history = _load()
        history.update({k: now for k in keys})
        path = _history_path()
        tmp = f"{path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(history, fh)
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning(f"could not save material history: {type(exc).__name__}: {exc}")
            return
    logger.info(f"material history: {len(keys)} clips marked as used ({len(history)} in total)")
