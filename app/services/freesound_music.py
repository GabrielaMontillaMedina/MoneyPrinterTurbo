"""Música de fondo sin derechos de autor desde Freesound (freesound.org).

Solo se usan pistas CC0 (dominio público): no piden citar al autor, se pueden
monetizar y no deberían dar reclamos de Content ID. Con la clave de la API se
descarga la vista previa en alta calidad (MP3 128 kbps); el original exige OAuth,
y al volumen de una música de fondo no se nota la diferencia.

Las pistas se guardan en storage/bgm/freesound/<id>.mp3 y se reutilizan.
"""
import json
import os
import random
import tempfile

import requests
from loguru import logger

from app.config import config
from app.services import bgm as bgm_service

SEARCH_URL = "https://freesound.org/apiv2/search/text/"
CC0_FILTER = 'license:"Creative Commons 0" duration:[90 TO 900] tag:music'
DEFAULT_QUERY = "cinematic ambient"
# Estilos que ofrece la web: etiqueta en español → búsqueda en Freesound.
STYLES = {
    "space ambient": "Espacio / misterio",
    "cinematic epic": "Épica / cinemática",
    "dark suspense": "Suspenso / oscuro",
    "documentary background": "Documental",
    "calm piano ambient": "Tranquila / piano",
    "upbeat happy": "Alegre",
}
_CANDIDATES = 15          # se elige al azar entre las más descargadas, para no repetir siempre
_MAX_BYTES = 30 * 1024 * 1024


def api_key() -> str:
    return str(config.app.get("freesound_api_key") or "").strip()


def music_dir() -> str:
    path = os.path.join(bgm_service.uploaded_bgm_dir(create=True), "freesound")
    os.makedirs(path, exist_ok=True)
    return path


def _last_used_file() -> str:
    return os.path.join(music_dir(), "last.json")


def _last_used() -> int | None:
    try:
        with open(_last_used_file(), encoding="utf-8") as fh:
            return int(json.load(fh).get("id"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _remember(sound: dict) -> None:
    try:
        with open(_last_used_file(), "w", encoding="utf-8") as fh:
            json.dump({"id": sound.get("id"), "name": sound.get("name"),
                       "username": sound.get("username")}, fh, ensure_ascii=False)
    except OSError:
        pass


def search(query: str, key: str) -> list[dict]:
    params = {
        "query": query, "filter": CC0_FILTER, "sort": "downloads_desc", "page_size": _CANDIDATES,
        "fields": "id,name,duration,license,username,previews", "token": key,
    }
    r = requests.get(SEARCH_URL, params=params, proxies=config.proxy, timeout=(20, 40))
    r.raise_for_status()
    results = r.json().get("results") or []
    # Doble control: el filtro ya pide CC0, pero solo entra lo que la API confirma como CC0.
    return [s for s in results if "publicdomain/zero" in str(s.get("license") or "")
            and (s.get("previews") or {}).get("preview-hq-mp3")]


def _download(sound: dict) -> str:
    target = os.path.join(music_dir(), f"{int(sound['id'])}.mp3")
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        return target
    url = sound["previews"]["preview-hq-mp3"]
    descriptor, temp = tempfile.mkstemp(prefix=".bgm-upload-", suffix=".mp3", dir=music_dir())
    try:
        with os.fdopen(descriptor, "wb") as out, \
                requests.get(url, stream=True, proxies=config.proxy, timeout=(20, 120)) as r:
            r.raise_for_status()
            size = 0
            for chunk in r.iter_content(256 * 1024):
                size += len(chunk)
                if size > _MAX_BYTES:
                    raise ValueError("freesound track is too large")
                out.write(chunk)
        bgm_service.validate_audio_file(temp)
        os.replace(temp, target)
        temp = ""
        return target
    finally:
        if temp and os.path.exists(temp):
            os.remove(temp)


def _cached_tracks() -> list[str]:
    folder = music_dir()
    return [os.path.join(folder, n) for n in os.listdir(folder)
            if n.endswith(".mp3") and not n.startswith(".")]


def get_track(query: str = "") -> str:
    """Ruta local de una pista CC0 de Freesound para el estilo pedido, o "" si no hay."""
    query = (query or "").strip() or DEFAULT_QUERY
    key = api_key()
    if key:
        try:
            sounds = search(query, key)
            last = _last_used()
            pool = [s for s in sounds if s.get("id") != last] or sounds
            random.shuffle(pool)
            for sound in pool[:3]:
                try:
                    path = _download(sound)
                except Exception as exc:
                    logger.warning(f"freesound download failed: id={sound.get('id')}, "
                                   f"{type(exc).__name__}: {exc}")
                    continue
                _remember(sound)
                logger.info(f"background music from freesound (CC0): {sound.get('name')!r} "
                            f"by {sound.get('username')}, id={sound.get('id')}, query={query!r}")
                return path
            logger.warning(f"freesound returned no usable CC0 track for {query!r}")
        except Exception as exc:
            logger.warning(f"freesound search failed: {type(exc).__name__}: {exc}")
    else:
        logger.warning("freesound_api_key is not set in config.toml")
    # Sin red o sin resultados: una pista CC0 ya descargada antes; nunca las locales con reclamos.
    cached = _cached_tracks()
    if cached:
        path = random.choice(cached)
        logger.info(f"background music: reusing cached freesound track {os.path.basename(path)}")
        return path
    return ""


def available() -> bool:
    return bool(api_key()) or bool(_cached_tracks())
