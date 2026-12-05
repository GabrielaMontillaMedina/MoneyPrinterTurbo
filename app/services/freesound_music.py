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
import re
import tempfile

import requests
from loguru import logger

from app.config import config
from app.services import bgm as bgm_service

SEARCH_URL = "https://freesound.org/apiv2/search/text/"
CC0_FILTER = 'license:"Creative Commons 0" duration:[90 TO 900] tag:music'
AUTO = "auto"
# «piano:<matiz>» busca el matiz solo entre pistas con la etiqueta piano: piano suave,
# como las canciones locales, que acompaña la voz sin cansar en un video largo.
PIANO = "piano:"
DEFAULT_QUERY = "piano:ambient"
# Estilos que ofrece la web: búsqueda en Freesound → etiqueta en español.
STYLES = {
    AUTO: "Automático · piano suave según el tema",
    "piano:ambient": "Piano suave · ambiente",
    "piano:space": "Piano suave · espacio",
    "piano:cinematic": "Piano suave · cinemático",
    "piano:melancholic sad": "Piano suave · melancólico",
    "space ambient": "Espacio (sin piano)",
    "dark suspense": "Suspenso / oscuro",
    "cinematic epic": "Épica",
    "upbeat happy": "Alegre",
}
# El estilo automático solo elige entre estos: siempre piano suave.
AUTO_STYLES = [s for s in STYLES if s.startswith(PIANO)]
# Lo que se cuela con la etiqueta piano y no sirve de fondo para narración.
_SKIP_WORDS = ("hip hop", "hiphop", "beat", "trap", "lofi", "lo-fi", "jazzy", "jazz", "cyberpunk",
               "dubstep", "edm", "techno", "rock", "metal", "drum", "drums", "rap")
_SKIP_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w.replace("-", " ")) for w in _SKIP_WORDS) + r")\b")
_MIN_RESULTS = 5          # con menos, se usa «piano:ambient», que tiene muchas pistas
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


def _search_once(query: str, key: str) -> list[dict]:
    piano = query.startswith(PIANO)
    text = query[len(PIANO):] if piano else query
    params = {
        "query": text, "filter": CC0_FILTER + (" tag:piano" if piano else ""), "sort": "downloads_desc",
        "page_size": _CANDIDATES, "fields": "id,name,duration,license,username,tags,previews", "token": key,
    }
    r = requests.get(SEARCH_URL, params=params, proxies=config.proxy, timeout=(20, 40))
    r.raise_for_status()
    sounds = []
    for s in r.json().get("results") or []:
        # Doble control: el filtro ya pide CC0, pero solo entra lo que la API confirma como CC0.
        if "publicdomain/zero" not in str(s.get("license") or ""):
            continue
        if not (s.get("previews") or {}).get("preview-hq-mp3"):
            continue
        described = f"{s.get('name') or ''} {' '.join(s.get('tags') or [])}".lower().replace("-", " ")
        if piano and _SKIP_PATTERN.search(described):
            continue
        sounds.append(s)
    return sounds


def search(query: str, key: str) -> list[dict]:
    sounds = _search_once(query, key)
    if len(sounds) < _MIN_RESULTS and query.startswith(PIANO) and query != DEFAULT_QUERY:
        # «piano:melancholic sad» tiene muy pocas pistas: se completa con piano ambiente.
        seen = {s.get("id") for s in sounds}
        sounds += [s for s in _search_once(DEFAULT_QUERY, key) if s.get("id") not in seen]
    return sounds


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


# Respaldo sin IA: palabras del tema (inglés y español) → matiz del piano suave.
_STYLE_KEYWORDS = {
    "piano:space": ("space", "espacio", "galax", "universe", "universo", "cosmos", "cósm", "cosmic",
                    "planet", "estrella", "star", "nebul", "black hole", "agujero", "nasa",
                    "webb", "hubble", "astron", "alien", "marte", "mars", "luna", "moon", "wolke"),
    "piano:melancholic sad": ("misterio", "mystery", "crimen", "crime", "asesin", "murder", "terror",
                              "horror", "miedo", "fear", "oscur", "dark", "paranormal", "fantasma",
                              "ghost", "desaparec", "tragedi", "tragedy", "muerte", "death", "triste"),
    "piano:cinematic": ("guerra", "war", "imperio", "empire", "batalla", "battle", "roma", "rome",
                        "vikingo", "viking", "épic", "epic", "héroe", "hero", "revoluci"),
}
# Cómo se le presentan los matices a la IA.
_MOODS = {"space": "piano:space", "ambient": "piano:ambient", "cinematic": "piano:cinematic",
          "melancholic": "piano:melancholic sad"}


def _style_from_keywords(text: str) -> str:
    text = text.lower()
    scores = {style: sum(text.count(word) for word in words) for style, words in _STYLE_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else DEFAULT_QUERY


def pick_style(subject: str = "", script: str = "") -> str:
    """Elige el matiz de piano suave que encaja con el tema del video."""
    text = f"{subject}\n{script}".strip()
    if not text:
        return DEFAULT_QUERY
    try:
        from app.services import llm
        prompt = (
            "This YouTube video will have soft piano background music under the narration for its whole "
            "length, so it must stay calm and never tiring. Choose the piano mood that best fits the topic: "
            "space (cosmos, astronomy), cinematic (history, wars, big stories), melancholic (crime, mystery, "
            "tragedy) or ambient (anything else). "
            f"Answer with exactly one word: {', '.join(_MOODS)}.\n\n"
            f"Video subject: {subject[:300]}\nScript start: {script[:1500]}"
        )
        answer = str(llm._generate_response(prompt) or "").strip().strip('."\'').lower()
        for mood, style in _MOODS.items():
            if not answer.startswith("error") and mood in answer:
                logger.info(f"background music style chosen by the LLM: {style!r}")
                return style
        logger.warning(f"LLM gave no usable music style: {answer[:80]!r}")
    except Exception as exc:
        logger.warning(f"music style from LLM failed: {type(exc).__name__}: {exc}")
    style = _style_from_keywords(text)
    logger.info(f"background music style from keywords: {style!r}")
    return style


def get_track(query: str = "", subject: str = "", script: str = "") -> str:
    """Ruta local de una pista CC0 de Freesound para el estilo pedido, o "" si no hay."""
    query = (query or "").strip()
    if not query or query == AUTO:
        query = pick_style(subject, script)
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
