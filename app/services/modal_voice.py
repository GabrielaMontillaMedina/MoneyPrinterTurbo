"""Voces clonadas de la biblioteca de VideoForge, generadas en tu GPU de Modal (OmniVoice o Qwen3-TTS).

Habla el mismo protocolo que deploy/modal_voice/app.py de VideoForge:

    POST <url>/tts  Authorization: Bearer <token>
    {text, language, ref_sha1, ref_text [, ref_audio_b64]}  ->  WAV
    409 {"error": "ref_unknown"}  ->  reenviar con ref_audio_b64 (el servidor lo guarda por hash)

El «código de conexión» (vfv1.<base64 JSON {"u": {"omnivoice", "qwen"}, "t": token}>) lo pega el usuario en
Ajustes y se guarda en su config.toml; aquí nunca se escribe ni se registra el token.

El guion se parte en frases agrupadas (~260 caracteres) que se generan en paralelo. Como se conoce la
duración real de cada trozo, la línea de tiempo de los subtítulos se arma sin Whisper.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests
from edge_tts import SubMaker
from loguru import logger

from app.config import config
from app.utils import utils

PREFIX = "modal:"
ENGINES = ("omnivoice", "qwen")
CHUNK_CHARS = 260
TIMEOUT = (15, 300)          # el arranque en frío de la GPU tarda ~20-25 s
MAX_ATTEMPTS = 3
# Coste aproximado de GPU por minuto de audio (medido en VideoForge: 15 min ≈ $0,11 OmniVoice / ≈ $0,59 Qwen).
COST_PER_AUDIO_MIN = {"omnivoice": 0.11 / 15, "qwen": 0.59 / 15}


class ModalVoiceError(RuntimeError):
    pass


@dataclass
class LibraryVoice:
    id: str
    name: str
    language: str        # código de 2 letras: en, fr, de, ko…
    gender: str
    ref_path: str
    ref_text: str
    preview_path: str | None

    @property
    def voice_name(self) -> str:
        return PREFIX + self.id


# ---------------------------------------------------------------------------
# Conexión y biblioteca
# ---------------------------------------------------------------------------

def parse_code(code: str) -> dict:
    """Devuelve {"urls": {engine: url}, "token": str}. Lanza ValueError si el código no es válido."""
    code = (code or "").strip()
    if not code.startswith("vfv1."):
        raise ValueError("El código debe empezar por «vfv1.»")
    payload = code[5:]
    try:
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("El código está incompleto o mal copiado") from exc
    urls = {k: str(v).rstrip("/") for k, v in (data.get("u") or {}).items() if k in ENGINES and v}
    token = str(data.get("t") or "")
    if not urls or not token:
        raise ValueError("Al código le faltan las direcciones o la contraseña")
    return {"urls": urls, "token": token}


def connection() -> dict | None:
    try:
        return parse_code(config.app.get("modal_voice_code", ""))
    except ValueError:
        return None


def engine() -> str:
    chosen = str(config.app.get("modal_voice_engine", "omnivoice"))
    conn = connection()
    if conn and chosen not in conn["urls"]:
        return next(iter(conn["urls"]))
    return chosen if chosen in ENGINES else "omnivoice"


def default_library_dir() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home()) / "VideoForge" / "local_voices"


def library_dir() -> Path:
    configured = str(config.app.get("modal_voice_library", "") or "").strip()
    return Path(configured).expanduser() if configured else default_library_dir()


def list_voices(directory: str | Path | None = None) -> list[LibraryVoice]:
    root = Path(directory) if directory else library_dir()
    try:
        entries = json.loads((root / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    voices = []
    for entry in entries if isinstance(entries, list) else []:
        voice_id = str(entry.get("id") or "")
        ref = root / "refs" / f"{voice_id}.wav"
        if not voice_id or not ref.is_file():
            continue
        preview = next((p for p in (root / "previews" / f"{voice_id}.wav", root / "previews" / f"{voice_id}.mp3")
                        if p.is_file()), None)
        languages = entry.get("languages") or []
        voices.append(LibraryVoice(
            id=voice_id, name=str(entry.get("name") or voice_id),
            language=str(languages[0] if languages else "").lower(),
            gender="mujer" if str(entry.get("gender")).lower() == "female" else "hombre",
            ref_path=str(ref), ref_text=str(entry.get("ref_text") or ""),
            preview_path=str(preview) if preview else None,
        ))
    return voices


def find_voice(voice_name: str) -> LibraryVoice | None:
    voice_id = str(voice_name or "").removeprefix(PREFIX)
    return next((v for v in list_voices() if v.id == voice_id), None)


def is_modal_voice(voice_name: str | None) -> bool:
    return str(voice_name or "").startswith(PREFIX)


def estimate_cost(words: int, chosen_engine: str | None = None) -> float:
    minutes = words / 150
    return minutes * COST_PER_AUDIO_MIN.get(chosen_engine or engine(), COST_PER_AUDIO_MIN["omnivoice"])


def health() -> tuple[bool, str]:
    """Comprueba la conexión. OJO: enciende una GPU en Modal (unos céntimos)."""
    conn = connection()
    if not conn:
        return False, "Falta el código de conexión"
    url = conn["urls"].get(engine())
    try:
        r = requests.get(f"{url}/health", headers={"Authorization": f"Bearer {conn['token']}"}, timeout=(15, 90))
    except requests.RequestException as exc:
        return False, f"No responde ({type(exc).__name__})"
    if r.status_code == 401:
        return False, "Contraseña rechazada: el código no es válido o se regeneró"
    if r.status_code != 200:
        return False, f"Respuesta inesperada ({r.status_code})"
    return True, f"Conectado · {engine()}"


# ---------------------------------------------------------------------------
# Síntesis
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+")


def split_chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Frases completas agrupadas hasta ~limit caracteres (una frase larga va sola)."""
    chunks, current = [], ""
    for paragraph in [p.strip() for p in (text or "").splitlines() if p.strip()]:
        for sentence in [s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip()]:
            if current and len(current) + 1 + len(sentence) > limit:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            chunks.append(current)
            current = ""
    return chunks


def _post(url: str, token: str, body: dict, ref_b64: str) -> bytes:
    headers = {"Authorization": f"Bearer {token}"}
    send_ref = False
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 2):
        payload = dict(body, ref_audio_b64=ref_b64) if send_ref else body
        try:
            r = requests.post(f"{url}/tts", json=payload, headers=headers, timeout=TIMEOUT)
        except requests.RequestException as exc:
            last_error = type(exc).__name__
            time.sleep(min(2 * attempt, 8))
            continue
        if r.status_code == 200 and r.content[:4] == b"RIFF":
            return r.content
        if r.status_code == 409 and not send_ref:
            send_ref = True          # el servidor aún no tiene la voz: se envía una vez
            continue
        if r.status_code == 401:
            raise ModalVoiceError("Modal rechazó la contraseña del código de conexión")
        last_error = f"HTTP {r.status_code}"
        if r.status_code < 500 and r.status_code != 429:
            break
        time.sleep(min(2 * attempt, 8))
    raise ModalVoiceError(f"La GPU de Modal no generó el audio ({last_error})")


def _wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _build_submaker(chunks: list[str], durations: list[float]) -> SubMaker:
    """Línea de tiempo por frases: cada trozo ocupa su duración real; dentro, por longitud de frase."""
    sub_maker = SubMaker()
    sub_maker.subs, sub_maker.offset = [], []
    cursor = 0.0
    for chunk, seconds in zip(chunks, durations):
        sentences = [s for s in utils.split_string_by_punctuations(
            utils.normalize_script_for_subtitle_matching(chunk)) if s.strip()] or [chunk]
        total = sum(len(s) for s in sentences) or 1
        start = cursor
        for i, sentence in enumerate(sentences):
            end = cursor + seconds if i == len(sentences) - 1 else start + seconds * len(sentence) / total
            sub_maker.subs.append(sentence)
            sub_maker.offset.append((int(start * 1e7), int(end * 1e7)))
            start = end
        cursor += seconds
    sub_maker.duration = cursor
    return sub_maker


def tts(text: str, voice_name: str, voice_rate: float, voice_file: str, language: str = "") -> SubMaker | None:
    """Genera la narración completa con una voz clonada. Devuelve el SubMaker o None si falla."""
    from app.services import voice as voice_service

    conn = connection()
    if not conn:
        logger.error("modal voice: falta el código de conexión en Ajustes")
        return None
    lib_voice = find_voice(voice_name)
    if not lib_voice:
        logger.error(f"modal voice: no encuentro la voz {voice_name} en {library_dir()}")
        return None
    chosen = engine()
    url, token = conn["urls"][chosen], conn["token"]
    raw = Path(lib_voice.ref_path).read_bytes()
    body = {"language": language or lib_voice.language, "ref_sha1": hashlib.sha1(raw).hexdigest(),
            "ref_text": lib_voice.ref_text}
    if voice_rate and abs(float(voice_rate) - 1.0) > 0.01:
        body["speed"] = float(voice_rate)
    ref_b64 = base64.b64encode(raw).decode()

    chunks = split_chunks(text)
    if not chunks:
        return None
    workers = max(1, min(int(config.app.get("modal_voice_parallel", 4) or 4), 8))
    logger.info(f"modal voice: {len(chunks)} fragmentos con {chosen} ({lib_voice.name}), {workers} en paralelo")
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        def work(item):
            index, chunk = item
            path = os.path.join(tmp, f"chunk_{index:04d}.wav")
            with open(path, "wb") as fh:
                fh.write(_post(url, token, dict(body, text=chunk), ref_b64))
            return path

        try:
            # El primer fragmento va solo: registra la voz en el servidor (409 + base64) una sola vez.
            paths = [work((0, chunks[0]))]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                paths += list(pool.map(work, list(enumerate(chunks))[1:]))
        except ModalVoiceError as exc:
            logger.error(f"modal voice: {exc}")
            return None
        durations = [_wav_seconds(p) for p in paths]
        voice_service.ensure_file_path_exists(voice_file)
        if len(paths) == 1 and not voice_file.lower().endswith(".wav"):
            # Con un solo trozo _concat_audio_files copiaría el WAV tal cual: se recodifica al formato pedido.
            import subprocess
            done = subprocess.run([utils.get_ffmpeg_binary(), "-nostdin", "-v", "error", "-y", "-i", paths[0],
                                   voice_file], capture_output=True)
            if done.returncode != 0:
                logger.error("modal voice: no se pudo codificar el audio")
                return None
        elif not voice_service._concat_audio_files(paths, voice_file):
            logger.error("modal voice: no se pudieron unir los fragmentos de audio")
            return None
    logger.info(f"modal voice: {sum(durations):.0f} s de audio en {time.time() - started:.0f} s")
    return _build_submaker(chunks, durations)
