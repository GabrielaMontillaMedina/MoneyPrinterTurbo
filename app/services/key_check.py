"""Comprueba que las claves gratuitas y Ollama funcionan antes de generar un video.

Cada comprobación hace una búsqueda mínima (1–3 resultados) en el mismo
endpoint que usa la descarga de clips, así que una clave «válida» aquí es una
clave que funcionará al generar. Nunca se registra ni se devuelve la clave.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import requests

from app.config import config

TIMEOUT = (6, 12)


@dataclass
class CheckResult:
    ok: bool
    message: str


def _verify() -> bool:
    return bool(config.app.get("tls_verify", True))


def _get(url: str, headers: dict | None = None) -> requests.Response:
    return requests.get(url, headers=headers or {}, proxies=config.proxy,
                        verify=_verify(), timeout=TIMEOUT)


def _network_error(exc: Exception) -> CheckResult:
    return CheckResult(False, f"Sin conexión con el servicio ({type(exc).__name__}). "
                              "Revisa tu internet o el proxy.")


def check_pexels(key: str) -> CheckResult:
    if not key:
        return CheckResult(False, "Falta la clave")
    try:
        r = _get("https://api.pexels.com/v1/videos/search?" + urlencode({"query": "nature", "per_page": 1}),
                 {"Authorization": key})
    except requests.RequestException as exc:
        return _network_error(exc)
    if r.status_code == 200:
        return CheckResult(True, "Clave válida")
    if r.status_code in (401, 403):
        return CheckResult(False, "Pexels rechazó la clave")
    if r.status_code == 429:
        return CheckResult(True, "Clave válida (límite de uso alcanzado por ahora)")
    return CheckResult(False, f"Respuesta inesperada de Pexels ({r.status_code})")


def check_pixabay(key: str) -> CheckResult:
    if not key:
        return CheckResult(False, "Falta la clave")
    try:
        r = _get("https://pixabay.com/api/videos/?" + urlencode({"key": key, "q": "nature", "per_page": 3}))
    except requests.RequestException as exc:
        return _network_error(exc)
    if r.status_code == 200:
        return CheckResult(True, "Clave válida")
    if r.status_code in (400, 401, 403):
        return CheckResult(False, "Pixabay rechazó la clave")
    if r.status_code == 429:
        return CheckResult(True, "Clave válida (límite de uso alcanzado por ahora)")
    return CheckResult(False, f"Respuesta inesperada de Pixabay ({r.status_code})")


def check_coverr(key: str) -> CheckResult:
    if not key:
        return CheckResult(False, "Falta la clave")
    try:
        r = _get("https://api.coverr.co/videos?" + urlencode({"query": "nature", "page_size": 1}),
                 {"Authorization": f"Bearer {key}"})
    except requests.RequestException as exc:
        return _network_error(exc)
    if r.status_code == 200:
        return CheckResult(True, "Clave válida")
    if r.status_code in (401, 403):
        return CheckResult(False, "Coverr rechazó la clave")
    if r.status_code == 429:
        return CheckResult(True, "Clave válida (límite de uso alcanzado por ahora)")
    return CheckResult(False, f"Respuesta inesperada de Coverr ({r.status_code})")


CHECKS = {"pexels": check_pexels, "pixabay": check_pixabay, "coverr": check_coverr}


def check_freesound(key: str) -> CheckResult:
    """Clave de la API de Freesound (música de fondo CC0)."""
    if not key:
        return CheckResult(False, "Falta la clave")
    try:
        r = _get("https://freesound.org/apiv2/search/text/?"
                 + urlencode({"query": "piano", "page_size": 1, "fields": "id", "token": key}))
    except requests.RequestException as exc:
        return _network_error(exc)
    if r.status_code == 200:
        return CheckResult(True, "Clave válida")
    if r.status_code in (401, 403):
        return CheckResult(False, "Freesound rechazó la clave")
    if r.status_code == 429:
        return CheckResult(True, "Clave válida (límite de uso alcanzado por ahora)")
    return CheckResult(False, f"Respuesta inesperada de Freesound ({r.status_code})")

# Modelos de Groq que no sirven para escribir texto (voz, moderación…).
_GROQ_NON_CHAT = ("whisper", "guard", "tts", "playai", "distil", "prompt-guard")


def groq_keys() -> list[str]:
    """Claves de Groq (varias separadas por comas): las de Ajustes o GROQ_API_KEY del entorno / .env.

    Varias claves sirven de RESPALDO (si una se revoca o falla, se usa la siguiente); las de una
    misma cuenta comparten el mismo límite gratuito.
    """
    raw = str(config.app.get("groq_api_key", "") or os.environ.get("GROQ_API_KEY", ""))
    return list(dict.fromkeys(k.strip() for k in raw.replace("\n", ",").split(",") if k.strip()))


def groq_key() -> str:
    keys = groq_keys()
    return keys[0] if keys else ""


def check_groq(key: str) -> tuple[CheckResult, list[str]]:
    """Verifica la clave y devuelve los modelos de texto disponibles."""
    if not key:
        return CheckResult(False, "Falta la clave"), []
    try:
        r = _get("https://api.groq.com/openai/v1/models", {"Authorization": f"Bearer {key}"})
    except requests.RequestException as exc:
        return _network_error(exc), []
    if r.status_code in (401, 403):
        return CheckResult(False, "Groq rechazó la clave"), []
    if r.status_code != 200:
        return CheckResult(False, f"Respuesta inesperada de Groq ({r.status_code})"), []
    try:
        ids = [m.get("id", "") for m in r.json().get("data", []) if m.get("active", True)]
    except ValueError:
        ids = []
    models = sorted(i for i in ids if i and not any(t in i.lower() for t in _GROQ_NON_CHAT))
    return CheckResult(True, f"Clave válida · {len(models)} modelos"), models


def _ollama_executable() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        "/usr/local/bin/ollama",
        "/opt/homebrew/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
    ]
    return next((c for c in candidates if os.path.isfile(c)), None)


def start_ollama(root: str, wait_seconds: float = 12.0) -> CheckResult:
    """Arranca «ollama serve» en segundo plano (sin ventana) y espera a que responda."""
    if check_ollama(root, "").ok:
        return CheckResult(True, "Ollama ya estaba en marcha")
    executable = _ollama_executable()
    if not executable:
        return CheckResult(False, "No encuentro Ollama instalado. Descárgalo de ollama.com.")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([executable, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=flags,
                     start_new_session=os.name != "nt", close_fds=True)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        time.sleep(0.6)
        if check_ollama(root, "").ok or "no tiene modelos" in check_ollama(root, "").message:
            return CheckResult(True, "Ollama iniciado")
    return CheckResult(False, "Ollama no arrancó a tiempo. Ábrelo desde el menú Inicio.")


def check_ollama(root: str, model: str) -> CheckResult:
    try:
        r = requests.get(f"{root.rstrip('/')}/api/tags", timeout=(2, 4))
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return CheckResult(False, "Ollama no responde. Ábrelo o ejecuta «ollama serve».")
    if not models:
        return CheckResult(False, "Ollama funciona pero no tiene modelos. Ejecuta «ollama pull llama3.1:8b».")
    if model and model not in models:
        return CheckResult(False, f"El modelo «{model}» no está instalado en Ollama")
    return CheckResult(True, f"Conectado · {len(models)} modelos")
