"""Splicer: crea videos 16:9 a partir de tu guion y sácales versiones 9:16.

Solo herramientas gratuitas:
  - Guion y referencias: Ollama (local)
  - Clips: Pexels, Pixabay o Coverr (claves gratuitas)
  - Voz: Edge TTS
  - Subtítulos: Edge o Whisper (local)
  - Música: biblioteca local

Ejecutar:  Splicer.bat   (o: streamlit run webui/Main.py)
"""

import html
import json
import os
import shutil
import sys
import time
from pathlib import Path

import requests
import streamlit as st

root_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if root_dir in sys.path:
    sys.path.remove(root_dir)
sys.path.insert(0, root_dir)

from app.config import config  # noqa: E402
from app.models import const  # noqa: E402
from app.models.schema import VideoAspect, VideoConcatMode, VideoParams  # noqa: E402
from app.services import bgm as bgm_service  # noqa: E402
from app.services import exporter, key_check, llm, modal_voice, render_check, shorts, voice, webui_task  # noqa: E402
from app.services import freesound_music, vertical_shorts  # noqa: E402
from app.services import state as sm  # noqa: E402
from app.utils import utils  # noqa: E402
from webui import media_server  # noqa: E402

st.set_page_config(page_title="Splicer", page_icon=str(Path(__file__).with_name("splicer-icon.png")), layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(
    f"<style>{Path(__file__).with_name('splicer.css').read_text(encoding='utf-8-sig')}</style>",
    unsafe_allow_html=True,
)

LOGO_SVG = ("<svg class='sp-logo' width='26' height='26' viewBox='0 0 64 64' aria-hidden='true'>"
            "<rect x='6' y='15' width='52' height='34' rx='6' fill='none' stroke='currentColor' stroke-width='5'></rect>"
            "<rect x='27' y='8' width='14' height='48' rx='3' fill='var(--accent)'></rect></svg>")
WORDS_PER_MINUTE = 150  # ritmo medio de narración en español con Edge TTS
FREE_SOURCES = {"pexels": "Pexels", "pixabay": "Pixabay", "coverr": "Coverr"}
# Opciones del selector: los tres bancos o «Todas» (busca en los que tengan clave y mezcla).
SOURCE_CHOICES = {"mix": "Todas (más variedad)", **FREE_SOURCES, "art": "Arte (museos)"}
SECTIONS = [("video", "Video 16:9"), ("shorts", "Shorts 9:16"),
            ("library", "Biblioteca"), ("settings", "Ajustes")]
# Fases que publica el motor (generation_progress) → pasos de la barra de proceso.
PIPELINE = [
    ("Guion", {"script"}),
    ("Referencias", {"terms"}),
    ("Voz", {"audio"}),
    ("Subtítulos", {"subtitle"}),
    ("Clips", {"materials", "downloading", "verifying"}),
    ("Render", {"rendering"}),
]
POSITIONS = {"bottom": "Abajo", "center": "Centro", "top": "Arriba"}
SUBTITLE_ANIMATIONS = {"pop_spring": "Rebote al aparecer", "none": "Sin animación"}
LANGS = {"es-": "Español", "en-": "Inglés", "fr-": "Francés", "de-": "Alemán", "ko-": "Coreano",
         "pt-": "Portugués", "it-": "Italiano", "ja-": "Japonés", "zh-": "Chino",
         "todos": "Todos los idiomas"}
DEFAULT_LANG = "en-"
# Frase de muestra para «Escuchar» cuando aún no hay guion.
SAMPLE_TEXT = {"es-": "Hola, así suena esta voz.", "en-": "Hi, this is how this voice sounds.",
               "fr-": "Bonjour, voici comment sonne cette voix.", "de-": "Hallo, so klingt diese Stimme.",
               "ko-": "안녕하세요, 이 목소리는 이렇게 들립니다.", "pt-": "Olá, é assim que esta voz soa.",
               "it-": "Ciao, ecco come suona questa voce.", "ja-": "こんにちは、この声はこのように聞こえます。",
               "zh-": "你好，这就是这个声音的样子。"}
# Voz por defecto de cada idioma (Edge TTS, gratis).
PREFERRED_VOICE = {"es-": "es-MX-Jorge", "en-": "en-US-Andrew", "fr-": "fr-FR-Henri", "de-": "de-DE-Conrad",
                   "ko-": "ko-KR-InJoon", "pt-": "pt-BR-Antonio", "it-": "it-IT-Diego",
                   "ja-": "ja-JP-Keita", "zh-": "zh-CN-Yunxi"}
# Fuente de subtítulos que tiene los caracteres de cada idioma.
FONT_FOR_LANG = {"ja-": "MicrosoftYaHeiBold.ttc", "zh-": "MicrosoftYaHeiBold.ttc", "ko-": "malgunbd.ttf"}
DEFAULT_FONT = "BeVietnamPro-Bold.ttf"
# Idioma que se pide a Ollama al escribir el guion.
SCRIPT_LANGUAGE = {"es-": "Spanish", "en-": "English", "fr-": "French", "de-": "German", "ko-": "Korean",
                   "pt-": "Portuguese", "it-": "Italian", "ja-": "Japanese", "zh-": "Chinese"}
DRAFT_FILE = os.path.join(utils.storage_dir("drafts", create=True), "borrador.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def esc(text) -> str:
    return html.escape(str(text))


def md(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def play_video(path: str):
    """Reproductor que sirve el archivo por trozos: st.video(ruta) lo carga entero en memoria
    y con videos grandes se queda cargando sin fin."""
    if not path or not os.path.isfile(path):
        st.video(path)
        return
    host = (st.context.headers.get("Host") or "127.0.0.1").rsplit(":", 1)[0] or "127.0.0.1"
    st.video(media_server.url_for(path, browser_host=host))


def save_settings(section: str, changes: dict):
    target = config.ui if section == "ui" else config.app
    config.update_config_values_nonblocking(target, changes)
    config.try_save_config()


@st.cache_data(ttl=20, show_spinner=False)
def ollama_models(root: str) -> list[str] | None:
    """Modelos instalados en Ollama; None si Ollama no responde."""
    try:
        response = requests.get(f"{root}/api/tags", timeout=2)
        response.raise_for_status()
        return sorted(m["name"] for m in response.json().get("models", []))
    except Exception:
        return None


def ollama_root(base_url: str | None = None) -> str:
    base = base_url or config.app.get("ollama_base_url") or config.get_default_ollama_base_url()
    return config.prefer_ipv4_loopback(base).rstrip("/").removesuffix("/v1")


@st.cache_data(ttl=20, show_spinner=False)
def ollama_status(root: str, model: str):
    return key_check.check_ollama(root, model)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_groq_check(key: str):
    return key_check.check_groq(key)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_key_check(provider: str, key: str):
    """Verificación de una clave guardada; se repite como mucho una vez por hora."""
    return key_check.CHECKS[provider](key)


@st.cache_data(show_spinner=False)
def edge_voices() -> list[str]:
    return voice.get_all_azure_voices()


LANGUAGE_NAMES = {
    "en": "Inglés", "fr": "Francés", "de": "Alemán", "ko": "Coreano", "es": "Español", "pt": "Portugués",
    "it": "Italiano", "ja": "Japonés", "zh": "Chino", "ar": "Árabe", "nl": "Neerlandés", "ru": "Ruso",
    "tr": "Turco", "pl": "Polaco", "sv": "Sueco", "da": "Danés", "nb": "Noruego", "fi": "Finés", "el": "Griego",
    "he": "Hebreo", "hi": "Hindi", "id": "Indonesio", "ms": "Malayo", "th": "Tailandés", "vi": "Vietnamita",
    "uk": "Ucraniano", "cs": "Checo", "hu": "Húngaro", "ro": "Rumano", "bg": "Búlgaro", "hr": "Croata",
    "sk": "Eslovaco", "sl": "Esloveno", "sr": "Serbio", "ca": "Catalán", "gl": "Gallego", "fil": "Filipino",
    "fa": "Persa", "ur": "Urdu", "bn": "Bengalí", "ta": "Tamil", "te": "Telugu", "sw": "Suajili",
    "af": "Afrikáans", "zu": "Zulú", "ga": "Irlandés", "cy": "Galés", "is": "Islandés", "et": "Estonio",
    "lv": "Letón", "lt": "Lituano", "mt": "Maltés",
}
REGION_NAMES = {
    "US": "EE. UU.", "GB": "Reino Unido", "AU": "Australia", "CA": "Canadá", "IN": "India", "IE": "Irlanda",
    "NZ": "Nueva Zelanda", "ZA": "Sudáfrica", "PH": "Filipinas", "SG": "Singapur", "KE": "Kenia", "NG": "Nigeria",
    "HK": "Hong Kong", "TZ": "Tanzania", "FR": "Francia", "BE": "Bélgica", "CH": "Suiza", "DE": "Alemania",
    "AT": "Austria", "KR": "Corea del Sur", "ES": "España", "MX": "México", "AR": "Argentina", "CO": "Colombia",
    "CL": "Chile", "PE": "Perú", "VE": "Venezuela", "US-es": "EE. UU.", "BR": "Brasil", "PT": "Portugal",
    "IT": "Italia", "JP": "Japón", "CN": "China continental", "TW": "Taiwán", "NL": "Países Bajos",
    "SA": "Arabia Saudí", "EG": "Egipto", "AE": "Emiratos", "MA": "Marruecos", "RU": "Rusia",
}
# Acento principal de cada idioma: va primero en la lista.
MAIN_REGION = {"en": "US", "fr": "FR", "de": "DE", "ko": "KR", "es": "MX", "pt": "BR", "it": "IT",
               "ja": "JP", "zh": "CN"}


def _voice_parts(name: str):
    parts = name.split("-")
    if len(parts) < 4:
        return None
    lang, region = parts[0], parts[1]
    raw = parts[2]
    return {
        "lang": lang, "region": region,
        "person": raw.replace("MultilingualNeural", "").replace("Neural", ""),
        "multi": "Multilingual" in raw,
        "gender": "mujer" if parts[-1] == "Female" else "hombre",
    }


def language_label(name: str) -> str:
    """«Inglés (EE. UU.)» a partir de «en-US-…»."""
    info = _voice_parts(name)
    if not info:
        return name
    language = LANGUAGE_NAMES.get(info["lang"], info["lang"])
    return f"{language} ({REGION_NAMES.get(info['region'], info['region'])})"


@st.cache_data(ttl=60, show_spinner=False)
def modal_library(path: str, has_connection: bool) -> list:
    return modal_voice.list_voices(path) if has_connection else []


def modal_voices() -> dict:
    """{voice_name: LibraryVoice} de la biblioteca de VideoForge (solo si hay código de conexión)."""
    voices = modal_library(str(modal_voice.library_dir()), modal_voice.connection() is not None)
    return {v.voice_name: v for v in voices}


def voice_label(name: str) -> str:
    # "en-US-AndrewMultilingualNeural-Male" -> "Inglés (EE. UU.) · Andrew · hombre · ★ multilingüe"
    cloned = modal_voices().get(name)
    if cloned:
        language = LANGUAGE_NAMES.get(cloned.language, cloned.language)
        return f"{language} · {cloned.name} · {cloned.gender} · ☁ clonada (Modal)"
    info = _voice_parts(name)
    if not info:
        return name
    extra = " · ★ multilingüe" if info["multi"] else ""
    return f"{language_label(name)} · {info['person']} · {info['gender']}{extra}"


def voice_sort_key(name: str):
    """Agrupa por idioma; dentro, acento principal primero y voces multilingües antes."""
    info = _voice_parts(name)
    if not info:
        return ("~", 1, 1, name)
    language = LANGUAGE_NAMES.get(info["lang"], info["lang"])
    main = 0 if MAIN_REGION.get(info["lang"]) == info["region"] else 1
    return (language, main, REGION_NAMES.get(info["region"], info["region"]), 0 if info["multi"] else 1,
            info["person"])


def fmt_minutes(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def split_for_terms(script: str, words_per_chunk: int = 220) -> list[str]:
    """Divide el guion en tramos para pedir referencias en orden narrativo."""
    paragraphs = [p.strip() for p in script.split("\n") if p.strip()]
    chunks, current = [], []
    for paragraph in paragraphs:
        current.append(paragraph)
        if sum(len(p.split()) for p in current) >= words_per_chunk:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


def source_keys(source: str) -> list[str]:
    return [k for k in config.app.get(f"{source}_api_keys", []) if k]


def clip_source_controls(prefix: str):
    """Fuente de clips e interruptor de la NASA a mano, en la página del video (lo mismo que en Ajustes)."""
    source = config.app.get("video_source", "pexels")
    source = source if source in SOURCE_CHOICES else "pexels"
    nasa_on = bool(config.app.get("nasa_images", True))
    st.session_state.setdefault(f"{prefix}_source", source)
    st.session_state.setdefault(f"{prefix}_nasa", nasa_on)

    def save_source():
        value = st.session_state[f"{prefix}_source"]
        _persist({"video_source": value})
        st.session_state["set_source"] = value

    def save_nasa():
        value = st.session_state[f"{prefix}_nasa"]
        _persist({"nasa_images": value})
        st.session_state["set_nasa"] = value

    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    c1.selectbox("Clips de", list(SOURCE_CHOICES), format_func=SOURCE_CHOICES.get, key=f"{prefix}_source",
                 on_change=save_source,
                 help="Todas: Pexels + Pixabay + Coverr (y la NASA si está activada). "
                      "Arte: solo obras de museos.")
    c2.toggle("Imágenes de la NASA", key=f"{prefix}_nasa", on_change=save_nasa,
              disabled=st.session_state[f"{prefix}_source"] != "mix",
              help="Fotos reales del espacio con zoom lento. Apágalo en videos de animales u otros temas.")


def missing_requirements() -> list[str]:
    problems = []
    if config.app.get("llm_provider") == "groq":
        if not key_check.groq_key():
            problems.append("Añade tu clave gratuita de Groq en **Ajustes** (o elige Ollama).")
    elif not config.app.get("ollama_model_name"):
        problems.append("Elige un modelo de Ollama en **Ajustes**.")
    source = config.app.get("video_source", "pexels")
    if source == "art":
        pass                     # Met y Art Institute of Chicago no piden clave
    elif source == "mix":
        if not any(source_keys(s) for s in FREE_SOURCES):
            problems.append("Añade al menos una clave gratuita de Pexels, Pixabay o Coverr en **Ajustes**.")
    elif source not in FREE_SOURCES:
        problems.append("Elige Pexels, Pixabay o Coverr como banco de clips en **Ajustes**.")
    elif not source_keys(source):
        problems.append(f"Añade tu clave gratuita de {FREE_SOURCES[source]} en **Ajustes**.")
    return problems


def ensure_font(name: str) -> bool:
    """Copia una fuente del sistema (p. ej. Malgun Gothic para coreano) a la carpeta de fuentes."""
    target = os.path.join(utils.font_dir(), name)
    if os.path.isfile(target):
        return True
    system = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
    if not os.path.isfile(system):
        return False
    try:
        shutil.copy2(system, target)
        return True
    except OSError:
        return False


def eyebrow(text: str):
    md(f"<div class='sp-eyebrow'>{esc(text)}</div>")


def page_head(label: str, title: str):
    with st.container(key="pagehead"):
        eyebrow(label)
        md(f"<h1 class='sp-title'>{esc(title)}</h1>")


def value_row(label: str, value: str):
    md(f"<div class='sp-row'><span>{esc(label)}</span><span class='v'>{esc(value)}</span></div>")


def subtitle_preview(text: str, color: str, stroke: str, size: int, position: str) -> str:
    # El video final mide 1080 px de alto; la vista previa escala el tamaño real.
    px = max(11, int(size * 0.30))
    spot = {"bottom": "bottom: 9%", "center": "top: 50%; transform: translateY(-50%)",
            "top": "top: 9%"}[position]
    shadow = ", ".join(f"{x}px {y}px 0 {stroke}" for x in (-1, 1) for y in (-1, 1))
    return (f"<div class='sp-preview'><span class='tag'>VISTA PREVIA · SUBTÍTULOS</span>"
            f"<span class='sub' style='{spot}; color: {color}; font-size: {px}px; "
            f"text-shadow: {shadow};'>{esc(text)}</span></div>")


PHASE_TEXT = {
    "queued": "En cola, empieza en un momento…",
    "preparing": "Preparando el trabajo…",
    "script": "Escribiendo el guion con Ollama…",
    "terms": "Buscando referencias visuales con Ollama",
    "audio": "Generando la voz…",
    "subtitle": "Creando los subtítulos…",
    "materials": "Buscando y descargando clips…",
    "downloading": "Descargando clips…",
    "verifying": "Comprobando los clips descargados…",
    "rendering": "Montando y renderizando el video…",
    "cancelling": "Cancelando… deteniendo el trabajo y borrando temporales",
}
FAILED_STAGE_TEXT = {"script": "el guion", "terms": "las referencias", "audio": "la voz", "subtitle": "los subtítulos",
                     "materials": "los clips", "video": "el render", "preflight": "la comprobación inicial",
                     "pipeline": "el proceso", "webui_worker": "el proceso"}


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 \
        else f"{seconds // 60}:{seconds % 60:02d}"


def progress_card(task: dict) -> str:
    state = task.get("state")
    pct = max(0.0, min(100.0, float(task.get("progress") or 0)))
    activity = task.get("generation_activity") or {}
    phase = activity.get("phase", "queued")
    started = task.get("generation_started_at") or task.get("generation_submitted_at") or time.time()
    elapsed = time.time() - float(started)
    subject = task.get("video_subject") or "Tu video"
    if state == const.TASK_STATE_COMPLETE:
        pct, css, title = 100.0, "done", "Video listo"
        line = f"Terminado en {_clock(elapsed)}"
        if task.get("export_dir"):
            line += f" · guardado en {task['export_dir']}"
        eta = ""
    elif state == const.TASK_STATE_FAILED and task.get("failed_stage") == "cancelled":
        css, title = "cancelled", "Video cancelado"
        line = "Lo cancelaste. Los clips descargados quedan en caché para la próxima vez."
        eta = ""
    elif state == const.TASK_STATE_FAILED:
        css, title = "failed", "Algo falló"
        stage = FAILED_STAGE_TEXT.get(task.get("failed_stage", ""), task.get("failed_stage", "?"))
        line = f"Falló en {stage}: {task.get('error', '')}"
        eta = ""
    else:
        css, title = "running", "Generando"
        line = PHASE_TEXT.get(phase, "Trabajando…")
        if activity.get("detail"):
            line += f" · {activity['detail']}"
        if phase in ("materials", "downloading") and 40 <= pct <= 50:
            line += f" · {(pct - 40) * 10:.0f}% de los clips"
        if phase == "rendering" and pct > 50:
            line += f" · {(pct - 50) * 2:.0f}%"
        eta = f" · quedan ≈ {_clock(elapsed * (100 - pct) / pct)}" if pct >= 8 else ""
    return (f"<div class='sp-progress {css}'>"
            f"<div class='head'><div><div class='k'>{esc(title)}</div><div class='t'>{esc(subject)}</div></div>"
            f"<div class='pct'>{pct:.0f}%</div></div>"
            f"<div class='bar'><div class='fill' style='width:{pct:.1f}%'></div></div>"
            f"<div class='line'><span>{esc(line)}</span><span class='time'>{_clock(elapsed)} transcurrido{esc(eta)}</span></div>"
            f"{pipeline_html(task)}</div>")


def clear_task():
    st.session_state.pop("video_task", None)
    st.query_params.pop("task", None)


def pipeline_html(task: dict | None) -> str:
    state = (task or {}).get("state")
    phase = ((task or {}).get("generation_activity") or {}).get("phase", "")
    failed_stage = (task or {}).get("failed_stage") or ""
    active = next((i for i, (_, phases) in enumerate(PIPELINE) if phase in phases), -1)
    if task is not None and active == -1 and phase in ("queued", "preparing"):
        active = 0
    if state == const.TASK_STATE_COMPLETE:
        active = len(PIPELINE)
    cells = []
    for i, (name, phases) in enumerate(PIPELINE):
        css, mark = "", f"{i + 1:02d}"
        if task is None:
            pass
        elif state == const.TASK_STATE_FAILED and (failed_stage in phases or i == active):
            css, mark = "failed", f"{i + 1:02d} · error"
        elif i < active:
            css, mark = "done", f"{i + 1:02d} ✓"
        elif i == active:
            css, mark = "active", f"{i + 1:02d} · {float(task.get('progress') or 0):.0f}%"
        cells.append(f"<div class='step {css}' role='listitem'><span class='n'>{mark}</span>"
                     f"<span class='name'>{name}</span></div>")
    return f"<div class='sp-pipeline' role='list' aria-label='Proceso'>{''.join(cells)}</div>"


def load_draft() -> dict:
    try:
        with open(DRAFT_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def go(section: str):
    st.session_state["section"] = section


def refresh_ollama():
    ollama_models.clear()
    ollama_status.clear()


def open_folder(path: str):
    if not exporter.open_folder(path):
        st.session_state["folder_msg"] = f"No encuentro la carpeta: {path}"


def open_video_folder(final_video: str, topic: str):
    """Abre la carpeta legible del video; si aún no se exportó (videos antiguos), lo exporta."""
    folder = exporter.folder_for(topic or Path(final_video).parent.name[:8], os.path.getmtime(final_video))
    if not folder.exists():
        task_id = Path(final_video).parent.name
        folder = exporter.export_task(task_id, [final_video], topic) or Path(final_video).parent
    open_folder(str(folder))


def folder_notice():
    if st.session_state.get("folder_msg"):
        st.warning(st.session_state.pop("folder_msg"))


def start_ollama():
    result = key_check.start_ollama(ollama_root())
    refresh_ollama()
    st.session_state["ollama_start_msg"] = result.message


# Estado inicial: sección y borrador guardado.
st.session_state.setdefault("section", "video")
if "video_task" not in st.session_state and st.query_params.get("task"):
    st.session_state["video_task"] = st.query_params["task"]
if "draft_loaded" not in st.session_state:
    draft = load_draft()
    st.session_state.setdefault("subject", draft.get("subject", ""))
    st.session_state.setdefault("script", draft.get("script", ""))
    st.session_state["draft_loaded"] = True


# ---------------------------------------------------------------------------
# Menú lateral
# ---------------------------------------------------------------------------

def nav_panel():
    with st.container(key="navpanel"):
        md(f"<div class='sp-brand'>{LOGO_SVG}Splicer</div>")
        for key, label in SECTIONS:
            st.button(label, key=f"nav_{key}", on_click=go, args=(key,),
                      type="primary" if st.session_state["section"] == key else "tertiary",
                      use_container_width=True)
        with st.container(key="navstatus"):
            models = ollama_models(ollama_root())
            model_name = config.app.get("ollama_model_name", "")
            if models is None:
                ollama = ("off", "No responde", "")
            elif not model_name or model_name not in models:
                ollama = ("warn", "Elige un modelo", "")
            else:
                ollama = ("ok", model_name, "")
            if config.app.get("llm_provider") == "groq":
                gkey = key_check.groq_key()
                gres = next((r for r, _ in (cached_groq_check(k) for k in key_check.groq_keys()) if r.ok),
                            cached_groq_check(gkey)[0] if gkey else None)
                gmodel = config.app.get("groq_model_name") or "openai/gpt-oss-120b"
                groq_row = (("ok", f"Groq · {gmodel}", "en uso") if gres and gres.ok else
                            ("off", "Groq · clave no válida" if gkey else "Groq · sin clave", "en uso"))
                ai_rows = [groq_row, (ollama[0], f"Ollama · {ollama[1]}", "respaldo")]
            else:
                ai_rows = [(ollama[0], f"Ollama · {ollama[1]}", "en uso")]
            active = config.app.get("video_source", "pexels")
            clip_rows = []
            for provider, name in FREE_SOURCES.items():
                keys = source_keys(provider)
                if keys and f"check_{provider}" not in st.session_state:
                    # Una verificación por sesión de cada clave guardada.
                    st.session_state[f"check_{provider}"] = cached_key_check(provider, keys[0])
                check = st.session_state.get(f"check_{provider}")
                tag = "en uso" if provider == active or (active == "mix" and keys) else ""
                if not keys:
                    clip_rows.append(("off", f"{name} · sin clave", tag))
                elif check is None:
                    clip_rows.append(("warn", f"{name} · sin verificar", tag))
                elif check.ok:
                    clip_rows.append(("ok", f"{name} · válida", tag))
                else:
                    clip_rows.append(("off", f"{name} · no válida", tag))
            # Bancos sin clave: la NASA (dentro de «Todas», con su interruptor) y los museos («Arte»).
            if active == "mix":
                nasa_on = bool(config.app.get("nasa_images", True))
                clip_rows.append(("ok" if nasa_on else "off", "NASA · imágenes",
                                  "en uso" if nasa_on else "apagada"))
            elif active == "art":
                clip_rows += [("ok", "Met · obras", "en uso"), ("ok", "Art Institute Chicago", "en uso"),
                              ("ok" if config.app.get("smithsonian_api_key") else "off",
                               "Smithsonian" if config.app.get("smithsonian_api_key") else "Smithsonian · sin clave",
                               "en uso" if config.app.get("smithsonian_api_key") else "")]

            def rows(items):
                return "".join(
                    f"<div class='row'><span><span class='sp-dot {dot}'></span>{esc(text)}</span>"
                    + (f"<span class='sp-tag'>{esc(tag)}</span>" if tag else "") + "</div>"
                    for dot, text, tag in items)

            md("<div class='sp-status'>"
               "<div class='group'>IA</div>" + rows(ai_rows)
               + "<div class='group'>CLIPS</div>" + rows(clip_rows)
               + "<div class='group'>VOZ</div>" + rows([("ok", "Edge TTS · gratis", "")])
               + "</div>")
            if models is None:
                st.button("Iniciar Ollama", key="nav_start_ollama", on_click=start_ollama,
                          use_container_width=True)


# ---------------------------------------------------------------------------
# Video 16:9
# ---------------------------------------------------------------------------

def video_page():
    with st.container(key="pagehead"):
        head_l, head_r = st.columns([5, 2], vertical_alignment="bottom")
        with head_l:
            eyebrow("NUEVO VIDEO · 1920×1080")
            subject = st.text_input("Título del video", key="subject", placeholder="Título del video",
                                    label_visibility="collapsed")
        save_col, gen_col = head_r.columns([1, 1.1])

    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True, key="card_script"):
            with st.container(key="scripthead"):
                h_l, h_r = st.columns([3, 2], vertical_alignment="center")
                mode = h_l.segmented_control("Origen del guion", ["Mi guion", "Escribir con IA"],
                                             default="Mi guion", key="mode",
                                             label_visibility="collapsed")
                meta = h_r.empty()
            paragraphs = 6
            if mode == "Escribir con IA":
                with st.container(key="aiopts"):
                    a_l, a_r = st.columns([3, 2], vertical_alignment="bottom")
                    with a_l:
                        value_row("Longitud", f"{st.session_state.get('paragraphs', 6)} párrafos")
                        paragraphs = st.slider("Longitud (párrafos)", 1, 10, 6, key="paragraphs",
                                               label_visibility="collapsed",
                                               help="Para videos de 15–20 min es mejor pegar tu guion.")
                    if a_r.button("Escribir con Ollama", disabled=not subject,
                                  use_container_width=True):
                        with st.spinner("Ollama está escribiendo…"):
                            try:
                                st.session_state["script"] = llm.generate_script_with_fallback(
                                    video_subject=subject, paragraph_number=paragraphs,
                                    language=SCRIPT_LANGUAGE.get(st.session_state.get("voice_lang_pick", ""), ""))
                            except Exception as exc:
                                st.error(f"No se pudo generar el guion: {exc}")
            with st.container(key="scriptbody"):
                script = st.text_area(
                    "Guion", height=380, key="script", label_visibility="collapsed",
                    placeholder="Pega tu guion completo. Separa las ideas en párrafos: "
                                "cada párrafo se ilustra con sus propios clips.")
            words = len(script.split())
            meta.markdown(
                f"<div class='sp-meta' style='text-align:right'>{words:,} palabras · ≈ "
                f"{fmt_minutes(words / WORDS_PER_MINUTE * 60)}</div>".replace(",", "."),
                unsafe_allow_html=True)
            with st.container(key="scriptfoot"):
                current = sm.state.get_task(st.session_state["video_task"]) if st.session_state.get("video_task") else None
                terms = (current or {}).get("chunk_terms") or (current or {}).get("terms") or []
                if terms:
                    chips = "".join(f"<span class='sp-chip'>{esc(t)}</span>" for t in terms[:4])
                    more = (f"<span class='sp-chip muted'>+ {len(terms) - 4} más</span>"
                            if len(terms) > 4 else "")
                else:
                    tramos = len(webui_task.split_for_terms(script)) if script.strip() else 0
                    chips, more = f"<span class='sp-chip muted'>se buscan al generar · {tramos} tramos</span>", ""
                md(f"<div class='sp-chips'><span class='label'>Clips por tramo:</span>{chips}{more}</div>")
                clip_source_controls("vp")

    with right:
        sample = next((s.strip() for s in script.replace("\n", ". ").split(".") if s.strip()), "")
        sample = (sample[:46] + "…") if len(sample) > 46 else (sample or subject or "Así se verán tus subtítulos")
        if st.session_state.get("subs_on", True):
            md(subtitle_preview(sample, st.session_state.get("sub_color", "#FFFFFF"),
                                st.session_state.get("sub_stroke", "#000000"),
                                st.session_state.get("sub_size", 54),
                                st.session_state.get("sub_position", "bottom")))

        with st.container(border=True, key="card_1"):
            t_l, t_r = st.columns([3, 2], vertical_alignment="center")
            t_l.markdown("<div class='sp-card-title'>Voz</div>", unsafe_allow_html=True)
            listen = t_r.button("▶ Escuchar", key="listen", use_container_width=True)
            saved_lang = config.ui.get("voice_lang", DEFAULT_LANG)
            st.session_state.setdefault("voice_lang_pick", saved_lang if saved_lang in LANGS else DEFAULT_LANG)
            lang = st.selectbox("Idioma", list(LANGS), format_func=LANGS.get, key="voice_lang_pick",
                                on_change=lambda: save_settings(
                                    "ui", {"voice_lang": st.session_state["voice_lang_pick"]}))
            voices = edge_voices()
            filtered = sorted([v for v in voices if lang == "todos" or v.startswith(lang)] or voices,
                              key=voice_sort_key)
            cloned = [name for name, v in modal_voices().items()
                      if lang == "todos" or v.language == lang.rstrip("-")]
            filtered = sorted(cloned, key=lambda n: voice_label(n)) + filtered
            preferred = PREFERRED_VOICE.get(lang, "")
            default_voice = next((i for i, v in enumerate(filtered) if preferred and v.startswith(preferred)), 0)
            accents = len({v.split("-")[1] for v in filtered if v.count("-") >= 3})
            md(f"<div class='sp-row'><span>Voz</span><span class='v'>{len(filtered)} voces · "
               f"{accents} acento{'s' if accents != 1 else ''}</span></div>")
            voice_name = st.selectbox("Voz", filtered, index=default_voice, format_func=voice_label,
                                      key=f"voice_{lang}", label_visibility="collapsed")
            chosen_clone = modal_voices().get(voice_name)
            if chosen_clone:
                minutes = len(script.split()) / WORDS_PER_MINUTE
                engine_name = {"omnivoice": "OmniVoice", "qwen": "Qwen3-TTS"}[modal_voice.engine()]
                md(f"<div class='sp-meta'><span class='sp-dot warn'></span>Se genera en tu GPU de Modal "
                   f"({esc(engine_name)}) · ≈ {minutes:.0f} min de audio · ≈ "
                   f"${modal_voice.estimate_cost(len(script.split())):.2f}</div>")
            value_row("Velocidad", f"{st.session_state.get('rate', 1.0):.2f}×")
            voice_rate = st.slider("Velocidad", 0.8, 1.4, 1.0, 0.05, key="rate",
                                   label_visibility="collapsed")
            if listen and chosen_clone and chosen_clone.preview_path:
                st.audio(chosen_clone.preview_path)   # muestra guardada: no enciende la GPU
                listen = False
            if listen:
                sample_file = os.path.join(utils.storage_dir("temp", create=True), "splicer-preview.mp3")
                with st.spinner("Generando muestra…"):
                    if voice.tts((script or subject or SAMPLE_TEXT.get(lang, SAMPLE_TEXT[DEFAULT_LANG]))[:220],
                                 voice_name, voice_rate, sample_file):
                        st.audio(sample_file)

        with st.container(border=True, key="card_2"):
            music_files = bgm_service.list_bgm_files()
            md("<div class='sp-card-title'>Música de fondo<span class='meta'>sin copyright · Freesound CC0</span></div>")
            music_choice = st.selectbox(
                "Música", ["freesound", "random", "none", "file", "upload"], label_visibility="collapsed",
                format_func={"freesound": "Sin copyright (Freesound)",
                             "random": f"Aleatoria local · {len(music_files)} pistas", "none": "Sin música",
                             "file": "Elegir pista", "upload": "Subir mi pista"}.get,
                help="Freesound: solo pistas de dominio público (CC0), sin reclamos en YouTube. "
                     "Las pistas locales pueden tener derechos de autor.")
            bgm_file = ""
            bgm_query = ""
            if music_choice == "freesound":
                bgm_query = st.selectbox("Estilo", list(freesound_music.STYLES),
                                         format_func=freesound_music.STYLES.get, key="bgm_style",
                                         label_visibility="collapsed")
            elif music_choice == "file" and music_files:
                bgm_file = st.selectbox("Pista", music_files, format_func=os.path.basename,
                                        label_visibility="collapsed")
            elif music_choice == "upload":
                upload = st.file_uploader("Audio", type=["mp3", "wav", "m4a", "ogg"],
                                          label_visibility="collapsed")
                if upload is not None:
                    try:
                        bgm_file = bgm_service.save_bgm_upload(upload.name, upload)
                    except Exception as exc:
                        st.error(f"No se pudo usar ese audio: {exc}")
            if music_choice != "none":
                value_row("Volumen", f"{st.session_state.get('bgm_vol', 0.15) * 100:.0f}%")
                bgm_volume = st.slider("Volumen", 0.0, 1.0, 0.15, 0.05, key="bgm_vol",
                                       label_visibility="collapsed")
            else:
                bgm_volume = 0.0

        with st.expander("Estilo de subtítulos"):
            subtitles_on = st.toggle("Mostrar subtítulos", value=True, key="subs_on")
            wanted = FONT_FOR_LANG.get(lang, DEFAULT_FONT)
            font_ok = ensure_font(wanted)
            fonts = sorted(f for f in os.listdir(utils.font_dir()) if f.endswith((".ttf", ".ttc")))
            c1, c2 = st.columns(2)
            default_font = wanted if wanted in fonts else DEFAULT_FONT
            font_name = c1.selectbox("Fuente", fonts, index=fonts.index(default_font) if default_font in fonts else 0,
                                     key=f"font_{lang}", disabled=not subtitles_on,
                                     help="Se elige sola según el idioma de la voz.")
            if not font_ok:
                st.caption(f"No encuentro una fuente con caracteres de {LANGS.get(lang, lang)}: "
                           "los subtítulos podrían verse como cuadros.")
            position = c2.selectbox("Posición", list(POSITIONS), format_func=POSITIONS.get,
                                    key="sub_position", disabled=not subtitles_on)
            c1, c2, c3 = st.columns(3)
            font_size = c1.number_input("Tamaño", 30, 120, 54, key="sub_size", disabled=not subtitles_on)
            text_color = c2.color_picker("Texto", "#FFFFFF", key="sub_color", disabled=not subtitles_on)
            stroke_color = c3.color_picker("Borde", "#000000", key="sub_stroke", disabled=not subtitles_on)
            sub_animation = st.selectbox(
                "Animación", list(SUBTITLE_ANIMATIONS), format_func=SUBTITLE_ANIMATIONS.get,
                key="sub_animation", disabled=not subtitles_on,
                help="Cómo aparece cada frase. El rebote le da vida sin distraer.")

        with st.expander("Avanzado"):
            value_row("Duración máxima por clip", f"{st.session_state.get('clip_seconds', 6)} s")
            clip_seconds = st.slider("Duración máxima por clip (s)", 3, 15, 6, key="clip_seconds",
                                     label_visibility="collapsed",
                                     help="Clips más cortos = más ritmo. En videos largos, 5–8 s.")
            ai_terms = st.toggle("Referencias por tramo del guion (recomendado en videos largos)",
                                 value=True)

    problems = missing_requirements()
    ready = bool(subject.strip()) and not problems and bool(script.strip())
    if save_col.button("Guardar borrador", use_container_width=True):
        with open(DRAFT_FILE, "w", encoding="utf-8") as fh:
            json.dump({"subject": subject, "script": script}, fh, ensure_ascii=False)
        st.toast("Borrador guardado")
    generate = gen_col.button("Generar video", type="primary", key="generate", disabled=not ready,
                              use_container_width=True)
    for problem in problems:
        st.warning(problem)

    if generate:
        params = VideoParams(
            video_subject=subject.strip(), video_script=script.strip(), video_terms=None,
            paragraph_number=paragraphs, video_aspect=VideoAspect.landscape,
            video_source=config.app.get("video_source", "pexels"),
            video_concat_mode=VideoConcatMode.sequential, match_materials_to_script=True,
            video_clip_duration=clip_seconds, video_count=1,
            voice_name=voice_name, voice_rate=voice_rate,
            subtitle_enabled=subtitles_on, subtitle_position=position, font_name=font_name,
            font_size=int(font_size), text_fore_color=text_color, stroke_color=stroke_color,
            stroke_width=1.5, subtitle_animation=sub_animation,
            bgm_type=_bgm_type(music_choice, bgm_file),
            bgm_file=bgm_file, bgm_volume=bgm_volume, bgm_query=bgm_query,
            n_threads=max(2, (os.cpu_count() or 4) // 2),
        )
        task_id = webui_task.submit_generation(task_id=utils.get_uuid(), params=params,
                                               chunked_terms=ai_terms)
        st.session_state["video_task"] = task_id
        st.query_params["task"] = task_id      # sobrevive a recargar el navegador

    def _task_finished() -> bool:
        tid = st.session_state.get("video_task")
        t = sm.state.get_task(tid) if tid else None
        return bool(t) and t.get("state") in (const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED)

    # Solo se refresca mientras el video se genera: refrescar el video terminado reinicia el reproductor.
    panel_live = not _task_finished()

    @st.fragment(run_every=2 if panel_live else None)
    def task_panel():
        task_id = st.session_state.get("video_task")
        task = (sm.state.get_task(task_id) or None) if task_id else None
        if not task:
            md(pipeline_html(None))
            return
        state = task.get("state")
        if panel_live and state in (const.TASK_STATE_COMPLETE, const.TASK_STATE_FAILED):
            st.rerun(scope="app")   # recarga una vez la página para dejar el panel quieto
        if state == const.TASK_STATE_COMPLETE:
            md(progress_card(task))
            for path in task.get("videos") or []:
                play_video(path)
            export_dir = task.get("export_dir")
            folder = export_dir or os.path.dirname((task.get("videos") or [""])[0])
            md("<div class='sp-card-title' style='margin-top:4px'>Tu video está en esta carpeta</div>")
            st.code(folder, language=None)
            b1, b2, b3, _ = st.columns([1, 1, 1, 2])
            if folder:
                b1.button("Abrir carpeta", key="open_task_folder", type="primary", on_click=open_folder,
                          args=(folder,), use_container_width=True)
            b2.button("Crear shorts de este video →", key="task_to_shorts", on_click=pick_for_shorts,
                      args=((task.get("videos") or [""])[0],), use_container_width=True)
            b3.button("Nuevo video", key="task_new", on_click=clear_task, use_container_width=True)
            folder_notice()
        else:
            md(progress_card(task))
            if state == const.TASK_STATE_FAILED:
                st.button("Cerrar", key="task_close", on_click=clear_task)
            elif (task.get("generation_activity") or {}).get("phase") != "cancelling":
                with st.popover("Cancelar video"):
                    st.write("Se detendrá el video y se borrarán sus archivos temporales. "
                             "Los clips descargados se guardan para la próxima vez.")
                    st.button("Sí, cancelar", key="task_cancel", type="primary",
                              on_click=webui_task.cancel_generation, args=(task_id,))
        logs = webui_task.get_task_logs(task_id)
        if logs:
            with st.expander("Ver registro"):
                st.code("\n".join(logs[-40:]), language=None)

    task_panel()

    g_l, g_r = st.columns([4, 1], vertical_alignment="bottom")
    g_l.markdown("<div class='sp-section'>Tus videos</div>", unsafe_allow_html=True)
    g_r.button("Ver todos →", key="home_all_videos", on_click=go, args=("library",), use_container_width=True)
    video_gallery(6, "home")


# ---------------------------------------------------------------------------
# Shorts 9:16
# ---------------------------------------------------------------------------

SHORT_MODES = {"video": "Desde un video", "script": "Desde un guion", "reframe": "Reencuadrar rápido"}
# Posiciones pensadas para Shorts: abajo del todo lo tapa la interfaz de YouTube/TikTok.
SHORT_POSITIONS = {"center": "Centro", "safe": "Abajo · zona segura", "top": "Arriba",
                   "bottom": "Abajo del todo (lo tapa la interfaz)"}
SAFE_POSITION = 72.0     # % de alto para «zona segura»


def vertical_preview(text: str, color: str, stroke: str, size: int, position: str, title: str = "") -> str:
    """Teléfono 9:16 a escala: el video mide 1080 px de ancho y la vista previa ≈ 270 px."""
    px = max(8, int(size * 0.25))
    spot = {"bottom": "bottom: 5%", "top": "top: 5%", "center": "top: 50%; transform: translateY(-50%)",
            "safe": f"top: {SAFE_POSITION:.0f}%; transform: translateY(-{SAFE_POSITION:.0f}%)"}[position]
    shadow = ", ".join(f"{x}px {y}px 0 {stroke}" for x in (-1, 1) for y in (-1, 1))
    sub = (f"<span class='sub' style='{spot}; color: {color}; font-size: {px}px; text-shadow: {shadow};'>"
           f"{esc(text)}</span>") if text else ""
    return (f"<div class='sp-preview vertical'><span class='tag'>VISTA PREVIA · 9:16</span>"
            f"<div class='ui-top'>interfaz de Shorts</div>{sub}"
            f"<div class='rail'><i></i><i></i><i></i></div>"
            f"<div class='ttl'>{esc(title)}</div><div class='ui-bottom'>título · descripción</div></div>")


def short_source_picker() -> "shorts.SourceVideo | None":
    origin = st.segmented_control("Origen", ["Mis videos", "Subir un 16:9"], default="Mis videos",
                                  key="sv_src_origin", label_visibility="collapsed")
    if origin == "Subir un 16:9":
        upload = st.file_uploader("Video 16:9", type=["mp4", "mov", "mkv", "webm"], key="sv_upload",
                                  label_visibility="collapsed")
        srt_upload = st.file_uploader("Subtítulos .srt del video (necesarios)", type=["srt"], key="sv_upload_srt")
        if upload is None:
            return None
        folder = utils.storage_dir(os.path.join("shorts", "uploads"), create=True)
        path = os.path.join(folder, f"{utils.md5(upload.name + str(upload.size))}.mp4")
        if not os.path.exists(path):
            with open(path, "wb") as fh:
                fh.write(upload.getbuffer())
        srt_path = None
        if srt_upload is not None:
            srt_path = path.replace(".mp4", ".srt")
            with open(srt_path, "wb") as fh:
                fh.write(srt_upload.getbuffer())
        return shorts.SourceVideo(upload.name, path, None, srt_path, Path(upload.name).stem)
    sources = shorts.list_task_videos()
    if not sources:
        md("<div class='sp-empty'>Aún no hay videos. Crea uno en <b>Video 16:9</b>.</div>")
        return None
    wanted = st.session_state.get("shorts_source")
    index = next((i for i, s in enumerate(sources) if s.final_video == wanted), 0)
    return st.selectbox("Video", sources, index=index, format_func=lambda s: s.label, key="sv_src",
                        label_visibility="collapsed")


def short_voice_card(script: str) -> tuple[str, str, float]:
    with st.container(border=True, key="card_sv_voice"):
        t_l, t_r = st.columns([3, 2], vertical_alignment="center")
        t_l.markdown("<div class='sp-card-title'>Voz</div>", unsafe_allow_html=True)
        listen = t_r.button("▶ Escuchar", key="sv_listen", use_container_width=True)
        saved_lang = config.ui.get("voice_lang", DEFAULT_LANG)
        st.session_state.setdefault("sv_lang", saved_lang if saved_lang in LANGS else DEFAULT_LANG)
        lang = st.selectbox("Idioma", list(LANGS), format_func=LANGS.get, key="sv_lang")
        voices = edge_voices()
        filtered = sorted([v for v in voices if lang == "todos" or v.startswith(lang)] or voices,
                          key=voice_sort_key)
        cloned = [name for name, v in modal_voices().items()
                  if lang == "todos" or v.language == lang.rstrip("-")]
        filtered = sorted(cloned, key=lambda n: voice_label(n)) + filtered
        preferred = PREFERRED_VOICE.get(lang, "")
        default_voice = next((i for i, v in enumerate(filtered) if preferred and v.startswith(preferred)), 0)
        voice_name = st.selectbox("Voz", filtered, index=default_voice, format_func=voice_label,
                                  key=f"sv_voice_{lang}")
        value_row("Velocidad", f"{st.session_state.get('sv_rate', 1.0):.2f}×")
        rate = st.slider("Velocidad", 0.8, 1.4, 1.0, 0.05, key="sv_rate", label_visibility="collapsed")
        clone = modal_voices().get(voice_name)
        if listen and clone and clone.preview_path:
            st.audio(clone.preview_path)
        elif listen:
            sample_file = os.path.join(utils.storage_dir("temp", create=True), "splicer-preview.mp3")
            with st.spinner("Generando muestra…"):
                if voice.tts((script or SAMPLE_TEXT.get(lang, SAMPLE_TEXT[DEFAULT_LANG]))[:220],
                             voice_name, rate, sample_file):
                    st.audio(sample_file)
    return lang, voice_name, rate


def _bgm_type(choice: str, bgm_file: str) -> str:
    if choice == "none":
        return ""
    if choice == "freesound":
        return "freesound"
    return "custom" if bgm_file else "random"


def short_music_card() -> tuple[str, str, float, str]:
    with st.container(border=True, key="card_sv_music"):
        music_files = bgm_service.list_bgm_files()
        md("<div class='sp-card-title'>Música de fondo<span class='meta'>sin copyright · Freesound CC0</span></div>")
        choice = st.selectbox("Música", ["freesound", "random", "none", "file"], key="sv_music",
                              label_visibility="collapsed",
                              format_func={"freesound": "Sin copyright (Freesound)",
                                           "random": f"Aleatoria local · {len(music_files)} pistas",
                                           "none": "Sin música", "file": "Elegir pista"}.get)
        bgm_file = ""
        bgm_query = ""
        if choice == "freesound":
            bgm_query = st.selectbox("Estilo", list(freesound_music.STYLES), format_func=freesound_music.STYLES.get,
                                     key="sv_bgm_style", label_visibility="collapsed")
        elif choice == "file" and music_files:
            bgm_file = st.selectbox("Pista", music_files, format_func=os.path.basename, key="sv_music_file",
                                    label_visibility="collapsed")
        volume = 0.0
        if choice != "none":
            value_row("Volumen", f"{st.session_state.get('sv_bgm_vol', 0.15) * 100:.0f}%")
            volume = st.slider("Volumen", 0.0, 1.0, 0.15, 0.05, key="sv_bgm_vol", label_visibility="collapsed")
    return _bgm_type(choice, bgm_file), bgm_file, volume, bgm_query


def _set_plans(plans: list, origin: str, source_path: str = ""):
    st.session_state["sv_plans"] = [vars(p).copy() for p in plans]
    st.session_state["sv_plans_origin"] = origin
    st.session_state["sv_plans_source"] = source_path
    st.session_state["sv_plans_gen"] = st.session_state.get("sv_plans_gen", 0) + 1


def _clear_batch():
    st.session_state.pop("sv_batch", None)
    st.query_params.pop("batch", None)


def _cancel_batch(task_ids: list[str]):
    for task_id in task_ids:
        webui_task.cancel_generation(task_id)


def shorts_page():
    page_head("SHORTS · 1080×1920", "Shorts 9:16")
    mode = st.segmented_control("Modo", list(SHORT_MODES), format_func=SHORT_MODES.get, default="video",
                                key="sv_mode", label_visibility="collapsed") or "video"
    if mode == "reframe":
        md("<div class='sp-meta'>Convierte el 16:9 tal cual (recorte o fondo desenfocado), sin buscar clips "
           "nuevos. Es rápido, pero se ve el encuadre horizontal.</div>")
        reframe_section()
        return
    md("<div class='sp-meta'>" + (
        "Elige los mejores momentos de tu video: se reutiliza la voz original de ese tramo y se buscan "
        "<b>clips verticales nuevos</b> para cada short." if mode == "video" else
        "Pega un guion largo: la IA lo divide en varios shorts que se entienden solos y cada uno se genera "
        "en 9:16 con su voz, subtítulos y <b>clips verticales</b>.") + "</div>")

    left, right = st.columns([3, 2], gap="large")
    source = None
    topic = ""
    with left:
        with st.container(border=True, key="card_sv_origin"):
            if mode == "video":
                md("<div class='sp-card-title'>Video de origen</div>")
                source = short_source_picker()
                if source:
                    topic = source.topic
                    play_video(source.final_video)
                    if not source.srt_file:
                        st.warning("Este video no tiene subtítulos (.srt). Sin ellos no puedo saber qué se dice "
                                   "en cada tramo ni buscar clips para él.")
            else:
                md("<div class='sp-card-title'>Guion largo</div>")
                st.session_state.setdefault("sv_topic", st.session_state.get("subject", ""))
                topic = st.text_input("Tema", key="sv_topic", placeholder="Tema del video (ayuda a la IA)")
                main_script = st.session_state.get("script") or load_draft().get("script", "")
                if main_script and st.button("Usar el guion de Video 16:9", key="sv_use_script"):
                    st.session_state["sv_script"] = main_script
                # Streamlit borra el valor de un widget que no se dibuja: se guarda aparte al cambiar de modo.
                st.session_state.setdefault("sv_script", st.session_state.get("sv_script_keep", ""))
                long_script = st.text_area("Guion", key="sv_script", height=260, label_visibility="collapsed",
                                           placeholder="Pega aquí tu guion largo. La IA sacará varios shorts de él.")
                st.session_state["sv_script_keep"] = long_script
                words = len(long_script.split())
                md(f"<div class='sp-meta'>{words:,} palabras · ≈ "
                   f"{fmt_minutes(words / WORDS_PER_MINUTE * 60)}</div>".replace(",", "."))

            value_row("Número de shorts", str(st.session_state.get("sv_count", 5)))
            count = st.slider("Número de shorts", 1, 20, 5, key="sv_count", label_visibility="collapsed")
            lo, hi = st.session_state.get("sv_len", (30, 59))
            value_row("Duración de cada short", f"{lo}–{hi} s")
            min_len, max_len = st.slider("Duración", 15, 90, (30, 59), key="sv_len", label_visibility="collapsed")
            if mode == "video":
                use_ai = st.toggle("La IA elige los mejores momentos", value=True, key="sv_ai",
                                   help="Si la desactivas, los cortes se reparten a lo largo del video.")
                plan_clicked = st.button("Elegir momentos", key="sv_plan", use_container_width=True,
                                         disabled=not (source and source.srt_file))
                if plan_clicked:
                    with st.spinner("Buscando los mejores momentos…"):
                        try:
                            _set_plans(vertical_shorts.plan_from_video(source, count, min_len, max_len, use_ai),
                                       "video", source.final_video)
                        except Exception as exc:
                            st.error(f"No pude planificar los shorts: {exc}")
            else:
                plan_clicked = st.button("Dividir en shorts", key="sv_plan", use_container_width=True,
                                         disabled=len(long_script.split()) < 40)
                if plan_clicked:
                    with st.spinner("La IA está sacando los shorts del guion…"):
                        _set_plans(vertical_shorts.split_script(long_script, count, min_len, max_len, topic),
                                   "script")

        # Shorts planeados: se pueden revisar antes de generar.
        plans = st.session_state.get("sv_plans") or []
        stale = st.session_state.get("sv_plans_origin") != mode or (
            mode == "video" and source is not None and st.session_state.get("sv_plans_source") != source.final_video)
        if plans and not stale:
            gen = st.session_state.get("sv_plans_gen", 0)
            md(f"<div class='sp-section'>Shorts planeados · {len(plans)}</div>")
            for i, plan in enumerate(plans):
                with st.container(border=True, key=f"card_sv_plan_{gen}_{i}"):
                    c_l, c_r = st.columns([5, 1], vertical_alignment="center")
                    plan["title"] = c_l.text_input("Título", plan["title"], key=f"sv_t_{gen}_{i}",
                                                   label_visibility="collapsed")
                    plan["include"] = c_r.checkbox("Incluir", value=plan.get("include", True),
                                                   key=f"sv_on_{gen}_{i}")
                    if mode == "video":
                        md(f"<div class='sp-plan-meta'>{fmt_minutes(plan['start'])} → {fmt_minutes(plan['end'])}"
                           f" · {plan['end'] - plan['start']:.0f} s · voz original</div>")
                        st.caption(plan["script"])
                    else:
                        plan["script"] = st.text_area("Guion del short", plan["script"], key=f"sv_s_{gen}_{i}",
                                                      height=120, label_visibility="collapsed")
                        secs = len(plan["script"].split()) / vertical_shorts.WORDS_PER_SECOND
                        md(f"<div class='sp-plan-meta'>{len(plan['script'].split())} palabras · ≈ {secs:.0f} s</div>")
        elif plans and stale:
            plans = []

    with right:
        first = next((p for p in plans if p.get("include", True)), None) if plans else None
        sample = ""
        if first:
            sample = next((s.strip() for s in first["script"].split(".") if s.strip()), "")
            sample = (sample[:40] + "…") if len(sample) > 40 else sample
        if st.session_state.get("sv_subs_on", True):
            md(vertical_preview(sample or "Así se verán tus subtítulos",
                                st.session_state.get("sv_sub_color", "#FFFFFF"),
                                st.session_state.get("sv_sub_stroke", "#000000"),
                                st.session_state.get("sv_sub_size", 64),
                                st.session_state.get("sv_sub_position", "center"),
                                (first or {}).get("title", "")))
        else:
            md(vertical_preview("", "#fff", "#000", 64, "center", (first or {}).get("title", "")))

        if mode == "script":
            lang, voice_name, voice_rate = short_voice_card(first["script"] if first else "")
        else:
            lang, voice_name, voice_rate = config.ui.get("voice_lang", DEFAULT_LANG), "", 1.0
            with st.container(border=True, key="card_sv_voice_note"):
                md("<div class='sp-card-title'>Voz</div><div class='sp-meta'>Se usa la voz original del video, "
                   "con sus mismos subtítulos para cada tramo.</div>")
        bgm_type, bgm_file, bgm_volume, bgm_query = short_music_card()

        with st.expander("Estilo de subtítulos"):
            subtitles_on = st.toggle("Mostrar subtítulos", value=True, key="sv_subs_on")
            wanted = FONT_FOR_LANG.get(lang, DEFAULT_FONT)
            ensure_font(wanted)
            fonts = sorted(f for f in os.listdir(utils.font_dir()) if f.endswith((".ttf", ".ttc")))
            default_font = wanted if wanted in fonts else DEFAULT_FONT
            c1, c2 = st.columns(2)
            font_name = c1.selectbox("Fuente", fonts, key=f"sv_font_{lang}", disabled=not subtitles_on,
                                     index=fonts.index(default_font) if default_font in fonts else 0)
            position = c2.selectbox("Posición", list(SHORT_POSITIONS), format_func=SHORT_POSITIONS.get,
                                    key="sv_sub_position", disabled=not subtitles_on)
            c1, c2, c3 = st.columns(3)
            font_size = c1.number_input("Tamaño", 30, 140, 64, key="sv_sub_size", disabled=not subtitles_on)
            text_color = c2.color_picker("Texto", "#FFFFFF", key="sv_sub_color", disabled=not subtitles_on)
            stroke_color = c3.color_picker("Borde", "#000000", key="sv_sub_stroke", disabled=not subtitles_on)

        with st.expander("Avanzado"):
            value_row("Duración máxima por clip", f"{st.session_state.get('sv_clip_seconds', 4)} s")
            clip_seconds = st.slider("Duración máxima por clip (s)", 2, 10, 4, key="sv_clip_seconds",
                                     label_visibility="collapsed",
                                     help="En Shorts conviene más ritmo: 3–5 s por clip.")

        chosen = [p for p in plans if p.get("include", True) and p.get("script", "").strip()]
        problems = missing_requirements()
        for problem in problems:
            st.warning(problem)
        create = st.button(f"Generar {len(chosen)} short{'s' if len(chosen) != 1 else ''} 9:16" if chosen
                           else "Generar shorts 9:16", type="primary", key="sv_generate",
                           use_container_width=True, disabled=not chosen or bool(problems))
        if not plans:
            md("<div class='sp-meta'>Primero pulsa «" + ("Elegir momentos" if mode == "video" else "Dividir en shorts")
               + "» para ver y revisar los shorts.</div>")

    if create and chosen:
        base = VideoParams(
            video_subject=topic or "Shorts", video_script="", video_aspect=VideoAspect.portrait,
            video_source=config.app.get("video_source", "pexels"),
            video_concat_mode=VideoConcatMode.sequential, match_materials_to_script=True,
            video_clip_duration=clip_seconds, video_count=1,
            voice_name=voice_name or PREFERRED_VOICE.get(lang, "") or "en-US-AndrewNeural-Male",
            voice_rate=voice_rate,
            subtitle_enabled=subtitles_on,
            subtitle_position="custom" if position == "safe" else position,
            custom_position=SAFE_POSITION, font_name=font_name, font_size=int(font_size),
            text_fore_color=text_color, stroke_color=stroke_color, stroke_width=1.5,
            bgm_type=bgm_type, bgm_file=bgm_file, bgm_volume=bgm_volume, bgm_query=bgm_query,
            n_threads=max(2, (os.cpu_count() or 4) // 2),
        )
        items = [vertical_shorts.ShortPlan(p["title"], p["script"], p.get("start"), p.get("end")) for p in chosen]
        try:
            batch = vertical_shorts.submit_batch(items, base, topic or "Shorts",
                                                 source=source if mode == "video" else None)
            st.session_state["sv_batch"] = batch["id"]
            st.query_params["batch"] = batch["id"]
        except Exception as exc:
            st.error(f"No se pudieron poner en cola los shorts: {exc}")

    shorts_batch_panel()


def _short_status(item: dict) -> tuple[dict, str | None]:
    """(tarea, video terminado o None). Si la app se reinició, mira el archivo en disco."""
    task = sm.state.get_task(item["task_id"]) or {}
    videos = task.get("videos") or []
    if task.get("state") == const.TASK_STATE_COMPLETE and videos:
        return task, videos[0]
    final = os.path.join(utils.task_dir(item["task_id"]), "final-1.mp4")
    if not task and os.path.isfile(final):
        return {"state": const.TASK_STATE_COMPLETE, "progress": 100}, final
    return task, None


@st.fragment(run_every=3)
def shorts_batch_panel():
    st.session_state.setdefault("sv_batch", st.query_params.get("batch"))
    batch_id = st.session_state.get("sv_batch")
    batch = vertical_shorts.load_batch(batch_id) if batch_id else None
    if not batch:
        return
    rows = [(item, *_short_status(item)) for item in batch["items"]]
    total = len(rows)
    done = sum(1 for _, _, video in rows if video)
    failed = [item for item, task, video in rows if not video and task.get("state") == const.TASK_STATE_FAILED]
    pending = [item["task_id"] for item, task, video in rows
               if not video and task.get("state") != const.TASK_STATE_FAILED]
    pct = sum(100 if video else float(task.get("progress") or 0) for _, task, video in rows) / max(total, 1)
    finished = not pending
    title = "Shorts listos" if finished and not failed else ("Terminado con errores" if finished else "Generando shorts")
    css = "done" if finished and not failed else ("failed" if finished else "running")
    line = f"{done} de {total} listos" + (f" · {len(failed)} con error" if failed else "")
    if pending:
        line += " · se generan de uno en uno"
    md(f"<div class='sp-progress {css}'><div class='head'><div><div class='k'>{esc(title)}</div>"
       f"<div class='t'>{esc(batch.get('topic') or 'Shorts')}</div></div><div class='pct'>{pct:.0f}%</div></div>"
       f"<div class='bar'><div class='fill' style='width:{pct:.1f}%'></div></div>"
       f"<div class='line'><span>{esc(line)}</span></div></div>")
    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    folder = batch.get("export_folder") or ""
    if done and folder and os.path.isdir(folder):
        b1.button("Abrir carpeta", key="sv_open_folder", type="primary", on_click=open_folder, args=(folder,),
                  use_container_width=True)
    if pending:
        with b2.popover("Cancelar los que faltan", use_container_width=True):
            st.write("Se detienen los shorts en cola o en marcha. Los que ya terminaron se quedan.")
            st.button("Sí, cancelar", key="sv_cancel", type="primary", on_click=_cancel_batch, args=(pending,))
    else:
        b2.button("Nuevos shorts", key="sv_new", on_click=_clear_batch, use_container_width=True)
    folder_notice()

    cols = st.columns(4, gap="medium")
    for i, (item, task, video) in enumerate(rows):
        with cols[i % 4]:
            with st.container(border=True, key=f"card_sv_out_{i}"):
                if video:
                    play_video(video)
                else:
                    state = task.get("state")
                    if state == const.TASK_STATE_FAILED:
                        cancelled = task.get("failed_stage") == "cancelled"
                        text = "Cancelado" if cancelled else f"Error: {task.get('error', '')}"
                    else:
                        phase = (task.get("generation_activity") or {}).get("phase", "queued")
                        text = PHASE_TEXT.get(phase, "Trabajando…")
                    md(vertical_preview("", "#fff", "#000", 64, "center", item.get("title", "")))
                    st.progress(min(1.0, float(task.get("progress") or 0) / 100), text)
                if item.get("start") is not None and item.get("end") is not None:
                    secs = item["end"] - item["start"]
                else:
                    secs = len((item.get("script") or "").split()) / vertical_shorts.WORDS_PER_SECOND
                md(f"<div class='sp-clip-title'>{i + 1:02d} · {esc(item.get('title') or 'Short')}</div>"
                   f"<div class='sp-clip-meta'>≈ {secs:.0f} s</div>")


def reframe_section():
    left, right = st.columns([3, 2], gap="large")
    source = None
    with left:
        with st.container(border=True, key="card_3"):
            md("<div class='sp-card-title'>Video de origen</div>")
            origin = st.segmented_control("Origen", ["Mis videos", "Subir un 16:9"], default="Mis videos",
                                          label_visibility="collapsed")
            if origin == "Mis videos":
                sources = shorts.list_task_videos()
                if not sources:
                    md("<div class='sp-empty'>Aún no hay videos. Crea uno en <b>Video 16:9</b>.</div>")
                else:
                    wanted = st.session_state.get("shorts_source")
                    index = next((i for i, s in enumerate(sources) if s.final_video == wanted), 0)
                    source = st.selectbox("Video", sources, index=index, format_func=lambda s: s.label,
                                          label_visibility="collapsed")
            else:
                upload = st.file_uploader("Video 16:9", type=["mp4", "mov", "mkv", "webm"],
                                          label_visibility="collapsed")
                if upload is not None:
                    folder = utils.storage_dir(os.path.join("shorts", "uploads"), create=True)
                    path = os.path.join(folder, f"{utils.md5(upload.name + str(upload.size))}.mp4")
                    if not os.path.exists(path):
                        with open(path, "wb") as fh:
                            fh.write(upload.getbuffer())
                    srt_upload = st.file_uploader("Subtítulos .srt (opcional, mejora la elección con IA)",
                                                  type=["srt"])
                    srt_path = None
                    if srt_upload is not None:
                        srt_path = path.replace(".mp4", ".srt")
                        with open(srt_path, "wb") as fh:
                            fh.write(srt_upload.getbuffer())
                    source = shorts.SourceVideo(upload.name, path, None, srt_path, Path(upload.name).stem)
            if source:
                play_video(source.final_video)

    with right:
        with st.container(border=True, key="card_4"):
            md("<div class='sp-card-title'>Qué quieres sacar</div>")
            output = st.segmented_control("Salida", ["Shorts", "Video completo 9:16"], default="Shorts",
                                          label_visibility="collapsed")
            framing = st.radio(
                "Encuadre", [shorts.MODE_BLUR, shorts.MODE_CROP],
                format_func={shorts.MODE_BLUR: "Completo con fondo desenfocado",
                             shorts.MODE_CROP: "Recorte a pantalla completa"}.get)
            if framing == shorts.MODE_CROP and source is not None:
                st.caption("Los subtítulos se vuelven a poner centrados para vertical."
                           if source.clean_video and source.srt_file else
                           "Sin video limpio ni .srt: los subtítulos originales pueden quedar cortados.")
            count, min_len, max_len, use_ai = 10, 30, 59, True
            if output == "Shorts":
                value_row("Número de shorts", str(st.session_state.get("n_shorts", 10)))
                count = st.slider("Número de shorts", 1, 20, 10, key="n_shorts", label_visibility="collapsed")
                lo, hi = st.session_state.get("len_shorts", (30, 59))
                value_row("Duración de cada short", f"{lo}–{hi} s")
                min_len, max_len = st.slider("Duración", 15, 90, (30, 59), key="len_shorts",
                                             label_visibility="collapsed")
                has_srt = bool(source and source.srt_file)
                use_ai = st.toggle("Ollama elige los mejores momentos", value=has_srt, disabled=not has_srt,
                                   help="Necesita los subtítulos del video. Sin ellos, los cortes se "
                                        "reparten a lo largo del video.")
            value_row("Música en modo recorte", f"{st.session_state.get('shorts_bgm', 0.15) * 100:.0f}%")
            bgm_volume = st.slider("Música", 0.0, 1.0, 0.15, 0.05, key="shorts_bgm",
                                   label_visibility="collapsed")
            create = st.button("Crear 9:16", type="primary", use_container_width=True,
                               disabled=source is None)
        if create and source is not None:
            job = shorts.start_job(source, full_vertical=output != "Shorts", count=count,
                                   min_len=min_len, max_len=max_len, mode=framing,
                                   use_ai=use_ai, bgm_volume=bgm_volume)
            st.session_state["shorts_job"] = job.job_id

    @st.fragment(run_every=2)
    def shorts_panel():
        job_id = st.session_state.get("shorts_job")
        job = shorts.get_job(job_id) if job_id else None
        if not job:
            return
        if job.status == "failed":
            st.error(job.message)
            return
        if job.status != "complete":
            st.progress(job.done / job.total if job.total else 0.02, job.message or "Preparando…")
        else:
            st.success(f"{len(job.outputs)} video(s) listos")
            folder = job.export_dir or job.output_dir
            md(f"<div class='sp-meta'>Guardados en {esc(folder)}</div>")
            st.button("Abrir carpeta", key="open_shorts_folder", on_click=open_folder, args=(folder,))
            folder_notice()
        cols = st.columns(5)
        for i, item in enumerate(job.outputs):
            with cols[i % 5]:
                play_video(item["path"])
                md(f"<div class='sp-clip-title'>{esc(item['title'])}</div>"
                   f"<div class='sp-clip-meta'>{fmt_minutes(item['start'])} → {fmt_minutes(item['end'])}</div>")

    shorts_panel()


# ---------------------------------------------------------------------------
# Biblioteca
# ---------------------------------------------------------------------------

def pick_for_shorts(path: str):
    st.session_state["shorts_source"] = path
    st.session_state.pop("sv_src", None)       # que el selector salte a este video
    go("shorts")


def _delete_video(final_video: str):
    try:
        freed = exporter.delete_video(final_video)
        st.session_state["library_msg"] = f"Video borrado · {exporter.human_size(freed)} liberados"
    except (OSError, ValueError) as exc:
        st.session_state["library_msg"] = f"No se pudo borrar: {exc}"
    cached_cache_size.clear()


def video_gallery(limit: int, key_prefix: str, columns: int = 3):
    if st.session_state.get("library_msg"):
        md(f"<div class='sp-meta'><span class='sp-dot ok'></span>{esc(st.session_state.pop('library_msg'))}</div>")
    videos = shorts.list_task_videos(limit=limit)
    if not videos:
        md("<div class='sp-empty'>Todavía no has generado videos. Cuando termines el primero aparecerá aquí.</div>")
        return
    cols = st.columns(columns, gap="medium")
    for i, item in enumerate(videos):
        with cols[i % columns]:
            with st.container(border=True, key=f"card_{key_prefix}_{i}"):
                play_video(item.final_video)
                md(f"<div class='sp-clip-title'>{esc(item.topic or 'Sin título')}</div>"
                   f"<div class='sp-clip-meta'>{esc(item.label.split(' · ')[-1])}</div>")
                b1, b2, b3 = st.columns([5, 5, 3])
                b1.button("Abrir carpeta", key=f"{key_prefix}_open_{i}", on_click=open_video_folder,
                          args=(item.final_video, item.topic), use_container_width=True)
                b2.button("Crear shorts →", key=f"{key_prefix}_shorts_{i}", on_click=pick_for_shorts,
                          args=(item.final_video,), use_container_width=True)
                busy = webui_task.is_busy()
                with b3.popover("Borrar", disabled=busy, use_container_width=True,
                                help="No disponible mientras se genera un video." if busy else None):
                    st.write("Se borrará este video, sus shorts y sus archivos de trabajo para liberar espacio. "
                             "El historial de clips usados se mantiene.")
                    st.button("Sí, borrar", key=f"{key_prefix}_delete_{i}", type="primary",
                              on_click=_delete_video, args=(item.final_video,))


def library_page():
    page_head("TUS VIDEOS", "Biblioteca")
    destination = exporter.output_dir()
    h_l, h_r = st.columns([4, 1], vertical_alignment="center")
    h_l.markdown(f"<div class='sp-meta'>Carpeta de destino · {esc(destination)}</div>", unsafe_allow_html=True)
    if destination.exists():
        h_r.button("Abrir carpeta", key="open_output_dir", on_click=open_folder, args=(str(destination),),
                   use_container_width=True)
    folder_notice()
    video_gallery(60, "lib")


# ---------------------------------------------------------------------------
# Ajustes
# ---------------------------------------------------------------------------

def _persist(changes: dict, section: str = "app"):
    """Guarda en config.toml al momento: la app recuerda los ajustes entre sesiones."""
    save_settings(section, changes)
    st.session_state["settings_saved_at"] = time.strftime("%H:%M:%S")


def _save_key(provider: str):
    raw = st.session_state.get(f"key_{provider}", "")
    keys = [k.strip() for k in raw.replace("\n", ",").split(",") if k.strip()]
    _persist({f"{provider}_api_keys": keys})
    st.session_state[f"check_{provider}"] = (key_check.CHECKS[provider](keys[0]) if keys else None)
    current_source = config.app.get("video_source", "")
    if (keys and st.session_state[f"check_{provider}"].ok and current_source != "mix"
            and not source_keys(current_source)):
        # Primera clave válida: úsala como fuente si la actual no tiene clave.
        _persist({"video_source": provider})
        st.session_state["set_source"] = provider


def _verify_key(provider: str):
    keys = source_keys(provider)
    st.session_state[f"check_{provider}"] = key_check.CHECKS[provider](keys[0]) if keys else None


def _save_ollama():
    _persist({"ollama_base_url": st.session_state.get("set_ollama_url", "").strip(),
              "ollama_model_name": (st.session_state.get("set_ollama_model") or "").strip()})
    refresh_ollama()


@st.cache_data(show_spinner=False)
def working_codecs() -> list[str]:
    """Codificadores que funcionan de verdad en este equipo (se comprueba una vez)."""
    return [c for c in render_check.CODEC_LABELS if render_check.available(c)]


def _run_benchmark():
    if webui_task.is_busy():
        st.session_state["bench_msg"] = "Espera a que termine el video: medir ahora lo haría más lento."
        return
    results = render_check.benchmark([c for c in working_codecs()], seconds=10)
    base = results.get("libx264")
    parts = []
    for codec, secs in results.items():
        if secs is None:
            continue
        speed = f" · {base / secs:.1f}× más rápido" if base and codec != "libx264" else ""
        parts.append(f"{render_check.CODEC_LABELS[codec]}: {secs:.1f} s{speed}")
    st.session_state["bench_msg"] = "10 s de video 1080p → " + " | ".join(parts)


def _save_freesound_key():
    key = st.session_state.get("set_freesound_key", "").strip()
    _persist({"freesound_api_key": key})
    st.session_state["check_freesound"] = key_check.check_freesound(key) if key else None


def _verify_freesound_key():
    st.session_state["check_freesound"] = key_check.check_freesound(freesound_music.api_key())


def _save_groq_key():
    _persist({"groq_api_key": st.session_state.get("set_groq_key", "").strip()})
    cached_groq_check.clear()


def _save_modal_code():
    code = st.session_state.get("set_modal_code", "").strip()
    if code:
        try:
            modal_voice.parse_code(code)
        except ValueError as exc:
            st.session_state["modal_msg"] = (False, str(exc))
            return
    _persist({"modal_voice_code": code})
    modal_library.clear()


def _test_modal():
    st.session_state["modal_msg"] = modal_voice.health()


def _save_output_dir():
    raw = st.session_state.get("set_output_dir", "").strip()
    try:
        path = Path(raw).expanduser() if raw else exporter.default_output_dir()
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        st.session_state["folder_msg"] = f"No puedo usar esa carpeta: {exc}"
        return
    st.session_state["set_output_dir"] = str(path)
    _persist({"output_dir": str(path)})


def _pick_output_dir():
    chosen = exporter.pick_folder(st.session_state.get("set_output_dir") or exporter.output_dir())
    if chosen:
        st.session_state["set_output_dir"] = chosen
        _save_output_dir()


def _open_output_dir():
    path = exporter.output_dir()
    path.mkdir(parents=True, exist_ok=True)
    open_folder(str(path))


@st.cache_data(ttl=60, show_spinner=False)
def cached_cache_size() -> int:
    return exporter.cache_size()


def _clear_cache():
    if webui_task.is_busy():
        st.session_state["cache_msg"] = "Espera a que termine el video para vaciar la caché."
        return
    freed = exporter.clear_cache()
    cached_cache_size.clear()
    st.session_state["cache_msg"] = f"Caché vaciada · {exporter.human_size(freed)} liberados"


def _status_line(result, saved: bool) -> str:
    if result is None:
        return ("<div class='sp-meta'><span class='sp-dot warn'></span>Guardada · sin verificar</div>"
                if saved else "<div class='sp-meta'><span class='sp-dot off'></span>Sin clave</div>")
    dot = "ok" if result.ok else "off"
    prefix = "Guardada y verificada · " if result.ok else "Guardada, pero no funciona · "
    return f"<div class='sp-meta'><span class='sp-dot {dot}'></span>{esc(prefix + result.message)}</div>"


def settings_page():
    page_head("CONFIGURACIÓN · TODO GRATIS", "Ajustes")
    saved_at = st.session_state.get("settings_saved_at")
    md("<div class='sp-meta'>Los cambios se guardan solos en tu equipo"
       + (f" · último guardado {esc(saved_at)}" if saved_at else "") + "</div>")

    # Valores iniciales desde config.toml (solo la primera vez en la sesión).
    st.session_state.setdefault("set_ollama_url", config.app.get("ollama_base_url", ""))
    st.session_state.setdefault("set_ollama_model", config.app.get("ollama_model_name", ""))
    st.session_state.setdefault("set_source", config.app.get("video_source", "pexels")
                                if config.app.get("video_source") in SOURCE_CHOICES else "pexels")
    st.session_state.setdefault("set_lang", config.ui.get("voice_lang", DEFAULT_LANG))
    st.session_state.setdefault("set_subs", config.app.get("subtitle_provider", "edge")
                                if config.app.get("subtitle_provider") in ("edge", "whisper") else "edge")
    for provider in FREE_SOURCES:
        st.session_state.setdefault(f"key_{provider}", ", ".join(source_keys(provider)))
        # Verifica una vez por sesión las claves ya guardadas.
        if f"check_{provider}" not in st.session_state:
            st.session_state[f"check_{provider}"] = (
                cached_key_check(provider, source_keys(provider)[0]) if source_keys(provider) else None)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True, key="card_11"):
            md("<div class='sp-card-title'>IA para referencias, guiones y shorts<span class='meta'>gratis</span></div>")
            current_llm = config.app.get("llm_provider", "ollama")
            st.session_state.setdefault("set_llm", current_llm if current_llm in ("groq", "ollama") else "ollama")
            st.radio("Proveedor", ["groq", "ollama"], key="set_llm", horizontal=True,
                     format_func={"groq": "Groq · nube, muy rápido", "ollama": "Ollama · en tu PC"}.get,
                     on_change=lambda: (_persist({"llm_provider": st.session_state["set_llm"]}),
                                        cached_groq_check.clear()))
            if st.session_state["set_llm"] == "groq":
                env_key = os.environ.get("GROQ_API_KEY", "").strip()
                st.session_state.setdefault("set_groq_key", config.app.get("groq_api_key", ""))
                st.text_input("Claves de Groq", key="set_groq_key", type="password", on_change=_save_groq_key,
                              placeholder="usando GROQ_API_KEY de tu .env" if env_key else "gsk_…, gsk_…",
                              help="Gratis en console.groq.com/keys. Puedes poner varias separadas por comas: "
                                   "si una falla se usa la siguiente (las de una misma cuenta comparten límite). "
                                   "Se guardan solo en tu equipo (config.toml), o en el .env como GROQ_API_KEY=…")
                gkeys = key_check.groq_keys()
                checks = [cached_groq_check(k) for k in gkeys]
                gmodels = next((models for res, models in checks if res.ok), [])
                if not gkeys:
                    md("<div class='sp-meta'><span class='sp-dot off'></span>Sin clave</div>")
                else:
                    origin = " · desde .env" if not config.app.get("groq_api_key") and env_key else ""
                    for n, (res, _) in enumerate(checks, start=1):
                        label = f"Clave {n}" if len(checks) > 1 else "Clave"
                        md(f"<div class='sp-meta'><span class='sp-dot {'ok' if res.ok else 'off'}'></span>"
                           f"{esc(label + ' · ' + res.message + origin)}</div>")
                if gmodels:
                    wanted = config.app.get("groq_model_name") or "openai/gpt-oss-120b"
                    st.session_state.setdefault("set_groq_model", wanted if wanted in gmodels else gmodels[0])
                    if st.session_state["set_groq_model"] not in gmodels:
                        st.session_state["set_groq_model"] = gmodels[0]
                    st.selectbox("Modelo", gmodels, key="set_groq_model",
                                 help="openai/gpt-oss-120b: mejor calidad · openai/gpt-oss-20b: el más rápido",
                                 on_change=lambda: _persist({"groq_model_name": st.session_state["set_groq_model"]}))
                md("<div class='sp-meta'>Si Groq falla o llega a su límite gratuito, se usa Ollama automáticamente.</div>")

        with st.container(border=True, key="card_6"):
            md("<div class='sp-card-title'>Ollama<span class='meta'>local · respaldo</span></div>")
            st.text_input("URL", key="set_ollama_url", on_change=_save_ollama,
                          placeholder=config.get_default_ollama_base_url())
            models = ollama_models(ollama_root(st.session_state["set_ollama_url"])) or []
            current = st.session_state["set_ollama_model"]
            if models:
                if current not in models:
                    st.session_state["set_ollama_model"] = models[0]
                    _save_ollama()
                st.selectbox("Modelo", models, key="set_ollama_model", on_change=_save_ollama)
            else:
                st.text_input("Modelo", key="set_ollama_model", on_change=_save_ollama,
                              placeholder="llama3.1:8b")
            result = ollama_status(ollama_root(st.session_state["set_ollama_url"]),
                                            st.session_state["set_ollama_model"])
            md(f"<div class='sp-meta'><span class='sp-dot {'ok' if result.ok else 'off'}'></span>"
               f"{esc(result.message)}</div>")
            if not result.ok:
                b1, b2 = st.columns(2)
                b1.button("Iniciar Ollama", key="start_ollama", type="primary", on_click=start_ollama,
                          use_container_width=True)
                b2.button("Volver a comprobar", key="recheck_ollama", on_click=refresh_ollama,
                          use_container_width=True)
            if st.session_state.get("ollama_start_msg"):
                md(f"<div class='sp-meta'>{esc(st.session_state.pop('ollama_start_msg'))}</div>")

        with st.container(border=True, key="card_10"):
            md("<div class='sp-card-title'>Voces clonadas · Modal<span class='meta'>tu GPU en la nube</span></div>")
            st.session_state.setdefault("set_modal_code", config.app.get("modal_voice_code", ""))
            st.text_input("Código de conexión (vfv1.…)", key="set_modal_code", type="password",
                          on_change=_save_modal_code,
                          help="El de VideoForge (Voces > Nube). Se guarda solo en tu config.toml.")
            conn = modal_voice.connection()
            if conn:
                engines = [{"omnivoice": "OmniVoice", "qwen": "Qwen3-TTS"}[e] for e in conn["urls"]]
                md(f"<div class='sp-meta'><span class='sp-dot ok'></span>Código guardado · "
                   f"{esc(', '.join(engines))}</div>")
                st.session_state.setdefault("set_modal_engine", modal_voice.engine())
                st.radio("Motor", list(conn["urls"]), key="set_modal_engine", horizontal=True,
                         format_func={"omnivoice": "OmniVoice · rápido · ≈ $0,11 / 15 min · no comercial",
                                      "qwen": "Qwen3-TTS · mejor calidad · ≈ $0,59 / 15 min · comercial"}.get,
                         on_change=lambda: _persist({"modal_voice_engine": st.session_state["set_modal_engine"]}))
            elif config.app.get("modal_voice_code"):
                md("<div class='sp-meta'><span class='sp-dot off'></span>El código guardado no es válido</div>")
            st.session_state.setdefault("set_modal_lib", str(modal_voice.library_dir()))
            st.text_input("Biblioteca de voces", key="set_modal_lib",
                          on_change=lambda: (_persist({"modal_voice_library": st.session_state["set_modal_lib"].strip()}),
                                             modal_library.clear()))
            lib = modal_voice.list_voices(st.session_state["set_modal_lib"])
            if lib:
                groups = {}
                for v in lib:
                    groups.setdefault(LANGUAGE_NAMES.get(v.language, v.language or "?"), []).append(v.name)
                md("<div class='sp-meta'>" + esc(f"{len(lib)} voces · ") + " · ".join(
                    f"{esc(k)}: {esc(', '.join(n))}" for k, n in sorted(groups.items())) + "</div>")
            else:
                md("<div class='sp-meta'><span class='sp-dot off'></span>No encuentro voces en esa carpeta</div>")
            if conn:
                st.button("Probar conexión", key="test_modal", on_click=_test_modal,
                          help="Enciende tu GPU de Modal unos segundos (≈ $0,01).")
                if st.session_state.get("modal_msg"):
                    ok, msg = st.session_state.pop("modal_msg")
                    md(f"<div class='sp-meta'><span class='sp-dot {'ok' if ok else 'off'}'></span>{esc(msg)}</div>")

        with st.container(border=True, key="card_7"):
            md("<div class='sp-card-title'>Voz y subtítulos</div>")
            st.selectbox("Idioma de las voces", list(LANGS), format_func=LANGS.get, key="set_lang",
                         on_change=lambda: _persist({"voice_lang": st.session_state["set_lang"]}, "ui"))
            st.radio("Motor de subtítulos", ["edge", "whisper"], horizontal=True, key="set_subs",
                     format_func={"edge": "Edge (rápido)", "whisper": "Whisper local (más preciso)"}.get,
                     on_change=lambda: _persist({"subtitle_provider": st.session_state["set_subs"]}))

    with c2:
        with st.container(border=True, key="card_8"):
            md("<div class='sp-card-title'>Banco de clips<span class='meta'>claves gratuitas</span></div>")
            st.radio("Fuente de clips para tus videos", list(SOURCE_CHOICES), horizontal=True, key="set_source",
                     format_func=SOURCE_CHOICES.get,
                     help="«Todas» busca a la vez en Pexels, Pixabay y Coverr (los que tengan clave) "
                          "y evita repetir clips de tus videos anteriores. «Arte» usa solo obras de "
                          "dominio público del Met, el Art Institute of Chicago y el Smithsonian, "
                          "con zoom lento.",
                     on_change=lambda: (_persist({"video_source": st.session_state["set_source"]}),
                                        st.session_state.update(vp_source=st.session_state["set_source"])))
            st.session_state.setdefault("set_nasa", bool(config.app.get("nasa_images", True)))
            st.toggle("Incluir imágenes de la NASA", key="set_nasa",
                      disabled=st.session_state.get("set_source") != "mix",
                      help="Fotos reales del Hubble, del James Webb y de las misiones (dominio público), "
                           "con zoom lento. Ideal para videos del espacio; apágalo en videos de animales. "
                           "Solo con la fuente «Todas».",
                      on_change=lambda: (_persist({"nasa_images": st.session_state["set_nasa"]}),
                                         st.session_state.update(vp_nasa=st.session_state["set_nasa"])))
            help_urls = {"pexels": "pexels.com/api", "pixabay": "pixabay.com/api/docs",
                         "coverr": "coverr.co/developers"}
            for provider, name in FREE_SOURCES.items():
                st.text_input(f"Clave {name}", key=f"key_{provider}", type="password",
                              on_change=_save_key, args=(provider,),
                              help=f"Gratis en {help_urls[provider]}. Pega la clave y pulsa Enter.")
                s_l, s_r = st.columns([4, 1], vertical_alignment="center")
                s_l.markdown(_status_line(st.session_state.get(f"check_{provider}"),
                                          bool(source_keys(provider))), unsafe_allow_html=True)
                if source_keys(provider):
                    s_r.button("Verificar", key=f"verify_{provider}", on_click=_verify_key,
                               args=(provider,), use_container_width=True)

        with st.container(border=True, key="card_freesound"):
            md("<div class='sp-card-title'>Música de fondo<span class='meta'>Freesound · sin copyright</span></div>")
            st.session_state.setdefault("set_freesound_key", freesound_music.api_key())
            st.text_input("Clave Freesound", key="set_freesound_key", type="password",
                          on_change=_save_freesound_key,
                          help="Gratis en freesound.org/apiv2/apply. Solo se usan pistas CC0 (dominio público). "
                               "Pega la clave y pulsa Enter.")
            f_l, f_r = st.columns([4, 1], vertical_alignment="center")
            f_l.markdown(_status_line(st.session_state.get("check_freesound"), bool(freesound_music.api_key())),
                         unsafe_allow_html=True)
            if freesound_music.api_key():
                f_r.button("Verificar", key="verify_freesound", on_click=_verify_freesound_key,
                           use_container_width=True)

        with st.container(border=True, key="card_12"):
            md("<div class='sp-card-title'>Render<span class='meta'>cómo se codifica el MP4</span></div>")
            codecs = working_codecs()
            current_codec = config.app.get("video_codec", "libx264")
            st.session_state.setdefault("set_codec", current_codec if current_codec in codecs else "libx264")
            st.radio("Codificador", codecs, key="set_codec", format_func=render_check.CODEC_LABELS.get,
                     on_change=lambda: _persist({"video_codec": st.session_state["set_codec"]}))
            if "h264_qsv" in codecs or "hevc_qsv" in codecs:
                md("<div class='sp-meta'>Tu procesador tiene Intel Quick Sync: codifica en la gráfica integrada, "
                   "más rápido y dejando libre la CPU. Si fallara, se vuelve solo al procesador.</div>")
            st.session_state.setdefault("set_clip_conc", int(config.app.get("video_clip_concurrency", 4) or 4))
            st.select_slider("Clips preparados a la vez", options=[1, 2, 4, 6, 8], key="set_clip_conc",
                             help="Más clips a la vez = render más rápido, pero usa más CPU y memoria. "
                                  "4 va bien en un procesador de 8-12 hilos.",
                             on_change=lambda: _persist({"video_clip_concurrency": st.session_state["set_clip_conc"]}))
            st.button("Medir velocidad (≈ 30 s)", key="bench", on_click=_run_benchmark,
                      disabled=webui_task.is_busy())
            if st.session_state.get("bench_msg"):
                md(f"<div class='sp-meta'><span class='sp-dot ok'></span>{esc(st.session_state['bench_msg'])}</div>")

        with st.container(border=True, key="card_9"):
            md("<div class='sp-card-title'>Carpeta y almacenamiento<span class='meta'>en tu equipo</span></div>")
            st.session_state.setdefault("set_output_dir", str(exporter.output_dir()))
            st.text_input("Carpeta de destino de tus videos", key="set_output_dir", on_change=_save_output_dir,
                          help="Aquí se guardan los videos terminados y sus shorts, con nombres legibles.")
            f1, f2 = st.columns(2)
            f1.button("Elegir carpeta…", key="pick_output_dir", on_click=_pick_output_dir,
                      use_container_width=True)
            f2.button("Abrir carpeta", key="open_output_dir_settings", on_click=_open_output_dir,
                      use_container_width=True)
            folder_notice()
            md("<div class='sp-meta' style='margin-top:6px'>Caché de clips descargados y temporales · "
               f"{esc(exporter.human_size(cached_cache_size()))}</div>")
            busy = webui_task.is_busy()
            with st.popover("Vaciar caché", disabled=busy, use_container_width=True,
                            help="No disponible mientras se genera un video." if busy else None):
                st.write("Se borrarán los clips descargados y los archivos temporales. "
                         "Tus videos terminados no se tocan. Los clips se vuelven a descargar si hacen falta.")
                st.button("Sí, vaciar caché", key="confirm_clear_cache", type="primary", on_click=_clear_cache)
            if st.session_state.get("cache_msg"):
                md(f"<div class='sp-meta'><span class='sp-dot ok'></span>{esc(st.session_state.pop('cache_msg'))}</div>")


# ---------------------------------------------------------------------------
# Composición: menú fijo + contenido
# ---------------------------------------------------------------------------

PAGES = {"video": video_page, "shorts": shorts_page, "library": library_page, "settings": settings_page}

with st.container(key="shell"):
    nav_col, main_col = st.columns([1, 5.4], gap="small")
    with nav_col:
        nav_panel()
    with main_col:
        with st.container(key="mainpanel"):
            PAGES[st.session_state["section"]]()
