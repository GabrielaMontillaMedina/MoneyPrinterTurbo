"""Encuadre: crea videos 16:9 a partir de tu guion y sácales versiones 9:16.

Solo herramientas gratuitas:
  - Guion y referencias: Ollama (local)
  - Clips: Pexels, Pixabay o Coverr (claves gratuitas)
  - Voz: Edge TTS
  - Subtítulos: Edge o Whisper (local)
  - Música: biblioteca local

Ejecutar:  streamlit run webui/Main.py   (o studio.bat)
"""

import html
import os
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
from app.services import llm, shorts, voice, webui_task  # noqa: E402
from app.services import state as sm  # noqa: E402
from app.utils import utils  # noqa: E402

st.set_page_config(page_title="Encuadre", page_icon="▣", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(
    f"<style>{Path(__file__).with_name('encuadre.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

WORDS_PER_MINUTE = 150  # ritmo medio de narración en español con Edge TTS
FREE_SOURCES = {"pexels": "Pexels", "pixabay": "Pixabay", "coverr": "Coverr"}
SECTIONS = ["Video 16:9", "Shorts 9:16", "Ajustes"]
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
LANGS = {"es-": "Español", "en-": "Inglés", "pt-": "Portugués", "fr-": "Francés",
         "it-": "Italiano", "de-": "Alemán", "todos": "Todos"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def esc(text) -> str:
    return html.escape(str(text))


def save_settings(changes: dict):
    config.update_config_values_nonblocking(config.app, changes)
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
    return base.rstrip("/").removesuffix("/v1")


@st.cache_data(show_spinner=False)
def edge_voices() -> list[str]:
    return voice.get_all_azure_voices()


def voice_label(name: str) -> str:
    # "es-MX-JorgeNeural-Male" -> "Jorge · es-MX · masculina"
    parts = name.split("-")
    if len(parts) < 4:
        return name
    person = parts[2].replace("Neural", "").replace("Multilingual", " multi")
    gender = "femenina" if parts[-1] == "Female" else "masculina"
    return f"{person} · {parts[0]}-{parts[1]} · {gender}"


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


def missing_requirements() -> list[str]:
    problems = []
    if config.app.get("llm_provider") != "ollama" or not config.app.get("ollama_model_name"):
        problems.append("Elige un modelo de Ollama en **Ajustes**.")
    source = config.app.get("video_source", "pexels")
    if source not in FREE_SOURCES:
        problems.append("Elige Pexels, Pixabay o Coverr como banco de clips en **Ajustes**.")
    elif not source_keys(source):
        problems.append(f"Añade tu clave gratuita de {FREE_SOURCES[source]} en **Ajustes**.")
    return problems


def page_header(eyebrow: str, title: str | None = None):
    st.markdown(f"<div class='enc-eyebrow'>{esc(eyebrow)}</div>", unsafe_allow_html=True)
    if title:
        st.markdown(f"<h1 class='enc-title'>{esc(title)}</h1>", unsafe_allow_html=True)


def subtitle_preview(text: str, color: str, stroke: str, size: int, position: str,
                     vertical: bool = False) -> str:
    # El video final mide 1080 px de alto; la vista previa escala el tamaño real.
    scale = 0.30 if not vertical else 0.20
    px = max(11, int(size * scale))
    spot = {"bottom": "bottom: 9%", "center": "top: 50%; transform: translateY(-50%)",
            "top": "top: 9%"}[position]
    shadow = ", ".join(f"{x}px {y}px 0 {stroke}" for x in (-1, 1) for y in (-1, 1))
    return (
        f"<div class='enc-preview{' vertical' if vertical else ''}'>"
        f"<span class='tag'>VISTA PREVIA · SUBTÍTULOS</span>"
        f"<span class='sub' style='{spot}; color: {color}; font-size: {px}px; "
        f"text-shadow: {shadow};'>{esc(text)}</span></div>"
    )


def pipeline_html(task: dict | None) -> str:
    state = (task or {}).get("state")
    phase = ((task or {}).get("generation_activity") or {}).get("phase", "")
    failed_stage = (task or {}).get("failed_stage") or ""
    active = next((i for i, (_, phases) in enumerate(PIPELINE) if phase in phases), -1)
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
            pct = float((task or {}).get("progress") or 0)
            css, mark = "active", f"{i + 1:02d} · {pct:.0f}%"
        cells.append(f"<div class='step {css}'><span class='n'>{mark}</span>"
                     f"<span class='name'>{name}</span></div>")
    return f"<div class='enc-pipeline' role='list' aria-label='Proceso'>{''.join(cells)}</div>"


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("<div class='enc-brand'><span class='frame'></span>Encuadre</div>",
                unsafe_allow_html=True)
    section = st.radio("Secciones", SECTIONS, key="nav", label_visibility="collapsed")

    models = ollama_models(ollama_root())
    model_name = config.app.get("ollama_model_name", "")
    current_source = config.app.get("video_source", "pexels")
    ollama_dot = "ok" if models is not None and model_name else ("warn" if models is not None else "off")
    ollama_text = (f"Ollama · {model_name}" if models is not None and model_name
                   else "Ollama sin modelo" if models is not None else "Ollama no responde")
    source_name = FREE_SOURCES.get(current_source, current_source)
    source_dot = "ok" if source_keys(current_source) else "off"
    source_text = f"{source_name} conectado" if source_dot == "ok" else f"{source_name} sin clave"
    st.markdown(
        f"<div class='enc-status'><div><span class='dot {ollama_dot}'></span>{esc(ollama_text)}</div>"
        f"<div><span class='dot {source_dot}'></span>{esc(source_text)}</div>"
        f"<div><span class='dot ok'></span>Edge TTS · voz gratuita</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Video 16:9
# ---------------------------------------------------------------------------

def video_page():
    head_left, head_right = st.columns([5, 2], vertical_alignment="bottom")
    with head_left:
        page_header("NUEVO VIDEO · 1920×1080")
        subject = st.text_input("Título o tema del video", key="subject",
                                placeholder="Título del video", label_visibility="collapsed")
    actions = head_right.container()
    st.markdown("<hr class='enc-rule'>", unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True):
            top_l, top_r = st.columns([3, 2], vertical_alignment="center")
            mode = top_l.segmented_control("Origen del guion", ["Mi guion", "Escribir con IA"],
                                           default="Mi guion", label_visibility="collapsed")
            script, paragraphs = "", 6
            if mode == "Escribir con IA":
                paragraphs = st.slider("Longitud (párrafos)", 1, 10, 6,
                                       help="Para videos de 15–20 min es mejor pegar tu guion.")
                if st.button("Escribir guion con Ollama", disabled=not subject):
                    with st.spinner("Ollama está escribiendo…"):
                        try:
                            st.session_state["script"] = llm.generate_script(
                                video_subject=subject, paragraph_number=paragraphs)
                        except Exception as exc:
                            st.error(f"No se pudo generar el guion: {exc}")
                script = st.text_area("Guion", height=360,
                                      key="script", label_visibility="collapsed",
                                      placeholder="El guion de Ollama aparecerá aquí y podrás editarlo.")
            else:
                script = st.text_area(
                    "Guion", height=400, key="script", label_visibility="collapsed",
                    placeholder="Pega tu guion completo. Separa las ideas en párrafos: "
                                "cada párrafo se ilustra con sus propios clips.")
            words = len(script.split())
            top_r.markdown(
                f"<div class='enc-meta' style='text-align:right'>{words:,} palabras · "
                f"≈ {fmt_minutes(words / WORDS_PER_MINUTE * 60)}</div>".replace(",", "."),
                unsafe_allow_html=True)
            terms = st.session_state.get("last_terms") or []
            if terms:
                chips = "".join(f"<span class='enc-chip'>{esc(t)}</span>" for t in terms[:4])
                more = f"<span class='enc-chip muted'>+ {len(terms) - 4} más</span>" if len(terms) > 4 else ""
                st.markdown(f"<div class='enc-chips'><span class='label'>Clips por tramo:</span>"
                            f"{chips}{more}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='enc-chips'><span class='label'>Clips por tramo:</span>"
                            f"<span class='enc-chip muted'>se buscan al generar · "
                            f"{len(split_for_terms(script)) if script.strip() else 0} tramos</span></div>",
                            unsafe_allow_html=True)

    with right:
        subtitles_on = st.session_state.get("subs_on", True)
        sub_color = st.session_state.get("sub_color", "#FFFFFF")
        sub_stroke = st.session_state.get("sub_stroke", "#000000")
        sub_size = st.session_state.get("sub_size", 54)
        sub_position = st.session_state.get("sub_position", "bottom")
        sample = next((s.strip() for s in script.replace("\n", ". ").split(".") if s.strip()), "")
        sample = (sample[:46] + "…") if len(sample) > 46 else (sample or subject or "Así se verán tus subtítulos")
        if subtitles_on:
            st.markdown(subtitle_preview(sample, sub_color, sub_stroke, sub_size, sub_position),
                        unsafe_allow_html=True)

        with st.container(border=True):
            voices = edge_voices()
            c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
            lang = c1.selectbox("Idioma de la voz", list(LANGS), format_func=LANGS.get)
            filtered = voices if lang == "todos" else [v for v in voices if v.startswith(lang)]
            default_voice = next((i for i, v in enumerate(filtered) if "es-MX-Jorge" in v), 0)
            preview_clicked = c2.button("▶ Escuchar", use_container_width=True)
            voice_name = st.selectbox("Voz", filtered, index=default_voice, format_func=voice_label)
            voice_rate = st.slider("Velocidad", 0.8, 1.4, 1.0, 0.05, format="%.2f×")
            if preview_clicked:
                sample_file = os.path.join(utils.storage_dir("temp", create=True), "encuadre-preview.mp3")
                with st.spinner("Generando muestra…"):
                    if voice.tts((script or subject or "Hola, así suena esta voz.")[:220],
                                 voice_name, voice_rate, sample_file):
                        st.audio(sample_file)

        with st.container(border=True):
            subtitles_on = st.toggle("Subtítulos", value=True, key="subs_on")
            if subtitles_on:
                fonts = sorted(f for f in os.listdir(utils.font_dir()) if f.endswith((".ttf", ".ttc")))
                c1, c2 = st.columns(2)
                font_name = c1.selectbox("Fuente", fonts,
                                         index=fonts.index("BeVietnamPro-Bold.ttf")
                                         if "BeVietnamPro-Bold.ttf" in fonts else 0)
                position = c2.selectbox("Posición", list(POSITIONS), format_func=POSITIONS.get,
                                        key="sub_position")
                c1, c2, c3 = st.columns(3)
                font_size = c1.number_input("Tamaño", 30, 120, 54, key="sub_size")
                text_color = c2.color_picker("Texto", "#FFFFFF", key="sub_color")
                stroke_color = c3.color_picker("Borde", "#000000", key="sub_stroke")
            else:
                font_name, position, font_size = "BeVietnamPro-Bold.ttf", "bottom", 54
                text_color, stroke_color = "#FFFFFF", "#000000"

        with st.container(border=True):
            music_files = bgm_service.list_bgm_files()
            st.markdown(f"<div class='enc-card-title'>Música de fondo"
                        f"<span class='meta'>biblioteca local · {len(music_files)} pistas</span></div>",
                        unsafe_allow_html=True)
            music_choice = st.selectbox(
                "Música", ["random", "none", "file", "upload"], label_visibility="collapsed",
                format_func={"random": "Aleatoria", "none": "Sin música",
                             "file": "Elegir pista", "upload": "Subir mi pista"}.get)
            bgm_file = ""
            if music_choice == "file" and music_files:
                bgm_file = st.selectbox("Pista", music_files, format_func=os.path.basename)
            elif music_choice == "upload":
                upload = st.file_uploader("Audio", type=["mp3", "wav", "m4a", "ogg"])
                if upload is not None:
                    try:
                        bgm_file = bgm_service.save_bgm_upload(upload.name, upload)
                    except Exception as exc:
                        st.error(f"No se pudo usar ese audio: {exc}")
            bgm_volume = st.slider("Volumen", 0.0, 1.0, 0.15, 0.05,
                                   disabled=music_choice == "none", format="%.2f")

        with st.expander("Avanzado"):
            clip_seconds = st.slider("Duración máxima por clip (s)", 3, 15, 6,
                                     help="Clips más cortos = más ritmo. En videos largos, 5–8 s.")
            ai_terms = st.toggle("Referencias por tramo del guion (recomendado en videos largos)",
                                 value=True)

    problems = missing_requirements()
    ready = bool(subject.strip()) and not problems and (mode == "Escribir con IA" or script.strip())
    with actions:
        generate = st.button("Generar video", type="primary", disabled=not ready,
                             use_container_width=True)
    for problem in problems:
        st.warning(problem)

    if generate:
        terms = None
        if script.strip() and ai_terms:
            chunks = split_for_terms(script)
            terms = []
            progress = st.progress(0.0, "Buscando referencias visuales para cada tramo…")
            for i, chunk in enumerate(chunks, start=1):
                try:
                    terms += llm.generate_terms(subject, chunk, amount=3, match_script_order=True)
                except Exception as exc:
                    st.warning(f"Tramo {i}: no se pudieron sacar referencias ({exc})")
                progress.progress(i / len(chunks), f"Referencias visuales {i}/{len(chunks)}")
            terms = list(dict.fromkeys(t.strip() for t in terms if t.strip())) or None
            progress.empty()
            st.session_state["last_terms"] = terms or []

        params = VideoParams(
            video_subject=subject.strip(),
            video_script=script.strip(),
            video_terms=terms,
            paragraph_number=paragraphs,
            video_aspect=VideoAspect.landscape,
            video_source=config.app.get("video_source", "pexels"),
            video_concat_mode=VideoConcatMode.sequential,
            match_materials_to_script=True,
            video_clip_duration=clip_seconds,
            video_count=1,
            voice_name=voice_name,
            voice_rate=voice_rate,
            subtitle_enabled=subtitles_on,
            subtitle_position=position,
            font_name=font_name,
            font_size=int(font_size),
            text_fore_color=text_color,
            stroke_color=stroke_color,
            stroke_width=1.5,
            bgm_type="" if music_choice == "none" else ("custom" if bgm_file else "random"),
            bgm_file=bgm_file,
            bgm_volume=bgm_volume,
            n_threads=max(2, (os.cpu_count() or 4) // 2),
        )
        st.session_state["video_task"] = webui_task.submit_generation(
            task_id=utils.get_uuid(), params=params)

    @st.fragment(run_every=2)
    def task_panel():
        task_id = st.session_state.get("video_task")
        task = (sm.state.get_task(task_id) or {}) if task_id else None
        st.markdown(pipeline_html(task), unsafe_allow_html=True)
        if not task:
            return
        state = task.get("state")
        if state == const.TASK_STATE_COMPLETE:
            st.success("Video listo. Pasa a **Shorts 9:16** para sacar la versión vertical o los shorts.")
            for path in task.get("videos") or []:
                st.video(path)
                st.markdown(f"<div class='enc-meta'>{esc(path)}</div>", unsafe_allow_html=True)
        elif state == const.TASK_STATE_FAILED:
            st.error(f"Falló en «{task.get('failed_stage', '?')}»: {task.get('error', '')}")
        else:
            logs = webui_task.get_task_logs(task_id)
            if logs:
                st.code("\n".join(logs[-6:]), language=None)

    task_panel()


# ---------------------------------------------------------------------------
# Shorts 9:16
# ---------------------------------------------------------------------------

def shorts_page():
    page_header("DEL 16:9 AL 9:16", "Shorts y versión vertical")
    st.markdown("<hr class='enc-rule'>", unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    source = None
    with left:
        with st.container(border=True):
            st.markdown("<div class='enc-card-title'>Video de origen</div>", unsafe_allow_html=True)
            origin = st.segmented_control("Origen", ["Mis videos", "Subir un 16:9"], default="Mis videos",
                                          label_visibility="collapsed")
            if origin == "Mis videos":
                sources = shorts.list_task_videos()
                if not sources:
                    st.caption("Aún no hay videos. Crea uno en **Video 16:9**.")
                else:
                    source = st.selectbox("Video", sources, format_func=lambda s: s.label,
                                          label_visibility="collapsed")
            else:
                upload = st.file_uploader("Video 16:9", type=["mp4", "mov", "mkv", "webm"])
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
                st.video(source.final_video)

    with right:
        with st.container(border=True):
            st.markdown("<div class='enc-card-title'>Qué quieres sacar</div>", unsafe_allow_html=True)
            output = st.segmented_control("Salida", ["Shorts", "Video completo 9:16"], default="Shorts",
                                          label_visibility="collapsed")
            framing = st.radio(
                "Encuadre", [shorts.MODE_BLUR, shorts.MODE_CROP],
                format_func={shorts.MODE_BLUR: "Completo con fondo desenfocado",
                             shorts.MODE_CROP: "Recorte a pantalla completa"}.get)
            if framing == shorts.MODE_CROP and source is not None:
                if source.clean_video and source.srt_file:
                    st.caption("Los subtítulos se vuelven a poner centrados para vertical.")
                else:
                    st.caption("Sin video limpio ni .srt: los subtítulos originales pueden quedar "
                               "cortados por los lados.")
            count, min_len, max_len, use_ai = 10, 30, 59, True
            if output == "Shorts":
                count = st.slider("Número de shorts", 1, 20, 10)
                min_len, max_len = st.slider("Duración de cada short (s)", 15, 90, (30, 59))
                has_srt = bool(source and source.srt_file)
                use_ai = st.toggle("Ollama elige los mejores momentos", value=has_srt,
                                   disabled=not has_srt,
                                   help="Necesita los subtítulos del video. Sin ellos, los cortes "
                                        "se reparten a lo largo del video.")
            bgm_volume = st.slider("Música en modo recorte", 0.0, 1.0, 0.15, 0.05, format="%.2f")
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
            st.markdown(f"<div class='enc-meta'>{esc(job.output_dir)}</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        for i, item in enumerate(job.outputs):
            with cols[i % 5]:
                st.video(item["path"])
                st.markdown(f"<div class='enc-clip-title'>{esc(item['title'])}</div>"
                            f"<div class='enc-clip-meta'>{fmt_minutes(item['start'])} → "
                            f"{fmt_minutes(item['end'])}</div>", unsafe_allow_html=True)

    shorts_panel()


# ---------------------------------------------------------------------------
# Ajustes
# ---------------------------------------------------------------------------

def settings_page():
    page_header("CONFIGURACIÓN · TODO GRATIS", "Ajustes")
    st.markdown("<hr class='enc-rule'>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("<div class='enc-card-title'>Ollama<span class='meta'>guion · referencias · "
                        "shorts</span></div>", unsafe_allow_html=True)
            base_url = st.text_input("URL", config.app.get("ollama_base_url", ""),
                                     placeholder=config.get_default_ollama_base_url())
            models = ollama_models(ollama_root(base_url))
            current = config.app.get("ollama_model_name", "")
            if models:
                model = st.selectbox("Modelo", models,
                                     index=models.index(current) if current in models else 0)
                st.markdown(f"<div class='enc-meta'><span class='dot ok' style='display:inline-block;"
                            f"width:7px;height:7px;border-radius:50%;background:#1E8A4C;margin-right:8px'>"
                            f"</span>Conectado · {len(models)} modelos</div>", unsafe_allow_html=True)
            else:
                model = st.text_input("Modelo", current, placeholder="llama3.1:8b")
                st.caption("No encuentro Ollama. ¿Está abierto? (`ollama serve`)")
        with st.container(border=True):
            st.markdown("<div class='enc-card-title'>Subtítulos</div>", unsafe_allow_html=True)
            sub_provider = st.radio(
                "Motor", ["edge", "whisper"], horizontal=True, label_visibility="collapsed",
                index=0 if config.app.get("subtitle_provider", "edge") == "edge" else 1,
                format_func={"edge": "Edge (rápido)", "whisper": "Whisper local (más preciso)"}.get)
    with c2:
        with st.container(border=True):
            st.markdown("<div class='enc-card-title'>Banco de clips<span class='meta'>claves gratuitas"
                        "</span></div>", unsafe_allow_html=True)
            current_source = config.app.get("video_source", "pexels")
            source_key = st.radio("Fuente", list(FREE_SOURCES), horizontal=True,
                                  index=list(FREE_SOURCES).index(current_source)
                                  if current_source in FREE_SOURCES else 0,
                                  format_func=FREE_SOURCES.get)
            pexels_keys = st.text_input("Clave Pexels", ", ".join(source_keys("pexels")),
                                        type="password", help="Gratis en pexels.com/api")
            pixabay_keys = st.text_input("Clave Pixabay", ", ".join(source_keys("pixabay")),
                                         type="password", help="Gratis en pixabay.com/api/docs")
            coverr_keys = st.text_input("Clave Coverr", ", ".join(source_keys("coverr")),
                                        type="password", help="Gratis en coverr.co/developers")

    if st.button("Guardar ajustes", type="primary"):
        save_settings({
            "llm_provider": "ollama",
            "ollama_base_url": base_url.strip(),
            "ollama_model_name": (model or "").strip(),
            "subtitle_provider": sub_provider,
            "video_source": source_key,
            "pexels_api_keys": [k.strip() for k in pexels_keys.split(",") if k.strip()],
            "pixabay_api_keys": [k.strip() for k in pixabay_keys.split(",") if k.strip()],
            "coverr_api_keys": [k.strip() for k in coverr_keys.split(",") if k.strip()],
        })
        ollama_models.clear()
        st.toast("Ajustes guardados")
        time.sleep(0.4)
        st.rerun()


{"Video 16:9": video_page, "Shorts 9:16": shorts_page, "Ajustes": settings_page}[section]()
