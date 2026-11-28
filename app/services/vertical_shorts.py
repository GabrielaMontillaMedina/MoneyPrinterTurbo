"""Shorts 9:16 nativos: cada short se monta con clips VERTICALES nuevos, no recortando el 16:9.

Dos orígenes:
  - Desde un video ya creado: se eligen los mejores momentos, se reutiliza la voz original
    (mismo audio y mismos subtítulos de ese tramo) y se buscan clips verticales para ese texto.
  - Desde un guion largo: la IA lo divide en varios guiones cortos que se entienden solos, y
    cada uno se genera como un video 9:16 completo (voz, subtítulos y clips verticales).

Cada short es una tarea normal del motor (webui_task), así que se encola, muestra progreso
y se puede cancelar igual que un video 16:9.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass

from loguru import logger

from app.models.schema import VideoParams
from app.services import shorts
from app.utils import utils

WORDS_PER_SECOND = 2.5          # ≈ 150 palabras por minuto
SHORT_MARKER = "short.json"     # marca las tareas que son shorts (no salen como «video de origen»)


@dataclass
class ShortPlan:
    title: str
    script: str
    start: float | None = None   # solo en «desde un video»
    end: float | None = None

    @property
    def seconds(self) -> float:
        if self.start is not None and self.end is not None:
            return self.end - self.start
        return len(self.script.split()) / WORDS_PER_SECOND


# ---------------------------------------------------------------------------
# Planificación
# ---------------------------------------------------------------------------

def _text_between(subs: list[shorts.Subtitle], start: float, end: float) -> str:
    return " ".join(s.text for s in subs if s.end > start and s.start < end).strip()


def plan_from_video(source: shorts.SourceVideo, count: int, min_len: float, max_len: float,
                    use_ai: bool) -> list[ShortPlan]:
    """Momentos del video con su texto. Necesita los subtítulos (.srt)."""
    subs = shorts.parse_srt(source.srt_file) if source.srt_file else []
    if not subs:
        raise ValueError("Este video no tiene subtítulos (.srt): sin ellos no sé qué dice cada tramo.")
    total = shorts.probe_duration(source.final_video)
    segments = shorts.plan_segments(total, count, min_len, max_len, subs, use_ai, source.topic)
    plans = []
    for seg in segments:
        text = _text_between(subs, seg.start, seg.end)
        if text:
            plans.append(ShortPlan(seg.title, text, seg.start, seg.end))
    return plans


def _fallback_split(script: str, count: int, target_words: int) -> list[ShortPlan]:
    """Sin IA: agrupa párrafos (o frases) en bloques del tamaño pedido."""
    pieces = [p.strip() for p in script.split("\n") if p.strip()]
    if len(pieces) < count:
        pieces = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", script) if s.strip()]
    plans, current = [], []
    for piece in pieces:
        current.append(piece)
        if len(" ".join(current).split()) >= target_words:
            plans.append(" ".join(current))
            current = []
    if current:
        if plans and len(" ".join(current).split()) < target_words * 0.5:
            plans[-1] += " " + " ".join(current)
        else:
            plans.append(" ".join(current))
    return [ShortPlan(f"Short {i + 1}", text) for i, text in enumerate(plans[:count])]


def split_script(script: str, count: int, min_len: float, max_len: float, topic: str = "") -> list[ShortPlan]:
    """Divide un guion largo en ``count`` guiones de Short que se entienden solos."""
    from app.services import llm

    script = (script or "").strip()
    if not script:
        return []
    min_words, max_words = int(min_len * WORDS_PER_SECOND), int(max_len * WORDS_PER_SECOND)
    prompt = (
        "You are a YouTube Shorts editor. Below is a long video script.\n"
        f"Video topic: {topic or 'unknown'}\n"
        f"Turn it into {count} separate YouTube Shorts scripts. Rules:\n"
        "- Each short must make sense on its own, with no reference to the other shorts or to "
        "'this video'.\n"
        "- Start each one with a strong hook sentence; end with a punchy closing line.\n"
        "- Reuse the ideas, facts and wording of the original script; do not invent facts.\n"
        f"- Each script must have between {min_words} and {max_words} words (spoken narration only, "
        "no stage directions, no emojis, no hashtags).\n"
        "- Pick the most interesting, different parts of the script; do not repeat the same idea.\n"
        "- Write in the SAME language as the original script.\n"
        "Reply ONLY with JSON, no extra text, in this format:\n"
        '[{"title": "Short catchy title", "script": "Full narration of the short"}]\n\n'
        f"SCRIPT:\n{script[:24000]}"
    )
    plans: list[ShortPlan] = []
    try:
        response = ""
        for cfg in llm._groq_key_configs()[:3]:     # cada clave de Groq; luego Ollama
            response = llm._generate_response(prompt, app_config=cfg)
            if response and not str(response).startswith("Error:"):
                break
            logger.warning(f"Groq no pudo dividir el guion: {str(response)[:200]}")
        else:
            response = llm.generate_response_with_fallback(prompt)
        match = re.search(r"\[.*\]", response or "", re.S)
        items = json.loads(match.group(0)) if match else []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            text = re.sub(r"\s+", " ", str(item.get("script") or "")).strip()
            if len(text.split()) >= 15:
                title = str(item.get("title") or "").strip()[:80] or f"Short {len(plans) + 1}"
                plans.append(ShortPlan(title, text))
    except Exception as exc:  # la IA es opcional: si falla se reparte el guion
        logger.warning(f"no se pudo dividir el guion con IA: {exc}")
    if not plans:
        plans = _fallback_split(script, count, (min_words + max_words) // 2)
    return plans[:count]


# ---------------------------------------------------------------------------
# Audio del video de origen
# ---------------------------------------------------------------------------

def _source_audio(source: shorts.SourceVideo) -> tuple[str, bool]:
    """(archivo, solo_voz). Prefiere la voz limpia para no arrastrar la música del original."""
    task_dir = os.path.dirname(source.final_video)
    voice_only = os.path.join(task_dir, "audio.mp3")
    if os.path.isfile(voice_only):
        return voice_only, True
    if source.clean_video and os.path.isfile(source.clean_video):
        return source.clean_video, True
    return source.final_video, False


def _cut_audio(src: str, start: float, end: float, output: str) -> None:
    result = subprocess.run(
        [utils.get_ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error",
         "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", src,
         "-vn", "-c:a", "libmp3lame", "-q:a", "2", output],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0 or not os.path.isfile(output):
        raise RuntimeError(f"no se pudo cortar el audio: {result.stderr.strip()[-400:]}")


# ---------------------------------------------------------------------------
# Envío de lotes
# ---------------------------------------------------------------------------

def _batches_dir() -> str:
    return utils.storage_dir(os.path.join("shorts", "batches"), create=True)


def load_batch(batch_id: str) -> dict | None:
    try:
        with open(os.path.join(_batches_dir(), f"{batch_id}.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _save_batch(batch: dict) -> None:
    with open(os.path.join(_batches_dir(), f"{batch['id']}.json"), "w", encoding="utf-8") as fh:
        json.dump(batch, fh, ensure_ascii=False, indent=2)


def submit_batch(plans: list[ShortPlan], base: VideoParams, topic: str,
                 source: shorts.SourceVideo | None = None) -> dict:
    """Encola un short por plan. ``base`` lleva voz, subtítulos, música y fuente de clips."""
    from app.services import exporter, webui_task

    batch_id = utils.get_uuid(remove_hyphen=True)[:12]
    when = time.time()
    export_folder = str(exporter.folder_for(topic or "Shorts", when) / time.strftime("Shorts %H-%M"))
    batch = {"id": batch_id, "topic": topic, "created": when, "export_folder": export_folder,
             "origin": "video" if source else "script", "items": []}
    audio_src, voice_only = _source_audio(source) if source else ("", True)
    subs = shorts.parse_srt(source.srt_file) if source and source.srt_file else []

    for index, plan in enumerate(plans, start=1):
        task_id = utils.get_uuid()
        task_dir = utils.task_dir(task_id)
        params = base.model_copy(deep=True)
        title = plan.title or f"Short {index}"
        params.video_subject = f"{topic} · {title}" if topic else title
        params.video_script = plan.script
        params.video_terms = None
        if source and plan.start is not None and plan.end is not None:
            # Reutiliza la voz y los subtítulos de ese tramo: suena idéntico al video largo.
            audio_file = os.path.join(task_dir, "short-audio.mp3")
            _cut_audio(audio_src, plan.start, plan.end, audio_file)
            params.custom_audio_file = audio_file
            srt_file = os.path.join(task_dir, "short-subtitle.srt")
            seg = shorts.Segment(plan.start, plan.end)
            params.custom_subtitle_file = srt_file if shorts.write_shifted_srt(subs, seg, srt_file) else None
            if not voice_only:
                params.bgm_type = ""          # el audio ya trae la música del original
        with open(os.path.join(task_dir, SHORT_MARKER), "w", encoding="utf-8") as fh:
            json.dump({"batch": batch_id, "index": index, **asdict(plan)}, fh, ensure_ascii=False)
        export_name = f"{index:02d} · {exporter.safe_name(plan.title or f'Short {index}', 60)}"
        # chunked_terms: referencias con todas las claves de Groq y, si fallan, Ollama.
        webui_task.submit_generation(task_id=task_id, params=params, chunked_terms=True,
                                     export_to=(export_folder, export_name))
        batch["items"].append({"task_id": task_id, **asdict(plan)})
    _save_batch(batch)
    return batch


def is_short_task(task_dir: str) -> bool:
    return os.path.isfile(os.path.join(task_dir, SHORT_MARKER))
