"""Convierte un video 16:9 en uno o varios videos verticales 9:16 (Shorts).

Todo es local y gratuito: ffmpeg para el render y, opcionalmente, el LLM
configurado (Ollama) para elegir los mejores momentos a partir de los
subtítulos del video.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field

from loguru import logger

from app.services import bgm as bgm_service
from app.utils import utils

OUT_W, OUT_H = 1080, 1920

MODE_BLUR = "blur"  # video completo centrado con fondo desenfocado
MODE_CROP = "crop"  # recorte central a pantalla completa


@dataclass
class Subtitle:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    title: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _ffmpeg() -> str:
    return utils.get_ffmpeg_binary()


def probe_duration(video_path: str) -> float:
    """Duración en segundos leyendo la cabecera que imprime ffmpeg."""
    result = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-i", video_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise ValueError(f"no se pudo leer la duración de {video_path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


_TIME = r"(\d+):(\d+):(\d+)[,.](\d+)"


def _to_seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_srt(srt_path: str) -> list[Subtitle]:
    if not srt_path or not os.path.isfile(srt_path):
        return []
    with open(srt_path, encoding="utf-8-sig", errors="replace") as fh:
        content = fh.read()
    items = []
    for block in re.split(r"\n\s*\n", content.replace("\r\n", "\n")):
        match = re.search(_TIME + r"\s*-->\s*" + _TIME, block)
        if not match:
            continue
        groups = match.groups()
        text = block[match.end():].strip().replace("\n", " ")
        if text:
            items.append(Subtitle(_to_seconds(*groups[:4]), _to_seconds(*groups[4:]), text))
    return items


def _fmt_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_shifted_srt(subs: list[Subtitle], segment: Segment, output_path: str) -> bool:
    """Escribe solo los subtítulos del tramo, con tiempos desde 0."""
    lines = []
    index = 1
    for sub in subs:
        if sub.end <= segment.start or sub.start >= segment.end:
            continue
        start = max(sub.start, segment.start) - segment.start
        end = min(sub.end, segment.end) - segment.start
        lines.append(f"{index}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{sub.text}\n")
        index += 1
    if not lines:
        return False
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return True


def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


# ---------------------------------------------------------------------------
# Selección de momentos
# ---------------------------------------------------------------------------

def _snap_start(subs: list[Subtitle], t: float) -> float:
    candidates = [s.start for s in subs if s.start >= t - 0.01]
    return candidates[0] if candidates else t


def _snap_end(subs: list[Subtitle], t: float) -> float:
    candidates = [s.end for s in subs if s.end <= t + 0.01]
    return candidates[-1] if candidates else t


def even_segments(total: float, count: int, length: float, subs: list[Subtitle]) -> list[Segment]:
    """Reparte los cortes a lo largo del video, ajustados a frases completas."""
    length = min(length, total)
    if count <= 1 or total <= length:
        return [Segment(0.0, min(total, length))]
    step = (total - length) / (count - 1)
    segments = []
    for i in range(count):
        start = i * step
        if subs:
            start = _snap_start(subs, start)
            end = _snap_end(subs, start + length)
            if end - start < length * 0.6:
                end = min(total, start + length)
        else:
            end = start + length
        segments.append(Segment(start, min(total, end), f"Parte {i + 1}"))
    return _dedupe(segments)


def _dedupe(segments: list[Segment]) -> list[Segment]:
    segments = sorted(segments, key=lambda s: s.start)
    result: list[Segment] = []
    for seg in segments:
        if seg.duration < 5:
            continue
        if result and seg.start < result[-1].end - 1:
            continue
        result.append(seg)
    return result


def _blocks(subs: list[Subtitle], block_seconds: float = 20) -> list[Subtitle]:
    """Agrupa subtítulos en bloques para que el prompt quepa en el contexto de Ollama."""
    blocks: list[Subtitle] = []
    for sub in subs:
        if blocks and sub.end - blocks[-1].start <= block_seconds:
            blocks[-1].end = sub.end
            blocks[-1].text += " " + sub.text
        else:
            blocks.append(Subtitle(sub.start, sub.end, sub.text))
    return blocks


def ai_segments(
    subs: list[Subtitle], total: float, count: int, min_len: float, max_len: float, topic: str = ""
) -> list[Segment]:
    """Pide al LLM (Ollama) los momentos con más gancho. Devuelve [] si falla."""
    from app.services import llm

    blocks = _blocks(subs)
    if len(blocks) < 2:
        return []
    listing = "\n".join(
        f"[{i}] {_mmss(b.start)}-{_mmss(b.end)} {b.text[:160]}" for i, b in enumerate(blocks)
    )
    prompt = (
        "Eres editor de YouTube Shorts. Abajo está la transcripción de un video largo "
        "dividida en bloques numerados con su tiempo.\n"
        f"Tema del video: {topic or 'desconocido'}\n"
        f"Elige los {count} fragmentos con más gancho para Shorts. Cada fragmento debe "
        f"entenderse solo, empezar con una frase fuerte y durar entre {int(min_len)} y "
        f"{int(max_len)} segundos (puede abarcar varios bloques seguidos). No se pueden solapar.\n"
        "Responde SOLO con JSON, sin texto extra, con este formato:\n"
        '[{"start_block": 3, "end_block": 5, "title": "Título corto con gancho"}]\n\n'
        f"{listing}"
    )
    try:
        response = llm.generate_response_with_fallback(prompt)
    except Exception as exc:  # el selector por IA es opcional
        logger.warning(f"selección de shorts con IA falló: {exc}")
        return []
    match = re.search(r"\[.*\]", response or "", re.S)
    if not match:
        return []
    try:
        picks = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    segments = []
    for pick in picks if isinstance(picks, list) else []:
        try:
            a, b = int(pick["start_block"]), int(pick["end_block"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= a < len(blocks)) or not (0 <= b < len(blocks)) or b < a:
            continue
        start, end = blocks[a].start, blocks[b].end
        if end - start > max_len:
            end = _snap_end(subs, start + max_len)
        if end - start < min_len:
            end = min(total, _snap_end(subs, start + min_len) if subs else start + min_len)
            if end - start < min_len:
                end = min(total, start + min_len)
        segments.append(Segment(start, end, str(pick.get("title") or "").strip()[:80]))
    return _dedupe(segments)[:count]


def plan_segments(
    total: float,
    count: int,
    min_len: float,
    max_len: float,
    subs: list[Subtitle],
    use_ai: bool,
    topic: str = "",
) -> list[Segment]:
    segments: list[Segment] = []
    if use_ai and subs:
        segments = ai_segments(subs, total, count, min_len, max_len, topic)
    target_len = (min_len + max_len) / 2
    if not segments:
        segments = even_segments(total, count, target_len, subs)
    elif len(segments) < count:
        # Completa con cortes repartidos que no se solapen con los de la IA.
        for seg in even_segments(total, count * 2, target_len, subs):
            if len(segments) >= count:
                break
            if all(seg.end <= s.start or seg.start >= s.end for s in segments):
                segments.append(seg)
    segments = sorted(segments, key=lambda s: s.start)[:count]
    for i, seg in enumerate(segments):
        if not seg.title:
            seg.title = f"Short {i + 1}"
    return segments


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render_vertical(
    source: str,
    output: str,
    mode: str = MODE_BLUR,
    segment: Segment | None = None,
    srt_file: str | None = None,
    bgm_file: str | None = None,
    bgm_volume: float = 0.15,
    font_size: int = 18,
) -> str:
    """Renderiza un 9:16. ``srt_file`` se quema centrado (útil en modo recorte)."""
    work_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(work_dir, exist_ok=True)

    if mode == MODE_CROP:
        video_chain = f"[0:v]scale=-2:{OUT_H},crop={OUT_W}:{OUT_H},setsar=1"
    else:
        video_chain = (
            f"[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
            f"crop={OUT_W}:{OUT_H},boxblur=25:2,eq=brightness=-0.08[bg];"
            f"[fgsrc]scale={OUT_W}:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )

    if srt_file:
        # ffmpeg en Windows no lleva bien rutas absolutas con ":" dentro del filtro;
        # se ejecuta en work_dir y se usan rutas relativas.
        srt_name = os.path.basename(srt_file)
        fonts_rel = os.path.relpath(utils.font_dir(), work_dir).replace("\\", "/")
        style = (
            f"FontName=Be Vietnam Pro,Bold=1,FontSize={font_size},PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,Alignment=2,MarginV=70"
        )
        video_chain += f",subtitles='{srt_name}':fontsdir='{fonts_rel}':force_style='{style}'"
    video_chain += "[v]"

    cmd = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error"]
    if segment:
        cmd += ["-ss", f"{segment.start:.3f}", "-t", f"{segment.duration:.3f}"]
    cmd += ["-i", os.path.abspath(source)]

    audio_map = "0:a?"
    filters = video_chain
    if bgm_file and bgm_volume > 0:
        cmd += ["-stream_loop", "-1", "-i", os.path.abspath(bgm_file)]
        filters += (
            f";[1:a]volume={bgm_volume:.3f}[music];"
            "[0:a][music]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]"
        )
        audio_map = "[a]"

    cmd += [
        "-filter_complex", filters, "-map", "[v]", "-map", audio_map,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
    ]
    if segment:
        cmd += ["-t", f"{segment.duration:.3f}"]
    cmd.append(os.path.basename(output))

    logger.info(f"render 9:16 ({mode}) -> {output}")
    result = subprocess.run(
        cmd, cwd=work_dir, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg falló: {result.stderr.strip()[-800:]}")
    return output


# ---------------------------------------------------------------------------
# Fuentes 16:9 disponibles
# ---------------------------------------------------------------------------

@dataclass
class SourceVideo:
    label: str
    final_video: str            # video con subtítulos y música
    clean_video: str | None     # video solo con voz (combined-N.mp4)
    srt_file: str | None
    topic: str = ""


def list_task_videos(limit: int = 30) -> list[SourceVideo]:
    """Videos terminados por la app, del más reciente al más antiguo."""
    root = utils.task_dir()
    if not os.path.isdir(root):
        return []
    dirs = [os.path.join(root, d) for d in os.listdir(root)]
    dirs = sorted((d for d in dirs if os.path.isdir(d)), key=os.path.getmtime, reverse=True)
    videos = []
    for task in dirs:
        if os.path.isfile(os.path.join(task, "short.json")):
            continue        # es un short 9:16, no un video largo de origen
        finals = sorted(f for f in os.listdir(task) if re.fullmatch(r"final-\d+\.mp4", f))
        if not finals:
            continue
        topic = ""
        script_json = os.path.join(task, "script.json")
        if os.path.isfile(script_json):
            try:
                with open(script_json, encoding="utf-8") as fh:
                    data = json.load(fh)
                params = data.get("params") or {}
                topic = (params.get("video_subject") if isinstance(params, dict) else "") or ""
            except (OSError, ValueError):
                pass
        srt = os.path.join(task, "subtitle.srt")
        for final in finals:
            index = final.split("-")[1].split(".")[0]
            clean = os.path.join(task, f"combined-{index}.mp4")
            when = time.strftime("%d/%m %H:%M", time.localtime(os.path.getmtime(os.path.join(task, final))))
            videos.append(SourceVideo(
                label=f"{topic or os.path.basename(task)[:8]} · #{index} · {when}",
                final_video=os.path.join(task, final),
                clean_video=clean if os.path.isfile(clean) else None,
                srt_file=srt if os.path.isfile(srt) else None,
                topic=topic,
            ))
            if len(videos) >= limit:
                return videos
    return videos


# ---------------------------------------------------------------------------
# Trabajos en segundo plano (la UI los consulta con polling)
# ---------------------------------------------------------------------------

@dataclass
class ShortsJob:
    job_id: str
    output_dir: str
    total: int = 0
    done: int = 0
    status: str = "pending"   # pending | running | complete | failed
    message: str = ""
    outputs: list[dict] = field(default_factory=list)
    export_dir: str | None = None


_jobs: dict[str, ShortsJob] = {}
_jobs_lock = threading.Lock()


def get_job(job_id: str) -> ShortsJob | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def _pick_bgm() -> str | None:
    files = bgm_service.list_bgm_files()
    return random.choice(files) if files else None


def start_job(
    source: SourceVideo,
    *,
    full_vertical: bool,
    count: int = 10,
    min_len: float = 30,
    max_len: float = 59,
    mode: str = MODE_BLUR,
    use_ai: bool = True,
    bgm_volume: float = 0.15,
) -> ShortsJob:
    job_id = utils.get_uuid(remove_hyphen=True)[:12]
    output_dir = utils.storage_dir(os.path.join("shorts", job_id), create=True)
    job = ShortsJob(job_id=job_id, output_dir=output_dir)
    with _jobs_lock:
        _jobs[job_id] = job

    def run():
        job.status = "running"
        try:
            # En modo recorte el subtítulo original quedaría cortado por los lados:
            # se parte del video limpio y se vuelven a quemar los subtítulos centrados.
            reburn = mode == MODE_CROP and source.clean_video and source.srt_file
            video_in = source.clean_video if reburn else source.final_video
            bgm_file = _pick_bgm() if reburn else None
            subs = parse_srt(source.srt_file) if source.srt_file else []
            total = probe_duration(source.final_video)

            if full_vertical:
                job.total = 1
                job.message = "Convirtiendo el video completo a 9:16…"
                srt_copy = None
                if reburn:
                    srt_copy = os.path.join(output_dir, "full.srt")
                    shutil.copyfile(source.srt_file, srt_copy)
                out = render_vertical(
                    video_in, os.path.join(output_dir, "vertical-completo.mp4"), mode,
                    srt_file=srt_copy, bgm_file=bgm_file, bgm_volume=bgm_volume,
                )
                job.outputs.append({"title": "Video completo 9:16", "path": out,
                                    "start": 0.0, "end": total})
                job.done = 1
            else:
                job.message = "Eligiendo los mejores momentos…" if use_ai else "Planificando cortes…"
                segments = plan_segments(total, count, min_len, max_len, subs, use_ai, source.topic)
                job.total = len(segments)
                for i, seg in enumerate(segments, start=1):
                    job.message = f"Renderizando short {i}/{len(segments)}: {seg.title}"
                    srt_copy = None
                    if reburn:
                        srt_copy = os.path.join(output_dir, f"short-{i:02d}.srt")
                        if not write_shifted_srt(subs, seg, srt_copy):
                            srt_copy = None
                    out = render_vertical(
                        video_in, os.path.join(output_dir, f"short-{i:02d}.mp4"), mode,
                        segment=seg, srt_file=srt_copy, bgm_file=bgm_file, bgm_volume=bgm_volume,
                    )
                    job.outputs.append({"title": seg.title, "path": out,
                                        "start": seg.start, "end": seg.end})
                    job.done = i
            with open(os.path.join(output_dir, "shorts.json"), "w", encoding="utf-8") as fh:
                json.dump(job.outputs, fh, ensure_ascii=False, indent=2)
            from app.services import exporter
            job.export_dir = exporter.export_shorts(source.topic, source.final_video, job.outputs)
            job.status = "complete"
            job.message = "Listo"
        except Exception as exc:
            logger.exception("shorts job failed")
            job.status = "failed"
            job.message = str(exc)

    threading.Thread(target=run, name=f"shorts-{job_id}", daemon=True).start()
    return job
