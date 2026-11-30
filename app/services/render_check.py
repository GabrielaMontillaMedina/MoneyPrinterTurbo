"""Comprueba y mide los codificadores de video de este equipo (CPU vs Intel Quick Sync, NVENC, AMF).

Que FFmpeg «conozca» un codificador no significa que el equipo lo tenga: h264_nvenc aparece en la
lista aunque no haya tarjeta NVIDIA. Por eso se hace una codificación real y corta.
"""

from __future__ import annotations

import subprocess
import time

from app.utils import utils

CODEC_LABELS = {
    "libx264": "Procesador (compatible)",
    "h264_qsv": "Intel Quick Sync H.264 (gráfica integrada Intel)",
    "hevc_qsv": "Intel Quick Sync HEVC (misma calidad, ~33 % menos peso)",
    "h264_nvenc": "NVIDIA NVENC (tarjeta NVIDIA)",
    "h264_amf": "AMD AMF (gráfica AMD)",
}


def _encode(codec: str, seconds: float, size: str = "1920x1080") -> tuple[bool, float, str]:
    cmd = [utils.get_ffmpeg_binary(), "-hide_banner", "-nostdin", "-v", "error",
           "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={seconds}",
           "-c:v", codec, "-pix_fmt", "yuv420p" if codec == "libx264" else "nv12", "-f", "null", "-"]
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    started = time.perf_counter()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, 0.0, type(exc).__name__
    return done.returncode == 0, time.perf_counter() - started, (done.stderr or "").strip()[-300:]


def available(codec: str) -> bool:
    """True si el codificador funciona de verdad en este equipo (prueba de 1 segundo)."""
    if codec == "libx264":
        return True
    ok, _, _ = _encode(codec, 1, "1280x720")
    return ok


def benchmark(codecs=("libx264", "h264_qsv"), seconds: float = 10) -> dict[str, float | None]:
    """Segundos que tarda cada codificador en codificar `seconds` de video 1080p (None si no funciona)."""
    results: dict[str, float | None] = {}
    for codec in codecs:
        ok, elapsed, _ = _encode(codec, seconds)
        results[codec] = elapsed if ok else None
    return results
