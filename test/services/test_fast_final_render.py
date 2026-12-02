"""Render final rápido con FFmpeg: pista de subtítulos PNG + vuelta a MoviePy si falla."""
import os
from unittest.mock import patch

import numpy as np
from moviepy import ColorClip

from app.config import config
from app.models.schema import VideoAspect, VideoParams
from app.services import video


def _fake_clip(_item):
    clip = ColorClip((40, 10), color=(255, 255, 255))
    return clip.with_mask(ColorClip((40, 10), color=1.0, is_mask=True)).with_position(("center", 100))


def _read_entries(list_path):
    lines = open(list_path, encoding="utf-8").read().splitlines()
    assert lines[0] == "ffconcat version 1.0"
    files = [line.split("'")[1] for line in lines if line.startswith("file ")]
    durations = [float(line.split()[1]) for line in lines if line.startswith("duration ")]
    return files, durations


def test_subtitle_track_places_each_cue_at_its_time(tmp_path):
    cues = [((0.5, 1.5), "uno"), ((2.0, 3.0), "dos")]
    list_path, band = video._build_subtitle_track(cues, _fake_clip, (320, 180), 4.0, False, str(tmp_path))
    assert band == (138, 98)
    files, durations = _read_entries(list_path)
    # blanco 0-0.5, uno 0.5-1.5, blanco 1.5-2, dos 2-3, blanco 3-4 (+ repetición final del demuxer)
    assert files == ["blank.png", "s00000.png", "blank.png", "s00001.png", "blank.png", "blank.png"]
    assert durations == [0.5, 1.0, 0.5, 1.0, 1.0]
    assert sum(durations) == 4.0


def test_subtitle_png_has_text_where_moviepy_puts_it(tmp_path):
    from PIL import Image

    cues = [((0.0, 1.0), "uno")]
    _list, (band_x, band_y) = video._build_subtitle_track(cues, _fake_clip, (320, 180), 1.0, False,
                                                          str(tmp_path))
    image = np.asarray(Image.open(tmp_path / "s00000.png"))
    # Solo la franja de subtítulos, con medidas pares; en el video, el texto queda donde lo pone MoviePy.
    assert image.shape[0] % 2 == 0 and image.shape[1] % 2 == 0
    ys, xs = np.nonzero(image[..., 3])
    assert (xs.min() + band_x, xs.max() + band_x, ys.min() + band_y, ys.max() + band_y) == (140, 179, 100, 109)


def test_spring_animation_adds_frames_on_the_output_grid(tmp_path):
    cues = [((1.0, 2.0), "uno")]
    list_path, _band = video._build_subtitle_track(cues, _fake_clip, (320, 180), 3.0, True, str(tmp_path))
    files, durations = _read_entries(list_path)
    anim = [name for name in files if name.startswith("s00000_")]
    # 0,18 s a 30 fps: fotogramas en 1.0, 1.033, ..., 1.167 → 6
    assert len(anim) == 6
    assert all(abs(d - 1 / 30) < 1e-5 for d in durations[1:6])
    assert abs(sum(durations) - 3.0) < 1e-5


def test_overlapping_subtitles_are_left_to_moviepy(tmp_path):
    cues = [((0.0, 2.0), "uno"), ((1.0, 3.0), "dos")]
    assert video._build_subtitle_track(cues, _fake_clip, (320, 180), 4.0, False, str(tmp_path)) is None


def test_generate_video_falls_back_to_moviepy_when_fast_path_fails(tmp_path):
    params = VideoParams(video_subject="x", video_aspect=VideoAspect.landscape,
                         subtitle_enabled=False, bgm_type="", n_threads=1)
    with patch.dict(config.app, {"fast_final_render": True}), \
            patch.object(video, "_render_final_with_ffmpeg", side_effect=RuntimeError("boom")) as fast, \
            patch.object(video, "_open_video_clip_quietly") as opener, \
            patch.object(video, "AudioFileClip"), \
            patch.object(video, "_write_videofile_with_codec_fallback") as writer:
        opener.return_value.__enter__.return_value = ColorClip((32, 32), color=(0, 0, 0), duration=1)
        video.generate_video("in.mp4", "voice.mp3", "", str(tmp_path / "out.mp4"), params)
    fast.assert_called_once()
    writer.assert_called_once()


def test_fast_path_can_be_switched_off(tmp_path):
    with patch.dict(config.app, {"fast_final_render": "false"}):
        assert not video._fast_final_render_enabled()
    with patch.dict(config.app, {"fast_final_render": True}):
        assert video._fast_final_render_enabled()
    assert os.path.isdir(tmp_path)
