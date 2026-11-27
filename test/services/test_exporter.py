import json
import os
import time

from app.config import config
from app.services import exporter
from app.utils import utils


def _setup(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    out = tmp_path / "Videos" / "Splicer"
    monkeypatch.setitem(config.app, "output_dir", str(out))
    monkeypatch.setattr(utils, "storage_dir", lambda sub="", create=False: str(storage / sub) if sub else str(storage))
    monkeypatch.setattr(utils, "task_dir", lambda sub="": str(storage / "tasks" / sub))
    return storage, out


def test_safe_name_strips_windows_invalid_characters():
    assert exporter.safe_name('La caída: "Roma" / 476?') == "La caída Roma 476"
    assert exporter.safe_name("   ") == "Video sin título"
    assert len(exporter.safe_name("x" * 200)) == 80


def test_export_task_creates_readable_folder_with_video_and_subtitles(tmp_path, monkeypatch):
    storage, out = _setup(tmp_path, monkeypatch)
    task = storage / "tasks" / "3f9a2c11"
    task.mkdir(parents=True)
    video = task / "final-1.mp4"
    video.write_bytes(b"video")
    (task / "subtitle.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHola\n", encoding="utf-8")
    (task / "script.json").write_text(json.dumps({"params": {"video_subject": "La caída de Roma"}}), encoding="utf-8")

    folder = exporter.export_task("3f9a2c11", [str(video)])

    date = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(video)))
    assert folder == str(out / f"{date} · La caída de Roma")
    assert (out / f"{date} · La caída de Roma" / "La caída de Roma.mp4").read_bytes() == b"video"
    assert (out / f"{date} · La caída de Roma" / "La caída de Roma.srt").exists()


def test_export_task_without_videos_returns_none(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert exporter.export_task("x", []) is None


def test_export_shorts_goes_next_to_its_source_video(tmp_path, monkeypatch):
    storage, out = _setup(tmp_path, monkeypatch)
    source = storage / "tasks" / "abc" / "final-1.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"v")
    clips = []
    for i in (1, 2):
        clip = tmp_path / f"short-0{i}.mp4"
        clip.write_bytes(b"s")
        clips.append({"title": f"Gancho {i}: ¿por qué?", "path": str(clip)})

    folder = exporter.export_shorts("Roma", str(source), clips)

    date = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(source)))
    assert folder.startswith(str(out / f"{date} · Roma" / "Shorts "))
    assert sorted(os.listdir(folder)) == ["01 · Gancho 1 ¿por qué.mp4", "02 · Gancho 2 ¿por qué.mp4"]


def test_clear_cache_empties_cache_dirs_but_keeps_videos(tmp_path, monkeypatch):
    storage, _ = _setup(tmp_path, monkeypatch)
    (storage / "cache_videos").mkdir(parents=True)
    (storage / "cache_videos" / "clip.mp4").write_bytes(b"x" * 1000)
    (storage / "temp").mkdir()
    (storage / "temp" / "preview.mp3").write_bytes(b"y" * 24)
    (storage / "tasks" / "t1").mkdir(parents=True)
    (storage / "tasks" / "t1" / "final-1.mp4").write_bytes(b"keep")

    assert exporter.cache_size() == 1024
    assert exporter.clear_cache() == 1024
    assert exporter.cache_size() == 0
    assert (storage / "tasks" / "t1" / "final-1.mp4").exists()


def test_human_size():
    assert exporter.human_size(512) == "512 B"
    assert exporter.human_size(5 * 1024 * 1024) == "5.0 MB"
