import json
import os

import pytest

from app.services import exporter


def _task(root, task_id, topic):
    task = root / task_id
    task.mkdir(parents=True)
    (task / "script.json").write_text(json.dumps({"params": {"video_subject": topic}}), encoding="utf-8")
    final = task / "final-1.mp4"
    final.write_bytes(b"video" * 1000)
    return final


def test_delete_video_removes_task_and_its_export_only(tmp_path, monkeypatch):
    tasks, out = tmp_path / "tasks", tmp_path / "out"
    monkeypatch.setattr(exporter.utils, "task_dir", lambda task_id="": str(tasks / task_id) if task_id else str(tasks))
    monkeypatch.setattr(exporter, "output_dir", lambda: out)
    keep = _task(tasks, "keep", "Otro video")
    gone = _task(tasks, "gone", "Galaxias")
    exporter.export_task("keep", [str(keep)], "Otro video")
    exporter.export_task("gone", [str(gone)], "Galaxias")
    (exporter.folder_for("Galaxias", os.path.getmtime(gone)) / "Shorts 10-00").mkdir()

    exporter.delete_video(str(gone))

    assert not (tasks / "gone").exists()
    assert keep.exists()
    assert [p.name for p in out.iterdir()] == [exporter.folder_for("Otro video", os.path.getmtime(keep)).name]


def test_delete_video_refuses_files_outside_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter.utils, "task_dir", lambda task_id="": str(tmp_path / "tasks"))
    other = tmp_path / "elsewhere" / "final-1.mp4"
    other.parent.mkdir()
    other.write_bytes(b"x")
    with pytest.raises(ValueError):
        exporter.delete_video(str(other))
    assert other.exists()
