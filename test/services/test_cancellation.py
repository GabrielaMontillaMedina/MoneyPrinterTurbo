import pytest

from app.models import const
from app.models.schema import VideoParams
from app.services import cancellation, state as sm, webui_task


def test_check_raises_only_for_cancelled_task():
    cancellation.check("task-a")                      # no cancelado: no pasa nada
    cancellation.request("task-a")
    with pytest.raises(cancellation.TaskCancelled):
        cancellation.check("task-a")
    cancellation.clear("task-a")
    cancellation.check("task-a")


def test_task_cancelled_is_not_swallowed_by_except_exception():
    cancellation.request("task-b")
    with pytest.raises(cancellation.TaskCancelled):
        try:
            cancellation.check("task-b")
        except Exception:                             # los pasos del motor protegen así cada etapa
            pytest.fail("TaskCancelled no debe atraparse como un error normal")
    cancellation.clear("task-b")


def test_cancelled_while_queued_never_starts(monkeypatch):
    started = []
    monkeypatch.setattr(webui_task.tm, "start", lambda **kw: started.append(kw) or {})
    cancellation.request("task-queued")
    result = webui_task._run_generation("task-queued", VideoParams(video_subject="x"), capture_logs=False)
    assert started == []
    assert result["failed_stage"] == webui_task.CANCELLED_STAGE
    task = sm.state.get_task("task-queued")
    assert task["state"] == const.TASK_STATE_FAILED and task["failed_stage"] == "cancelled"
    assert not cancellation.is_cancelled("task-queued")          # la marca se limpia al terminar


def test_cancel_during_pipeline_is_reported_as_cancelled(monkeypatch):
    def fake_start(**kw):
        cancellation.check(kw["task_id"])            # el motor llega a un punto de control
        return {"videos": []}

    monkeypatch.setattr(webui_task.tm, "start", fake_start)
    monkeypatch.setattr(webui_task.cancellation, "kill_ffmpeg_children", lambda: 0)
    sm.state.update_task("task-running", state=const.TASK_STATE_PROCESSING, progress=60)
    webui_task.cancel_generation("task-running")
    result = webui_task._run_generation("task-running", VideoParams(video_subject="x"), capture_logs=False)
    assert result["failed_stage"] == "cancelled"
    assert sm.state.get_task("task-running")["error"] == "Cancelado por ti"
