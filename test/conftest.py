import pytest


@pytest.fixture(autouse=True)
def _isolated_material_history(request, tmp_path, monkeypatch):
    """Los tests no leen ni escriben el historial real de clips usados del usuario.

    Fuera de sus propios tests, el historial no anota nada: así una descarga simulada no
    reordena la siguiente dentro del mismo test (los tests de descarga esperan un orden fijo).
    """
    from app.services import material_history

    monkeypatch.setattr(material_history, "_history_path", lambda: str(tmp_path / "material_history.json"))
    if request.module.__name__.rsplit(".", 1)[-1] != "test_material_history":
        monkeypatch.setattr(material_history, "mark_used", lambda records: None)


@pytest.fixture(autouse=True)
def _moviepy_final_render_by_default(request, monkeypatch):
    """Los tests de generate_video simulan las piezas de MoviePy: prueban ese camino.

    El render rápido con FFmpeg tiene sus propios tests (test_fast_final_render), que lo activan.
    """
    if request.module.__name__.rsplit(".", 1)[-1] == "test_fast_final_render":
        return
    from app.config import config

    monkeypatch.setitem(config.app, "fast_final_render", False)
