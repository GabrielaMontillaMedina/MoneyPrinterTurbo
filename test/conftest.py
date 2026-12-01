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
