import json
from types import SimpleNamespace

from app.services import material, material_history


def _item(provider, asset_id):
    return SimpleNamespace(provider=provider, source_info={"asset_id": asset_id}, url=f"u{asset_id}")


def test_used_clips_go_last_and_oldest_used_first(tmp_path, monkeypatch):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"pexels:2": 100.0, "pexels:1": 200.0}), encoding="utf-8")
    monkeypatch.setattr(material_history, "_history_path", lambda: str(path))
    items = [_item("pexels", "1"), _item("pexels", "2"), _item("pixabay", "1"), _item("pexels", "3")]
    ordered = material_history.prefer_unused(items)
    assert [(i.provider, i.source_info["asset_id"]) for i in ordered] == [
        ("pixabay", "1"), ("pexels", "3"), ("pexels", "2"), ("pexels", "1")]


def test_unreadable_history_changes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "h.json"
    path.write_text("{roto", encoding="utf-8")
    monkeypatch.setattr(material_history, "_history_path", lambda: str(path))
    items = [_item("pexels", "1"), _item("pexels", "2")]
    assert material_history.prefer_unused(items) == items


def test_mix_uses_every_bank_with_a_key(monkeypatch):
    monkeypatch.setitem(material.config.app, "pexels_api_keys", ["a"])
    monkeypatch.setitem(material.config.app, "pixabay_api_keys", [])
    monkeypatch.setitem(material.config.app, "coverr_api_keys", ["c"])
    monkeypatch.setitem(material.config.app, "nasa_images", False)
    assert material._providers_for_source("mix") == ["pexels", "coverr"]
    monkeypatch.setitem(material.config.app, "nasa_images", True)
    assert material._providers_for_source("mix") == ["pexels", "coverr", "nasa"]
    assert material._providers_for_source("pixabay") == ["pixabay"]


def test_mark_used_records_provider_and_id(tmp_path, monkeypatch):
    monkeypatch.setattr(material_history, "_history_path", lambda: str(tmp_path / "h.json"))
    material_history.mark_used([{"provider": "Pixabay", "asset_id": 7}, {"provider": "pexels"}])
    assert material_history.used_keys() == {"pixabay:7"}
