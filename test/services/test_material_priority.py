from app.models.schema import MaterialInfo
from app.services import material, material_history


def _item(asset_id, duration):
    item = MaterialInfo()
    item.provider = "pexels"
    item.url = f"https://example.com/{asset_id}.mp4"
    item.duration = duration
    item.source_info = {"provider": "pexels", "asset_id": asset_id}
    return item


def test_new_short_clips_first_then_new_long_then_used(monkeypatch):
    monkeypatch.setattr(material_history, "used_keys", lambda: {"pexels:used"})
    monkeypatch.setattr(material_history, "prefer_unused", lambda items: list(items))
    items = [
        _item("long1", 120),
        _item("used", 10),
        _item("short1", 12),
        _item("long2", 45),
        _item("short2", 30),
    ]

    ordered = [i.source_info["asset_id"] for i in material._download_priority(items)]

    assert ordered == ["short1", "short2", "long1", "long2", "used"]
