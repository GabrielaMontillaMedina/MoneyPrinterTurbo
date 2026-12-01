from app.models.schema import VideoAspect
from app.services import material


def test_art_source_uses_only_museums(monkeypatch):
    monkeypatch.setitem(material.config.app, "smithsonian_api_key", "")
    assert material._providers_for_source("art") == ["met", "artic"]
    monkeypatch.setitem(material.config.app, "smithsonian_api_key", "k")
    assert material._providers_for_source("art") == ["met", "artic", "smithsonian"]


def test_artic_keeps_public_domain_landscapes(monkeypatch):
    data = {"data": [
        {"id": 1, "image_id": "abc", "is_public_domain": True, "artist_title": "Monet",
         "thumbnail": {"width": 3000, "height": 2000}},
        {"id": 2, "image_id": "def", "is_public_domain": True, "thumbnail": {"width": 1000, "height": 2000}},
        {"id": 3, "image_id": "ghi", "is_public_domain": False, "thumbnail": {"width": 3000, "height": 2000}},
        {"id": 4, "image_id": None, "is_public_domain": True, "thumbnail": {"width": 3000, "height": 2000}},
    ]}
    monkeypatch.setattr(material, "_get_json", lambda *a, **k: data)
    items = material.search_videos_artic("water lilies", 5, VideoAspect.landscape)
    assert [i.source_info["asset_id"] for i in items] == ["1"]
    assert items[0].url.startswith("https://www.artic.edu/iiif/2/abc/full/1686,/0/default.jpg#clip=8")
    assert material._is_still_image_url(items[0].url)


def test_smithsonian_keeps_only_cc0_high_res_images(monkeypatch):
    monkeypatch.setitem(material.config.app, "smithsonian_api_key", "k")

    def row(access, label="High-resolution JPEG", ids="SAAM-1"):
        return {"content": {"descriptiveNonRepeating": {"record_link": "https://americanart.si.edu/x",
                "online_media": {"media": [{"type": "Images", "idsId": ids, "usage": {"access": access},
                                            "resources": [{"label": label, "url": f"https://ids.si.edu/ids/download?id={ids}.jpg",
                                                           "width": 3000, "height": 2000}]}]}}}}
    data = {"response": {"rows": [row("CC0"), row("Usage conditions apply", ids="SAAM-2"),
                                  row("CC0", label="Screen Image", ids="SAAM-3")]}}
    monkeypatch.setattr(material, "_get_json", lambda *a, **k: data)
    assert [i.source_info["asset_id"] for i in material.search_videos_smithsonian("river", 5, VideoAspect.landscape)] == ["SAAM-1"]


def test_smithsonian_without_key_returns_nothing(monkeypatch):
    monkeypatch.setitem(material.config.app, "smithsonian_api_key", "")
    assert material.search_videos_smithsonian("river", 5, VideoAspect.landscape) == []


def test_still_fallbacks_point_to_lighter_versions():
    assert material._still_fallback_url("https://images-assets.nasa.gov/image/X/X~orig.jpg").endswith("X~large.jpg")
    assert "/web-large/" in material._still_fallback_url("https://images.metmuseum.org/CRDImages/ep/original/a.jpg")
    assert material._still_fallback_url("https://ids.si.edu/ids/download?id=SAAM-1.jpg").endswith("SAAM-1_screen")
    assert "/full/843,/" in material._still_fallback_url("https://www.artic.edu/iiif/2/abc/full/1686,/0/default.jpg")
