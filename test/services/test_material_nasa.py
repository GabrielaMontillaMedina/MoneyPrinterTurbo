from app.models.schema import VideoAspect
from app.services import material


class _Response:
    def __init__(self, items):
        self._items = items

    def raise_for_status(self):
        pass

    def json(self):
        return {"collection": {"items": self._items}}


def _entry(nasa_id, title, width=1280, height=720, description="", keywords=()):
    return {"data": [{"nasa_id": nasa_id, "media_type": "image", "title": title, "center": "JPL",
                      "description": description, "keywords": list(keywords)}],
            "links": [{"href": "x", "width": width, "height": height}]}


def test_nasa_search_keeps_space_images_and_drops_people_copyright_and_wrong_shape(monkeypatch):
    entries = [
        _entry("PIA1", "Andromeda Galaxy"),
        _entry("PIA2", "Team meeting at JPL"),
        _entry("PIA3", "Nebula", description="Image copyright Jane Doe"),
        _entry("PIA4", "Tall nebula", width=600, height=1200),
    ]
    monkeypatch.setattr(material, "trace_http_call", lambda *a, **k: _Response(entries))
    items = material.search_videos_nasa("galaxy", 5, VideoAspect.landscape)
    assert [i.source_info["asset_id"] for i in items] == ["PIA1"]
    item = items[0]
    assert item.provider == "nasa" and item.duration == 8
    assert item.url.startswith("https://images-assets.nasa.gov/image/PIA1/PIA1~orig.jpg#clip=8&size=1920x1080")


def test_galaxy_term_only_keeps_images_that_name_a_galaxy(monkeypatch):
    launch_photos = [
        _entry("NHQ1", "Ariane 5 Rollout with James Webb Space Telescope",
               description="Program Scientist waits for the rocket", keywords=["James Webb Space Telescope"]),
        _entry("NHQ2", "James Webb Space Telescope Launch", keywords=["JWST"]),
    ]
    galaxies = [_entry("PIA9", "Galaxy NGC 55"), _entry("NHQ3", "James Webb Space Telescope Launch")]
    queries = []

    def fake_call(_method, _get, url, **_kw):
        queries.append(url)
        return _Response(launch_photos if "Webb" in url else galaxies)

    monkeypatch.setattr(material, "trace_http_call", fake_call)
    items = material.search_videos_nasa("James Webb galaxies", 5, VideoAspect.landscape)
    # Las fotos del lanzamiento se descartan y se repite la búsqueda sin el nombre del telescopio.
    assert [i.source_info["asset_id"] for i in items] == ["PIA9"]
    assert len(queries) == 2 and "q=galaxies" in queries[1]
    assert items[0].source_info["search_term"] == "James Webb galaxies"


def test_space_terms_drop_stock_videos_that_are_not_about_space():
    term = "infrared stretched light space"
    assert material._off_theme(term, "360-fisheye-view-of-highway-traffic-40890140")
    assert material._off_theme(term, "a-man-singing-using-a-vintage-microphone-8040199")
    assert not material._off_theme(term, "illuminating-abstract-purple-nebula-animation-36502226")
    assert not material._off_theme(term, "galaxy, universe, stars")          # etiquetas de Pixabay
    # Fuera del espacio no se filtra nada, ni cuando el vídeo no trae descripción.
    assert not material._off_theme("city traffic night", "360-fisheye-view-of-highway-traffic")
    assert not material._off_theme(term, "")


def test_nasa_search_failure_returns_nothing(monkeypatch):
    def boom(*a, **k):
        raise OSError("sin red")
    monkeypatch.setattr(material, "trace_http_call", boom)
    assert material.search_videos_nasa("galaxy", 5, VideoAspect.landscape) == []
