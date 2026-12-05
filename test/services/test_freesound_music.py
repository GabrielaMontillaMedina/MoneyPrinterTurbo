"""Música de fondo CC0 desde Freesound: solo dominio público, sin repetir y con respaldo sin red."""
from unittest.mock import patch

from app.config import config
from app.services import freesound_music, video

CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"
BY = "https://creativecommons.org/licenses/by/4.0/"


def _sound(sound_id, license_url=CC0):
    return {"id": sound_id, "name": f"track {sound_id}", "username": "x", "license": license_url,
            "previews": {"preview-hq-mp3": f"https://cdn.example/{sound_id}.mp3"}}


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _setup(monkeypatch, tmp_path, sounds):
    monkeypatch.setattr(freesound_music, "music_dir", lambda: str(tmp_path))
    monkeypatch.setattr(freesound_music.requests, "get", lambda *a, **k: _Resp({"results": sounds}))

    def fake_download(sound):
        path = tmp_path / f"{sound['id']}.mp3"
        path.write_bytes(b"audio")
        return str(path)

    monkeypatch.setattr(freesound_music, "_download", fake_download)


def test_only_cc0_tracks_are_used_and_the_last_one_is_not_repeated(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, [_sound(1), _sound(2, BY), _sound(3)])
    with patch.dict(config.app, {"freesound_api_key": "k"}):
        first = freesound_music.get_track("space ambient")
        second = freesound_music.get_track("space ambient")
    assert {first, second} == {str(tmp_path / "1.mp3"), str(tmp_path / "3.mp3")}


def test_without_network_a_cached_cc0_track_is_reused(monkeypatch, tmp_path):
    (tmp_path / "77.mp3").write_bytes(b"audio")
    monkeypatch.setattr(freesound_music, "music_dir", lambda: str(tmp_path))

    def offline(*_a, **_k):
        raise OSError("sin red")

    monkeypatch.setattr(freesound_music.requests, "get", offline)
    with patch.dict(config.app, {"freesound_api_key": "k"}):
        assert freesound_music.get_track("space ambient") == str(tmp_path / "77.mp3")


def test_nothing_available_means_no_music(monkeypatch, tmp_path):
    monkeypatch.setattr(freesound_music, "music_dir", lambda: str(tmp_path))
    with patch.dict(config.app, {"freesound_api_key": ""}):
        assert freesound_music.get_track("space ambient") == ""


def test_generate_video_asks_freesound_for_the_chosen_style():
    with patch.object(freesound_music, "get_track", return_value="track.mp3") as get_track:
        assert video.get_bgm_file("freesound", "", "dark suspense") == "track.mp3"
    get_track.assert_called_once_with("dark suspense", subject="", script="")


def test_auto_style_follows_the_topic(monkeypatch):
    from app.services import llm
    monkeypatch.setattr(llm, "_generate_response", lambda _p: "Space ambient.")
    assert freesound_music.pick_style("James Webb", "galaxias lejanas") == "space ambient"

    # Si la IA no responde algo válido, se decide por las palabras del tema.
    monkeypatch.setattr(llm, "_generate_response", lambda _p: "Error: sin cuota")
    assert freesound_music.pick_style("El misterio del crimen sin resolver", "") == "dark suspense"
    assert freesound_music.pick_style("Los agujeros negros", "") == "space ambient"
    assert freesound_music.pick_style("", "") == freesound_music.DEFAULT_QUERY
