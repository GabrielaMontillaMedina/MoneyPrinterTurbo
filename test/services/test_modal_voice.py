import base64
import io
import json
import wave

import pytest

from app.config import config
from app.services import modal_voice, voice


def _code(urls, token="secret-test-token"):
    raw = json.dumps({"u": urls, "t": token}).encode()
    return "vfv1." + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _wav(seconds: float, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "local_voices"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "ivr_Ethan.wav").write_bytes(_wav(0.5))
    (root / "index.json").write_text(json.dumps([
        {"id": "ivr_Ethan", "name": "Ethan", "languages": ["en"], "gender": "male", "ref_text": "Hello there."},
        {"id": "ivr_Missing", "name": "Missing", "languages": ["fr"], "gender": "female", "ref_text": ""},
    ]), encoding="utf-8")
    monkeypatch.setitem(config.app, "modal_voice_library", str(root))
    monkeypatch.setitem(config.app, "modal_voice_code", _code({"omnivoice": "https://omni.example"}))
    monkeypatch.setitem(config.app, "modal_voice_engine", "omnivoice")
    monkeypatch.setitem(config.app, "modal_voice_parallel", 2)
    return root


def test_parse_code_reads_urls_and_token():
    conn = modal_voice.parse_code(_code({"omnivoice": "https://a.run/", "qwen": "https://b.run"}))
    assert conn["urls"] == {"omnivoice": "https://a.run", "qwen": "https://b.run"}
    assert conn["token"] == "secret-test-token"
    with pytest.raises(ValueError):
        modal_voice.parse_code("abc")
    with pytest.raises(ValueError):
        modal_voice.parse_code("vfv1.%%%")


def test_list_voices_skips_entries_without_reference_audio(library):
    voices = modal_voice.list_voices()
    assert [(v.id, v.language, v.gender) for v in voices] == [("ivr_Ethan", "en", "hombre")]
    assert voices[0].voice_name == "modal:ivr_Ethan"


def test_split_chunks_keeps_whole_sentences():
    text = "First sentence. Second one! " + "Long " * 70 + "end.\n\nNew paragraph here."
    chunks = modal_voice.split_chunks(text, limit=60)
    assert chunks[0] == "First sentence. Second one!"
    assert chunks[-1] == "New paragraph here."
    assert all(c.strip() for c in chunks)


def test_tts_resends_reference_once_and_builds_timeline(library, tmp_path, monkeypatch):
    calls = []

    class Resp:
        def __init__(self, status, content=b""):
            self.status_code, self.content = status, content

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, dict(json), headers["Authorization"]))
        if "ref_audio_b64" not in json and len(calls) == 1:
            return Resp(409, b'{"error": "ref_unknown"}')
        return Resp(200, _wav(1.0 if "First" in json["text"] else 2.0))

    monkeypatch.setattr(modal_voice.requests, "post", fake_post)
    out = tmp_path / "audio.mp3"
    sub = voice.tts("First sentence here. " + "Second part of the script, much longer than the first. " * 6,
                    "modal:ivr_Ethan", 1.0, str(out))

    assert sub is not None and out.exists()
    assert calls[0][1].get("ref_audio_b64") is None and "ref_audio_b64" in calls[1][1]
    assert sum("ref_audio_b64" in c[1] for c in calls) == 1         # la voz se sube una sola vez
    assert all(c[0] == "https://omni.example/tts" and c[2] == "Bearer secret-test-token" for c in calls)
    assert all(c[1]["language"] == "en" for c in calls)
    assert sub.offset[0][0] == 0 and sub.offset[-1][1] == pytest.approx(sub.duration * 1e7, rel=1e-6)
    assert voice.get_audio_duration(str(out)) == pytest.approx(sub.duration, abs=0.2)


def test_timeline_produces_a_full_subtitle_file(library, tmp_path, monkeypatch):
    class Resp:
        status_code = 200

        def __init__(self, seconds):
            self.content = _wav(seconds)

    monkeypatch.setattr(modal_voice.requests, "post",
                        lambda url, json=None, **k: Resp(0.08 * len(json["text"])))
    script = ("Rome did not fall in a single day. It had been cracking from within for centuries.\n\n"
              "To understand how, we must go back three generations, to a border that could no longer be held.")
    sub = voice.tts(script, "modal:ivr_Ethan", 1.0, str(tmp_path / "audio.mp3"))
    srt = tmp_path / "subtitle.srt"
    voice.create_subtitle(sub_maker=sub, text=script, subtitle_file=str(srt))
    content = srt.read_text(encoding="utf-8")
    assert "Rome did not fall in a single day" in content
    assert "to a border that could no longer be held" in content
    assert content.count("-->") == len(sub.subs)


def test_tts_reports_rejected_password(library, tmp_path, monkeypatch):
    class Resp:
        status_code, content = 401, b""

    monkeypatch.setattr(modal_voice.requests, "post", lambda *a, **k: Resp())
    assert modal_voice.tts("Hello world.", "modal:ivr_Ethan", 1.0, str(tmp_path / "a.mp3")) is None


def test_estimate_cost():
    assert modal_voice.estimate_cost(150 * 15, "omnivoice") == pytest.approx(0.11)
    assert modal_voice.estimate_cost(150 * 15, "qwen") == pytest.approx(0.59)
