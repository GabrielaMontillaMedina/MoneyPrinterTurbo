import os
from unittest.mock import patch

from app.config import config
from app.services import key_check, llm


def test_load_env_file_sets_missing_variables_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comentario\nGROQ_API_KEY="gsk_fake"\nexport OTHER=1\nEXISTING=nuevo\n', encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OTHER", raising=False)
    monkeypatch.setenv("EXISTING", "original")
    loaded = config.load_env_file(str(env))
    assert set(loaded) == {"GROQ_API_KEY", "OTHER"}
    assert os.environ["GROQ_API_KEY"] == "gsk_fake"
    assert os.environ["EXISTING"] == "original"


def test_groq_key_falls_back_to_environment(monkeypatch):
    monkeypatch.setitem(config.app, "groq_api_key", "")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")
    assert key_check.groq_key() == "gsk_from_env"
    monkeypatch.setitem(config.app, "groq_api_key", "gsk_from_settings")
    assert key_check.groq_key() == "gsk_from_settings"


def test_groq_request_uses_env_key_and_groq_endpoint(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env_key")
    settings = {"llm_provider": "groq", "groq_api_key": "", "groq_model_name": "llama-3.1-8b-instant"}
    with patch.object(llm, "OpenAI") as client:
        client.return_value.chat.completions.create.side_effect = RuntimeError("stop here")
        llm._generate_response("hola", app_config=settings)
    kwargs = client.call_args.kwargs
    assert kwargs["api_key"] == "gsk_env_key"
    assert kwargs["base_url"] == "https://api.groq.com/openai/v1"


def test_terms_fall_back_to_ollama_when_groq_fails(monkeypatch):
    monkeypatch.setitem(config.app, "llm_provider", "groq")
    seen = []

    def fake_terms(subject, script, amount=5, match_script_order=False, app_config=None, **_):
        provider = (app_config or config.app).get("llm_provider")
        seen.append(provider)
        return [] if provider == "groq" else ["ocean waves"]

    monkeypatch.setattr(llm, "generate_terms", fake_terms)
    assert llm.generate_terms_with_fallback("s", "text", amount=3) == ["ocean waves"]
    assert seen == ["groq", "ollama"]


def test_response_fallback_only_on_error(monkeypatch):
    monkeypatch.setitem(config.app, "llm_provider", "groq")
    calls = []

    def fake(prompt, app_config=None, **_):
        provider = (app_config or config.app).get("llm_provider")
        calls.append(provider)
        return "Error: 429 rate limit" if provider == "groq" else "ok"

    monkeypatch.setattr(llm, "_generate_response", fake)
    assert llm.generate_response_with_fallback("p") == "ok"
    assert calls == ["groq", "ollama"]


def test_no_fallback_loop_when_already_ollama(monkeypatch):
    monkeypatch.setitem(config.app, "llm_provider", "ollama")
    assert llm.ollama_fallback_config() is None


def test_check_groq_filters_non_text_models(monkeypatch):
    class Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"data": [{"id": "llama-3.3-70b-versatile"}, {"id": "whisper-large-v3"},
                             {"id": "llama-3.1-8b-instant"}, {"id": "meta-llama/llama-guard-4-12b"}]}

    monkeypatch.setattr(key_check.requests, "get", lambda *a, **k: Resp())
    result, models = key_check.check_groq("gsk_fake")
    assert result.ok and models == ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]

    class Denied:
        status_code = 401

    monkeypatch.setattr(key_check.requests, "get", lambda *a, **k: Denied())
    result, models = key_check.check_groq("gsk_fake")
    assert not result.ok and models == []


def test_groq_keys_accepts_several_and_dedupes(monkeypatch):
    monkeypatch.setitem(config.app, "groq_api_key", "gsk_a, gsk_b,\ngsk_a , gsk_c")
    assert key_check.groq_keys() == ["gsk_a", "gsk_b", "gsk_c"]
    assert key_check.groq_key() == "gsk_a"


def test_resilient_terms_try_next_key_then_ollama(monkeypatch):
    monkeypatch.setitem(config.app, "llm_provider", "groq")
    monkeypatch.setitem(config.app, "groq_api_key", "gsk_bad, gsk_good")
    used = []

    def fake_terms(subject, script, amount=5, match_script_order=False, app_config=None, **_):
        cfg = app_config or config.app
        used.append((cfg["llm_provider"], cfg.get("groq_api_key")))
        return ["ok"] if cfg.get("groq_api_key") == "gsk_good" and cfg["llm_provider"] == "groq" else []

    monkeypatch.setattr(llm, "generate_terms", fake_terms)
    assert llm.generate_terms_resilient("s", "t") == ["ok"]
    assert used == [("groq", "gsk_bad"), ("groq", "gsk_good")]

    used.clear()
    monkeypatch.setitem(config.app, "groq_api_key", "gsk_bad")
    assert llm.generate_terms_resilient("s", "t") == []
    assert [u[0] for u in used] == ["groq", "ollama"]


def test_parallel_chunks_keep_script_order(monkeypatch):
    import time as _time
    from app.models.schema import VideoParams
    from app.services import state as sm, webui_task

    monkeypatch.setitem(config.app, "llm_provider", "groq")
    script = "\n".join(f"Paragraph {i} " + "word " * 230 for i in range(5))

    def fake(subject, chunk, amount=3, match_script_order=False):
        n = int(chunk.split()[1])
        _time.sleep(0.05 * (5 - n))          # los últimos terminan antes
        return [f"term{n}"]

    monkeypatch.setattr(llm, "generate_terms_resilient", fake)
    params = VideoParams(video_subject="s", video_script=script)
    terms = webui_task._terms_by_chunk("parallel-test", params)
    assert terms == [f"term{i}" for i in range(5)]
    assert sm.state.get_task("parallel-test")["generation_activity"]["detail"] == "tramo 5 de 5"
