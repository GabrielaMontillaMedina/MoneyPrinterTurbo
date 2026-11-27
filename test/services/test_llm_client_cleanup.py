import unittest
from unittest.mock import patch
import httpx
from openai import OpenAI
from app.services import llm


class TestLlmClientCleanup(unittest.TestCase):
    def test_sdk_transport_closed_after_success_and_request_failure(self):
        settings = {
            "llm_provider": "ollama",
            "ollama_model_name": "test-model",
            "ollama_base_url": "https://example.test/v1",
        }
        for failed in (False, True):
            with self.subTest(failed=failed):
                def request(req):
                    if failed:
                        raise httpx.ReadTimeout("lost response", request=req)
                    return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 1, "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "valid narration"}}]})
                transport = httpx.Client(transport=httpx.MockTransport(request))

                def create(**kwargs):
                    return OpenAI(**kwargs, max_retries=0, http_client=transport)
                with patch.object(llm, "OpenAI", side_effect=create):
                    result = llm._generate_response("hello", app_config=settings)
                self.assertEqual(result.startswith("Error:"), failed, result)
                self.assertTrue(transport.is_closed)
