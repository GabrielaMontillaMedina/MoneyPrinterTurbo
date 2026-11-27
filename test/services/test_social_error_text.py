import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from app.config import config
from app.services import llm


def test_provider_error_prefix_still_returns_the_fallback():
    with patch.object(llm, "_generate_response", return_value="Error: provider unavailable") as response:
        actual = llm.generate_social_metadata(video_subject="Storage tips", platform="youtube_shorts")
    assert actual["title"] == "Storage tips"
    assert response.call_count == 1
