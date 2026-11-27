"""Gemini TTS, MiMo TTS and VoxCPM have no speech speed setting to send.

No provider is called: the Gemini and MiMo clients are mocked.
"""

import base64
import io
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

import pytest

from app.services import voice

TEXT = "The ocean covers most of our planet."
# 0.2 s of 24 kHz 16-bit mono silence, the PCM format Gemini TTS returns.
PCM_SILENCE = bytes(9600)


@pytest.fixture
def logged_warnings():
    messages = []
    sink = voice.logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    yield messages
    voice.logger.remove(sink)


