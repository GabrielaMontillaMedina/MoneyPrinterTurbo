"""Fluxion AI 接入回归：使用真实 SDK 编解码，HTTP 层不访问外网或消耗额度。"""

import json
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from app.config import config
from app.models.llm_provider import get_llm_provider
from app.services import llm





