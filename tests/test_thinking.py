from unittest.mock import Mock

import pytest
from google.genai import types as gx

from nanobanana_mcp_server.config.settings import NanoBanana3Config, ServerConfig
from nanobanana_mcp_server.services.gemini_client import GeminiClient


@pytest.mark.unit
def test_thinking_level_becomes_thinking_config():
    client = GeminiClient(ServerConfig(gemini_api_key="test-key"), NanoBanana3Config())
    client._client = Mock()
    client._client.models = Mock()
    client._client.models.generate_content = Mock(return_value=Mock())

    client.generate_content(contents=["test prompt"], config={"thinking_level": "high"})

    sent_config = client._client.models.generate_content.call_args.kwargs["config"]
    assert sent_config.thinking_config.thinking_level == gx.ThinkingLevel.HIGH
