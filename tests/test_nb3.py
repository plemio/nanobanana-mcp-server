import asyncio
import os
from unittest.mock import Mock

import pytest
from fastmcp import FastMCP
from fastmcp.utilities.types import Image as MCPImage

from nanobanana_mcp_server.config.settings import MODEL_ID, NanoBanana3Config, ServerConfig
from nanobanana_mcp_server.core.exceptions import ValidationError
from nanobanana_mcp_server.services.gemini_client import GeminiClient
from nanobanana_mcp_server.services.pro_image_service import ProImageService


def _client():
    client = GeminiClient(ServerConfig(gemini_api_key="test-key"), NanoBanana3Config())
    client._client = Mock()
    client._client.models = Mock()
    client._client.models.generate_content = Mock(return_value=Mock())
    return client


class _FakeService:
    def __init__(self):
        self.calls = []

    def generate_images(self, **kwargs):
        self.calls.append(kwargs)
        return [MCPImage(data=b"thumb", format="jpeg")], [
            {"full_path": os.path.join(os.getcwd(), "out.png"), "width": 1, "height": 1}
        ]


def _server():
    from nanobanana_mcp_server.tools.generate_image import register_generate_image_tool

    server = FastMCP("test")
    register_generate_image_tool(server)
    return server


@pytest.mark.unit
def test_only_one_model_exists():
    assert MODEL_ID == "gemini-nano-banana-3"
    assert NanoBanana3Config().model_name == MODEL_ID
    with pytest.raises(ImportError):
        from nanobanana_mcp_server.services import model_selector  # noqa: F401
    with pytest.raises(ImportError):
        from nanobanana_mcp_server.config.settings import ModelTier  # noqa: F401


@pytest.mark.unit
def test_schema_offers_no_model_choice():
    tool = asyncio.run(_server().get_tool("generate_image"))
    assert "model_tier" not in tool.parameters["properties"]
    assert "resolution" in tool.parameters["properties"]


@pytest.mark.unit
@pytest.mark.parametrize("old_value", ["flash", "pro", "nb2", "nb3", "auto", "something-else", None])
def test_old_model_tier_values_are_accepted_and_ignored(monkeypatch, old_value):
    service = _FakeService()
    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: service)
    arguments = {"prompt": "a ceramic mug", "resolution": "2k"}
    if old_value is not None:
        arguments["model_tier"] = old_value

    result = asyncio.run(_server().call_tool("generate_image", arguments))

    assert len(service.calls) == 1
    assert service.calls[0]["resolution"] == "2k"
    assert result.structured_content["model_id"] == "gemini-nano-banana-3"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("resolution", "image_size"),
    [("1k", "1K"), ("2K", "2K"), ("4k", "4K"), ("8k", "8K"), ("high", "1K")],
)
def test_documented_sizes_map_exactly(resolution, image_size):
    client = _client()
    client.generate_content(contents=["x"], config={"resolution": resolution})
    sent = client._client.models.generate_content.call_args.kwargs
    assert sent["model"] == "gemini-nano-banana-3"
    assert sent["config"].image_config.image_size == image_size


@pytest.mark.unit
@pytest.mark.parametrize("resolution", ["0.5k", "512", "16k", "", "hd"])
def test_unsupported_sizes_fail_clearly(resolution):
    service = ProImageService(_client(), NanoBanana3Config(), None)
    with pytest.raises(ValidationError, match="Unsupported resolution"):
        service.generate_images(prompt="a mug", resolution=resolution)
    service.gemini_client._client.models.generate_content.assert_not_called()


@pytest.mark.unit
def test_tool_rejects_half_k_before_any_call(monkeypatch):
    service = _FakeService()
    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: service)
    with pytest.raises(Exception, match="0.5k"):
        asyncio.run(
            _server().call_tool("generate_image", {"prompt": "a mug", "resolution": "0.5k"})
        )
    assert service.calls == []


@pytest.mark.unit
def test_default_size_is_unchanged():
    import inspect

    from nanobanana_mcp_server.tools.generate_image import register_generate_image_tool

    server = FastMCP("test")
    register_generate_image_tool(server)
    tool = asyncio.run(server.get_tool("generate_image"))
    assert inspect.signature(tool.fn).parameters["resolution"].default == "high"


@pytest.mark.unit
def test_extreme_aspect_ratio_and_thinking_supported():
    config = NanoBanana3Config()
    assert config.supports_extreme_aspect_ratios is True
    assert config.supports_thinking is True
