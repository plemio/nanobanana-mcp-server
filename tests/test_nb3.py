from unittest.mock import Mock

import pytest
from google.genai import types as gx

from nanobanana_mcp_server.config.constants import MAX_INPUT_IMAGES_BY_TIER
from nanobanana_mcp_server.config.settings import (
    ModelSelectionConfig,
    ModelTier,
    NanoBanana2Config,
    NanoBanana3Config,
    ProImageConfig,
    ServerConfig,
)
from nanobanana_mcp_server.core.exceptions import ValidationError
from nanobanana_mcp_server.services.gemini_client import GeminiClient
from nanobanana_mcp_server.services.model_selector import ModelSelector
from nanobanana_mcp_server.services.pro_image_service import ProImageService


def _client(model_config):
    client = GeminiClient(ServerConfig(gemini_api_key="test-key"), model_config)
    client._client = Mock()
    client._client.models = Mock()
    client._client.models.generate_content = Mock(return_value=Mock())
    return client


def _service(model_config):
    return ProImageService(_client(model_config), model_config, None)


def _selector():
    flash, pro, nb2, nb3 = Mock(), Mock(), Mock(), Mock()
    return ModelSelector(flash, pro, nb2, ModelSelectionConfig(), nb3_service=nb3), nb3


@pytest.mark.unit
def test_nb3_tier_and_config():
    assert ModelTier("nb3") is ModelTier.NB3
    config = NanoBanana3Config()
    assert config.model_name == "gemini-nano-banana-3"
    assert config.supports_8k is True
    assert config.supports_extreme_aspect_ratios is True
    assert config.supports_thinking is True
    assert ProImageConfig().supports_8k is False
    assert NanoBanana2Config().supports_8k is False
    assert MAX_INPUT_IMAGES_BY_TIER["nb3"] == 14


@pytest.mark.unit
def test_explicit_nb3_selects_nb3_service_and_info():
    selector, nb3 = _selector()
    service, tier = selector.select_model("a mug", requested_tier=ModelTier.NB3)
    assert service is nb3
    assert tier is ModelTier.NB3
    assert selector.get_model_info(ModelTier.NB3)["model_id"] == "gemini-nano-banana-3"


@pytest.mark.unit
def test_auto_selection_never_picks_nb3():
    selector, _ = _selector()
    for kwargs in ({"resolution": "8k"}, {"thinking_level": "high"}, {"n": 4}):
        _, tier = selector.select_model("a mug", requested_tier=ModelTier.AUTO, **kwargs)
        assert tier in (ModelTier.NB2, ModelTier.PRO)


@pytest.mark.unit
def test_8k_maps_to_image_size_8k_for_nb3():
    client = _client(NanoBanana3Config())
    client.generate_content(contents=["x"], config={"resolution": "8k"})
    sent = client._client.models.generate_content.call_args.kwargs
    assert sent["model"] == "gemini-nano-banana-3"
    assert sent["config"].image_config.image_size == "8K"


@pytest.mark.unit
def test_nb3_thinking_level_becomes_thinking_config():
    client = _client(NanoBanana3Config())
    client.generate_content(contents=["x"], config={"thinking_level": "high"})
    sent = client._client.models.generate_content.call_args.kwargs["config"]
    assert sent.thinking_config.thinking_level == gx.ThinkingLevel.HIGH


@pytest.mark.unit
@pytest.mark.parametrize("config", [ProImageConfig(), NanoBanana2Config()])
def test_8k_rejected_for_other_models(config):
    service = _service(config)
    with pytest.raises(ValidationError, match="nb3"):
        service.generate_images(prompt="a mug", resolution="8k")
    service.gemini_client._client.models.generate_content.assert_not_called()


@pytest.mark.unit
def test_nb3_accepts_8k():
    service = _service(NanoBanana3Config())
    with pytest.raises(Exception) as raised:  # noqa: PT011 - the mocked response carries no image
        service.generate_images(prompt="a mug", resolution="8k")
    assert not isinstance(raised.value, ValidationError)
    sent = service.gemini_client._client.models.generate_content.call_args.kwargs
    assert sent["config"].image_config.image_size == "8K"
