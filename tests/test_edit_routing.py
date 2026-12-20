import asyncio
import os

import pytest
from fastmcp import FastMCP
from fastmcp.utilities.types import Image as MCPImage


class _FakeProLikeService:
    def __init__(self):
        self.calls = []

    def generate_images(self, **kwargs):
        self.calls.append(("generate", kwargs))
        return [MCPImage(data=b"thumb", format="jpeg")], [
            {
                "full_path": os.path.join(os.getcwd(), "out.png"),
                "width": 1,
                "height": 1,
                "size_bytes": 4,
            }
        ]

    def edit_images(self, **kwargs):
        self.calls.append(("edit", kwargs))
        return [MCPImage(data=b"thumb", format="jpeg")], [
            {
                "full_path": os.path.join(os.getcwd(), "out.png"),
                "width": 1,
                "height": 1,
                "size_bytes": 4,
            }
        ]


class _FakeEnhancedImageService:
    def __init__(self):
        self.calls = []

    def edit_image_by_file_id(self, **kwargs):
        self.calls.append(("file_id", kwargs))
        return [MCPImage(data=b"thumb", format="jpeg")], [
            {
                "full_path": os.path.join(os.getcwd(), "out.png"),
                "width": 1,
                "height": 1,
                "size_bytes": 4,
            }
        ]

    def edit_image_by_path(self, **kwargs):
        self.calls.append(("path", kwargs))
        return [MCPImage(data=b"thumb", format="jpeg")], [
            {
                "full_path": os.path.join(os.getcwd(), "out.png"),
                "width": 1,
                "height": 1,
                "size_bytes": 4,
            }
        ]


class _FakeFilesAPIService:
    def __init__(self):
        self.calls = []

    def create_file_data_part(self, file_id: str):
        self.calls.append(file_id)
        return {"file_data": {"mime_type": "image/png", "uri": "https://example.test/file.png"}}


def _get_generate_image_fn():
    from nanobanana_mcp_server.tools.generate_image import register_generate_image_tool

    server = FastMCP("test")
    register_generate_image_tool(server)
    tool = asyncio.run(server.get_tool("generate_image"))
    assert tool is not None
    return tool.fn


@pytest.mark.unit
def test_edit_mode_pro_routes_to_selected_service_for_path(monkeypatch, tmp_path):
    gen_fn = _get_generate_image_fn()

    src = tmp_path / "src.png"
    src.write_bytes(b"not-a-real-png-but-ok-for-tool")
    out = tmp_path / "out.png"

    pro_service = _FakeProLikeService()
    enhanced = _FakeEnhancedImageService()

    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: pro_service)

    result = gen_fn(
        prompt="make it cooler",
        mode="edit",
        model_tier="pro",
        input_image_path_1=str(src),
        output_path=str(out),
        thinking_level="high",
    )

    assert pro_service.calls, "Expected Pro-like service to be called"
    assert enhanced.calls == []
    assert pro_service.calls[0][0] == "edit"
    assert pro_service.calls[0][1]["output_path"] == str(out)
    assert result.structured_content["model_tier"] == "nb3"
    assert result.structured_content["model_id"] == "gemini-nano-banana-3"


@pytest.mark.unit
def test_edit_mode_nb2_routes_to_selected_service_for_file_id(monkeypatch, tmp_path):
    gen_fn = _get_generate_image_fn()

    nb2_service = _FakeProLikeService()
    enhanced = _FakeEnhancedImageService()
    files_api = _FakeFilesAPIService()

    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: nb2_service)
    monkeypatch.setattr("nanobanana_mcp_server.services.get_files_api_service", lambda: files_api)

    out_dir = tmp_path / "edits"
    out_dir.mkdir()

    result = gen_fn(
        prompt="add a hat",
        mode="edit",
        model_tier="nb2",
        file_id="files/abc123",
        output_path=str(out_dir) + os.sep,
        thinking_level="high",
    )

    assert files_api.calls == ["files/abc123"]
    assert nb2_service.calls, "Expected NB2 service to be called"
    assert enhanced.calls == []
    assert nb2_service.calls[0][0] == "edit"
    assert nb2_service.calls[0][1]["file_data_part"]["file_data"]["uri"].startswith("https://")
    assert nb2_service.calls[0][1]["output_path"].startswith(str(out_dir))
    assert nb2_service.calls[0][1]["thinking_level"].value == "high"
    assert result.structured_content["model_tier"] == "nb3"
    assert result.structured_content["model_id"] == "gemini-nano-banana-3"
    assert result.structured_content["thinking_level"] == "high"


@pytest.mark.unit
def test_generate_mode_nb2_routes_thinking_and_extreme_aspect_ratio(monkeypatch, tmp_path):
    gen_fn = _get_generate_image_fn()

    nb2_service = _FakeProLikeService()
    enhanced = _FakeEnhancedImageService()

    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: nb2_service)

    out_dir = tmp_path / "generated"
    out_dir.mkdir()

    result = gen_fn(
        prompt="make a panorama",
        mode="generate",
        model_tier="nb2",
        thinking_level="high",
        aspect_ratio="4:1",
        output_path=str(out_dir) + os.sep,
    )

    assert nb2_service.calls, "Expected NB2 service to be called"
    assert nb2_service.calls[0][0] == "generate"
    assert nb2_service.calls[0][1]["thinking_level"].value == "high"
    assert nb2_service.calls[0][1]["aspect_ratio"] == "4:1"
    assert result.structured_content["model_tier"] == "nb3"
    assert result.structured_content["thinking_level"] == "high"
    assert result.structured_content["aspect_ratio"] == "4:1"


@pytest.mark.unit
@pytest.mark.parametrize(("given", "forwarded"), [("4k", "4k"), ("8k", "8k"), ("high", None)])
def test_edit_mode_forwards_explicit_resolution(monkeypatch, tmp_path, given, forwarded):
    gen_fn = _get_generate_image_fn()
    src = tmp_path / "src.png"
    src.write_bytes(b"not-a-real-png-but-ok-for-tool")
    service = _FakeProLikeService()
    monkeypatch.setattr("nanobanana_mcp_server.services.get_nb3_image_service", lambda: service)

    gen_fn(
        prompt="make it cooler",
        mode="edit",
        input_image_path_1=str(src),
        output_path=str(tmp_path / "out.png"),
        resolution=given,
    )

    assert service.calls[0][1]["resolution"] == forwarded
