"""
Copyright (C) 2024 Michael Piazza

This file is part of Smart Notes.

Smart Notes is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Smart Notes is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Smart Notes.  If not, see <https://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import wave
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.chat_provider import ChatProvider, payload_length_metrics
from src.chat_usage import ChatUsageTracker
from src.field_processor import FieldProcessor
from src.image_provider import ImageProvider
from src.logger import redact_text
from src.media_encoding import encode_media
from src.media_inputs import (
    MediaInputs,
    MediaSource,
    preview_media,
    references,
    supported_media,
)
from src.models import ChatGPTModel, normalize_built_in_tools_config
from src.tts_provider import TTSProvider
from tests.test_models import (
    function_call_item,
    make_stream_sse_json,
    openai_test_config,
    response_completed_event,
    response_created_event,
)

if TYPE_CHECKING:
    from pathlib import Path

    from anki.decks import DeckId

ASTRA = "gpt-6.3-astra"
# A single transparent pixel for local media tests.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def silent_clip() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(bytes(32000))
    return output.getvalue()


def test_field_references_and_route_capabilities() -> None:
    value = """<IMG alt="first" src='a%20b&amp;c.png'>\n[sound:声&amp;音.mp3] <audio src=two.ogg></audio>"""
    assert [r.name for r in references(value)] == [
        "a b&c.png",
        "声&音.mp3",
        "two.ogg",
    ]
    assert supported_media("openai", "gpt-6.2-astra", []) == {"image"}
    assert supported_media("openai", ASTRA, []) == {"image", "audio"}
    assert not supported_media("custom", ASTRA, [])
    catalog = [
        ChatGPTModel(
            ASTRA, "Astra", (), None, input_modalities=("text", "image", "audio")
        )
    ]
    assert supported_media("chatgpt", ASTRA, catalog) == {"image"}
    assert not supported_media("chatgpt", "unknown", catalog)
    assert not normalize_built_in_tools_config({}).get("anki_read_media")


@pytest.mark.parametrize(
    "filename",
    [
        "../test.png",
        "%2e%2e%2ftest.png",
        r"..\test.png",
        "https://example.org/a",
        "C:/secret",
        "file:///secret",
        "local.txt:stream",
        "missing.png",
    ],
)
async def test_invalid_paths_rejected(tmp_path: Path, filename: str) -> None:
    values = {"x": f'<img src="{filename}">'}
    media = MediaInputs(
        MediaSource(tmp_path, values), values, "openai", ASTRA, [], "answer"
    )
    with pytest.raises(ValueError, match="Cannot attach image"):
        await media.prepare("{{X}}")


async def test_generated_text_cannot_select_media(tmp_path: Path) -> None:
    (tmp_path / "file.png").write_bytes(PNG)
    values = {"x": '<img src="file.png">'}
    media = MediaInputs(
        MediaSource(tmp_path, {"x": ""}),
        values,
        "openai",
        ASTRA,
        [],
        "answer",
    )
    assert not media.inventory()
    with pytest.raises(ValueError, match="Generated text"):
        await media.prepare("{{X}}")


async def test_mixed_references_and_tool_reads(tmp_path: Path) -> None:
    (tmp_path / "a b.png").write_bytes(PNG)
    values = {
        "mixed": 'Before <img src="a%20b.png"> after\n[sound:new.wav] end',
        "other": "[sound:missing.wav]",
        "answer": "[sound:old.wav]",
    }
    source = MediaSource(tmp_path, values, {"mixed": ("new.wav", silent_clip())})
    media = MediaInputs(source, values, "openai", ASTRA, [], "answer")
    await media.prepare("Literal [sound:no.wav] {{Mixed}} {{MIXED}}!")
    assert [p["type"] for p in media.content] == [
        "input_text",
        "input_image",
        "input_text",
        "input_audio",
        "input_text",
    ]
    assert media.content[0]["text"].startswith("Literal [sound:no.wav] Before ")
    assert media.content[2]["text"].startswith(" after\n")
    assert media.content[4]["text"].endswith(" end!")
    assert media.content[1]["image_url"].startswith("data:image/png;base64,")
    assert media.content[3]["audio_url"].startswith("data:audio/wav;base64,")
    assert len(media.summary) == 2 and media.tokens == 276
    assert "base64" not in redact_text(str(media.content))
    assert "answer" not in media.inventory()
    assert isinstance(await media.read("Mixed", 1), str)
    assert source.accessed == {"mixed", "other"}
    with pytest.raises(ValueError, match="index"):
        await media.read("mixed", -1)
    assert "KiB" in preview_media("{{Mixed}}", values, source)
    assert "missing.wav" not in preview_media("{{Mixed}}", values, source)


@pytest.mark.parametrize(
    "provider,model", [("chatgpt", ASTRA), ("openai", "gpt-6.2-sol")]
)
async def test_unsupported_audio_stops_before_reading(
    provider: str, model: str
) -> None:
    values = {"audio": "[sound:x.wav]"}
    media = MediaInputs(
        MediaSource(None, values), values, provider, model, [], "answer"
    )
    assert not media.inventory()
    with pytest.raises(ValueError, match="requires GPT-6.3"):
        await media.prepare("{{audio}}")


@pytest.mark.parametrize("fmt", ["mp3", "flac", "ogg"])
async def test_audio_conversion(fmt: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("Optional FFmpeg is not installed")
    data = subprocess.run(
        [ffmpeg, "-v", "error", "-i", "pipe:0", "-f", fmt, "pipe:1"],
        input=silent_clip(),
        capture_output=True,
        check=True,
    ).stdout
    attached = await encode_media("audio", data, 100000)
    decoded = base64.b64decode(attached.url.split(",")[1])
    assert decoded.startswith(b"RIFF") if fmt == "flac" else decoded == data
    assert attached.tokens > 0


@pytest.mark.parametrize(
    "model,prompt,tools,expected_types,media_tokens",
    [
        (ASTRA, "{{Word}}", True, ["input_text"], 276),
        (
            ASTRA,
            "{{Word}} {{Picture}} {{Audio}}",
            False,
            ["input_text", "input_image", "input_text", "input_audio"],
            276,
        ),
        (
            "gpt-6.2-astra",
            "{{Word}} {{Picture}}",
            False,
            ["input_text", "input_image"],
            256,
        ),
        ("gpt-6.2-astra", "{{Word}}", False, ["input_text"], 0),
    ],
)
async def test_api_field_and_tool_media_with_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    prompt: str,
    tools: bool,
    expected_types: list[str],
    media_tokens: int,
) -> None:
    configuration = openai_test_config()
    configuration.allow_empty_fields = False
    configuration.mcp_servers = []
    configuration.built_in_tools = {
        "anki_search_notes": False,
        "anki_get_deck_overview": False,
        "anki_list_media": tools,
        "anki_read_media": tools,
    }
    configuration.openai_daily_token_budget_enabled = True
    tracker = ChatUsageTracker(state_path=str(tmp_path / "usage.json"))
    for module in ["src.chat_provider", "src.field_processor"]:
        monkeypatch.setattr(f"{module}.config", configuration)
        monkeypatch.setattr(f"{module}.chat_usage_tracker", tracker)
    (tmp_path / "sample.wav").write_bytes(silent_clip())
    (tmp_path / "sample.png").write_bytes(PNG)
    values = {
        "audio": "[sound:sample.wav]",
        "picture": '<img src="sample.png">',
        "word": "hello",
    }
    provider = ChatProvider()
    processor = FieldProcessor(provider, TTSProvider(), ImageProvider())
    payloads: list[dict[str, Any]] = []
    turns: list[list[dict[str, Any]]] = []
    if tools:
        calls = [
            function_call_item(
                call_id=f"c{i}",
                name="anki_read_media",
                arguments=json.dumps({"field": name, "index": 0}),
            )
            for i, name in enumerate(["audio", "picture"])
        ]
        turns.append(
            [response_created_event("r1"), response_completed_event("r1", output=calls)]
        )
    turns.append(
        [response_created_event("r2"), response_completed_event("r2", text="answer")]
    )
    monkeypatch.setattr(
        "src.chat_provider.provider_runtime.stream_sse_json",
        make_stream_sse_json(turns, payloads=payloads),
    )
    summary: list[str] = []
    result = await processor.get_chat_response(
        note_id=1,
        note_type="Basic",
        deck_name="Default",
        field_order=tuple(values),
        values=values,
        deck_id=cast("DeckId", 1),
        prompt=prompt,
        model=model,
        provider="openai",
        field_lower="back",
        temperature=0.5,
        should_convert_to_html=False,
        use_tools=tools,
        media_source=MediaSource(tmp_path, values),
        media_summary=summary,
    )
    assert result == "answer"
    content = payloads[0]["input"][0]["content"]
    assert [item["type"] for item in content] == expected_types
    assert "hello" in content[0]["text"]
    assert len(summary) == (
        2 if tools else len(expected_types) - expected_types.count("input_text")
    )
    if tools:
        assert len(payloads) == 2
        assert "base64" not in str(payloads[0])
        assert {t["name"] for t in payloads[0]["tools"]} == {
            "anki_list_media",
            "anki_read_media",
        }
        followup = payloads[1]["input"]
        assert followup[1]["output"][0]["type"] == "input_image"
        assert followup[-1]["role"] == "user"
        assert followup[-1]["content"][1]["type"] == "input_audio"
        assert payload_length_metrics(followup)[1] < 500
    usage = tracker.get_openai_daily_usage()
    assert media_tokens <= usage.used_input_tokens < 1000
    assert "base64" not in (tmp_path / "usage.json").read_text()
