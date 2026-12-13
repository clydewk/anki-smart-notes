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

from collections.abc import ItemsView, KeysView
from dataclasses import dataclass
from typing import Any


@dataclass
class MockConfig:
    prompts_map: Any
    allow_empty_fields: bool = False
    chat_provider: str = "openai"
    chat_model: str = "gpt-4o-mini"
    chat_temperature: int = 0
    chat_reasoning_effort: Any = None
    chat_markdown_to_html: bool = False
    chat_use_tools: bool = False
    tts_voice_pool: Any = None
    tts_provider: str = "openai"
    tts_voice: str = "alloy"
    tts_model: str = "tts-1"
    tts_strip_html: bool = True
    image_provider: str = "openai"
    image_model: str = "gpt-image-1.5"
    image_aspect_ratio: Any = None
    image_resolution: Any = None
    image_output_format: Any = None
    image_quality: Any = None
    image_generation_quality: Any = None
    openai_api_key: str = "test-openai-key"
    anthropic_api_key: str = ""
    deepseek_api_key: str = ""
    google_api_key: str = ""
    elevenlabs_api_key: str = ""
    fish_api_key: str = ""
    replicate_api_key: str = ""
    openai_fast_mode_enabled: bool = False
    chatgpt_service_tier: str = "auto"
    openai_daily_token_budget_enabled: bool = False
    openai_daily_token_budget: int = 1_000_000
    custom_providers: Any = None
    mcp_servers: Any = None
    built_in_tools: Any = None
    provider_settings: Any = None
    auth_token: str = ""
    uuid: str = "test-uuid-12345"
    debug: bool = True
    did_migrate_tts_voice_pool: bool = True

    def __getattr__(self, name: str) -> Any:
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


class MockNote:
    id: int = 1
    mid: int = 1

    def __init__(self, note_type: str, data: dict[str, str]) -> None:
        self._note_type = note_type
        self._data = data

    def note_type(self) -> dict[str, str]:
        return {"name": self._note_type}

    def __getitem__(self, key: str) -> str:
        return self._data[key]

    def __setitem__(self, key: str, value: str) -> None:
        self._data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def items(self) -> ItemsView[str, str]:
        return self._data.items()

    def keys(self) -> KeysView[str]:
        return self._data.keys()

    def fields(self) -> KeysView[str]:
        return self._data.keys()


def p(value: str) -> str:
    return f"p_{value}"
