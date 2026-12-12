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

import asyncio
import html
import ntpath
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import unquote

from .media_encoding import MAX_FILE_BYTES, MIB, Attachment, MediaKind, encode_media
from .models import (
    OPENAI_CHAT_MODEL_CATALOG,
    is_available_openai_chat_model,
    provider_model_unavailable,
)
from .prompts import FIELD_PATTERN, get_prompt_fields

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from .models import ChatGPTModel

SOUND = re.compile(r"\[sound:([^\]]+)\]", re.IGNORECASE)
MAX_ATTACHMENTS = 16


@dataclass(frozen=True)
class MediaRef:
    kind: MediaKind
    name: str
    start: int
    end: int


class FieldParser(HTMLParser):
    """Keep offsets into the source so surrounding text and HTML survive intact."""

    def __init__(self, value: str) -> None:
        super().__init__(convert_charrefs=False)
        self.refs: list[MediaRef] = []
        self._value = value
        self._lines = [0, *(match.end() for match in re.finditer("\n", value))]
        self.feed(value)
        self.close()

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._lines[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        src = dict(attrs).get("src")
        if tag in {"img", "audio", "source"} and src:
            start = self._offset()
            self.refs.append(
                MediaRef(
                    "image" if tag == "img" else "audio",
                    unquote(src),
                    start,
                    start + len(self.get_starttag_text() or ""),
                )
            )

    def handle_data(self, data: str) -> None:
        if self.cdata_elem is not None or "[sound:" not in data.lower():
            return
        offset = self._offset()
        for match in SOUND.finditer(self._value, offset):
            if match.start() >= offset + len(data):
                break
            self.refs.append(
                MediaRef("audio", html.unescape(match[1]), match.start(), match.end())
            )


def references(value: str) -> list[MediaRef]:
    if "<" not in value and "[sound:" not in value.lower():
        return []
    return FieldParser(value).refs


def supported_media(
    provider: str, model: str, catalog: list[ChatGPTModel]
) -> set[MediaKind]:
    if provider == "chatgpt":
        # The subscription-sharing route currently excludes audio even when
        # the account catalog advertises it for the underlying model.
        entry = next((m for m in catalog if m.model == model), None)
        return {"image"} if entry and "image" in entry.input_modalities else set()
    legacy_vision = model in {"gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o3"}
    if (
        provider != "openai"
        or provider_model_unavailable(provider, model)
        or not (legacy_vision or is_available_openai_chat_model(model))
    ):
        return set()
    kinds: set[MediaKind] = {"image"}
    if any(
        spec.model == model and spec.audio_input for spec in OPENAI_CHAT_MODEL_CATALOG
    ):
        kinds.add("audio")
    return kinds


def safe_filename(name: str) -> bool:
    return bool(
        name
        and name not in (".", "..")
        and not re.search(r"[/\\:\x00-\x1f]", name)
        and not name.endswith((" ", "."))
        and not ntpath.isreserved(name)
    )


@dataclass(frozen=True)
class MediaSource:
    directory: Path | None
    original: Mapping[str, str] = field(repr=False)
    pending: dict[str, tuple[str, bytes]] = field(default_factory=dict, repr=False)
    accessed: set[str] = field(default_factory=set, repr=False)

    def path(self, name: str) -> Path:
        if self.directory is None or not safe_filename(name):
            raise ValueError("Only local Anki media filenames are supported.")
        root = self.directory.resolve()
        path = root / name
        if path.is_symlink() or path.resolve().parent != root or not path.is_file():
            raise ValueError("Media file is missing or outside this collection.")
        return path

    def read(self, field_name: str, value: str, name: str) -> bytes:
        generated = self.pending.get(field_name)
        if generated and generated[0] == name:
            return generated[1]
        if self.original.get(field_name) != value:
            raise ValueError(
                "Generated text cannot select files from the media folder."
            )
        try:
            path = self.path(name)
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Source file exceeds 32 MiB.")
            with path.open("rb") as stream:
                return stream.read(MAX_FILE_BYTES + 1)
        except OSError:
            raise ValueError("Could not read this note's media file.") from None


def estimate_media_tokens(prompt: str, values: Mapping[str, str]) -> int:
    # Preflight runs before files are decoded. Allow for a screenshot or a short
    # recording per distinct attachment, then measure at dispatch.
    items = {
        (ref.kind, ref.name)
        for name in get_prompt_fields(prompt)
        for ref in references(values.get(name, ""))
    }
    return sum(1700 if kind == "image" else 600 for kind, _ in items)


def preview_media(prompt: str, values: Mapping[str, str], source: MediaSource) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    for name in get_prompt_fields(prompt):
        for ref in references(values.get(name, "")):
            if ref.name in seen:
                continue
            seen.add(ref.name)
            if not safe_filename(ref.name):
                lines.append(f"{name} · external or invalid media reference")
                continue
            try:
                size = source.path(ref.name).stat().st_size
                detail = f"{size / 1024:,.1f} KiB"
            except (OSError, ValueError):
                detail = "missing or unavailable"
            lines.append(f"{name} · {ref.name} · {detail}")
            if len(lines) == MAX_ATTACHMENTS:
                return "\n".join(lines)
    return "\n".join(lines)


class MediaInputs:
    """One field generation, shared by interpolation and current-note tools."""

    def __init__(
        self,
        source: MediaSource,
        values: Mapping[str, str],
        provider: str,
        model: str,
        catalog: list[ChatGPTModel],
        target: str,
    ) -> None:
        self.source = source
        self.values = values
        self.provider = provider
        self.model = model
        self.supported = supported_media(provider, model, catalog)
        self.target = target.lower()
        self.content: list[dict[str, str]] = []
        self.tokens = 0
        self._seconds = 0.0
        self._remaining = 7 * MIB if provider == "chatgpt" else 48 * MIB
        self._sent: dict[tuple[str, str, str], int] = {}
        self.summary: list[str] = []

    def _available(self, name: str) -> list[MediaRef]:
        if name == self.target:
            return []
        return [
            r
            for r in references(self.values.get(name, ""))
            if r.kind in self.supported
            and safe_filename(r.name)
            and (
                self.source.original.get(name) == self.values.get(name)
                or name in self.source.pending
            )
        ]

    def inventory(self) -> dict[str, list[MediaKind]]:
        available: dict[str, list[MediaKind]] = {
            name: [ref.kind for ref in refs]
            for name in self.values
            if (refs := self._available(name))
        }
        self.source.accessed.update(available)
        return available

    async def read(self, name: str, index: int) -> Attachment | str:
        name = name.lower()
        refs = self._available(name)
        if not 0 <= index < len(refs):
            raise ValueError(
                "Choose an available media field and a zero-based attachment index."
            )
        return await self._attach(name, refs[index])

    async def _attach(self, name: str, ref: MediaRef) -> Attachment | str:
        if ref.kind not in self.supported:
            if ref.kind == "audio":
                raise ValueError(
                    f"Audio in {name} requires GPT-6.3 Astra with OpenAI API."
                )
            raise ValueError(
                f"Image input in {name} is unavailable for {self.provider} / {self.model}. Choose a vision model or remove the field reference."
            )
        self.source.accessed.add(name)
        key = (ref.kind, ref.name, name if name in self.source.pending else "")
        if key in self._sent:
            return f"[See {ref.kind} attachment {self._sent[key]} above]"
        if len(self._sent) >= MAX_ATTACHMENTS:
            raise ValueError("Use at most 16 attachments per generated field.")
        try:
            data = await asyncio.to_thread(
                self.source.read, name, self.values[name], ref.name
            )
            item = await encode_media(ref.kind, data, self._remaining * 3 // 4)
        except ValueError as error:
            raise ValueError(f"Cannot attach {ref.kind} from {name}. {error}") from None
        if len(item.url) > self._remaining:
            raise ValueError(
                "Media exceeds the request size limit. Use fewer or smaller attachments."
            )
        if self._seconds + item.seconds > 20 * 60:
            raise ValueError("Use at most 20 minutes of audio per generated field.")
        self._remaining -= len(item.url)
        self._seconds += item.seconds
        self.tokens += item.tokens
        self._sent[key] = len(self._sent) + 1
        self.summary.append(
            f"{name} · {ref.name} · {len(data) / 1024:.1f} KiB · about {item.tokens:,} input tokens {item.warning}".rstrip()
        )
        return item

    async def prepare(self, prompt: str) -> None:
        # Parse field values only. Literal prompt text cannot request local files.
        text: list[str] = []
        cursor = 0
        for match in re.finditer(FIELD_PATTERN, prompt):
            text.append(prompt[cursor : match.start()])
            name = match[1].lower()
            value = self.values.get(name, "")
            start = 0
            for ref in references(value):
                text.append(value[start : ref.start])
                result = await self._attach(name, ref)
                if isinstance(result, str):
                    text.append(result)
                else:
                    text.append(f"[{name} · {ref.kind} attachment {len(self._sent)}]")
                    self.content.append({"type": "input_text", "text": "".join(text)})
                    text.clear()
                    self.content.append(result.content())
                start = ref.end
            text.append(value[start:])
            cursor = match.end()
        text.append(prompt[cursor:])
        if self.content and (suffix := "".join(text)):
            self.content.append({"type": "input_text", "text": suffix})
