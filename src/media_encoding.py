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
import base64
import io
import math
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PyQt6.QtGui import QImageReader

from .media_utils import find_executable, run_media_conversion

MediaKind = Literal["image", "audio"]
MIB = 1024 * 1024
MAX_FILE_BYTES = 32 * MIB
MAX_SECONDS = 1200


@dataclass(frozen=True)
class Attachment:
    kind: MediaKind
    url: str = field(repr=False)
    tokens: int
    seconds: float = 0
    warning: str = ""

    def content(self) -> dict[str, str]:
        return {"type": f"input_{self.kind}", f"{self.kind}_url": self.url}


def data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


async def transcode(data: bytes, source_format: str, kind: MediaKind) -> bytes:
    ffmpeg = find_executable("ffmpeg")
    if not ffmpeg:
        raise ValueError("Install FFmpeg to convert this media format.")
    with tempfile.TemporaryDirectory(prefix="smart-notes-input-") as folder:
        source = Path(folder) / "input"
        await asyncio.to_thread(source.write_bytes, data)
        target = Path(folder) / ("output.png" if kind == "image" else "output.wav")
        options = (
            [
                "-frames:v",
                "1",
                "-vf",
                "scale='min(2048,iw)':'min(2048,ih)':force_original_aspect_ratio=decrease",
            ]
            if kind == "image"
            else [
                "-vn",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                "-t",
                str(MAX_SECONDS + 1),
            ]
        )
        await run_media_conversion(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                source_format,
                "-i",
                str(source),
                *options,
                "-map_metadata",
                "-1",
                str(target),
            ]
        )
        return await asyncio.to_thread(target.read_bytes)


def encode_image(data: bytes, limit: int) -> Attachment:
    source = QBuffer()
    source.setData(QByteArray(data))
    source.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(source)
    fmt = reader.format().data().decode("ascii", "ignore").lower()
    if fmt not in {"jpeg", "jpg", "png", "gif", "webp", "bmp", "tiff", "ico"}:
        raise ValueError("Unsupported or invalid image. Use PNG, JPEG or WebP.")
    size = reader.size()
    if (
        size.width() <= 0
        or size.height() <= 0
        or size.width() * size.height() > 40_000_000
    ):
        raise ValueError("Image dimensions are invalid or exceed 40 megapixels.")
    animated = reader.supportsAnimation() and reader.imageCount() != 1
    warning = "Only the first frame is attached." if animated else ""
    reader.setAutoTransform(True)
    image = reader.read()
    if image.isNull():
        raise ValueError("Could not decode the image.")
    if fmt == "jpg":
        fmt = "jpeg"
    if animated or fmt not in {"jpeg", "png", "webp", "gif"} or len(data) > limit:
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        fmt = "png"
        if not image.save(buffer, "PNG"):
            raise ValueError("Could not convert the image to PNG.")
        data = buffer.data().data()
    if len(data) > limit:
        edge = min(max(image.width(), image.height()), 2048)
        while len(data) > limit and edge >= 512:
            image = image.scaled(
                edge,
                edge,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            buffer = QBuffer()
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            if not image.save(buffer, "WEBP", 88):
                raise ValueError("Could not compress this image.")
            fmt, data = "webp", buffer.data().data()
            edge = edge * 3 // 4
    # Estimate from image patches, never from the serialized data URL.
    patches = math.ceil(image.width() / 32) * math.ceil(image.height() / 32)
    return Attachment(
        "image",
        data_url(f"image/{fmt}", data),
        max(256, math.ceil(1.7 * patches)),
        warning=warning,
    )


def audio_format(data: bytes) -> tuple[str, str]:
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav", "audio/wav"
    if data.startswith(b"OggS"):
        return "ogg", "audio/ogg"
    if data.startswith(b"\x1aE\xdf\xa3") and b"webm" in data[:128]:
        return "matroska", "audio/webm"
    if data[4:8] == b"ftyp":
        return "mov", "audio/mp4"
    if data.startswith(b"fLaC"):
        return "flac", ""
    if data.startswith(b"FORM") and data[8:12] in (b"AIFF", b"AIFC"):
        return "aiff", ""
    if data.startswith(b"\xff") and len(data) > 1 and data[1] & 0xF6 == 0xF0:
        return "aac", ""
    if data.startswith(b"ID3") or (
        data.startswith(b"\xff") and len(data) > 1 and data[1] & 0xE0 == 0xE0
    ):
        return "mp3", "audio/mpeg"
    raise ValueError(
        "Unsupported or invalid audio. Use an audio recording such as MP3 or WAV."
    )


async def audio_seconds(data: bytes, fmt: str) -> float:
    if fmt == "wav":
        try:
            with wave.open(io.BytesIO(data)) as wav:
                return wav.getnframes() / wav.getframerate()
        except (wave.Error, EOFError, ZeroDivisionError):
            pass
    probe = find_executable("ffprobe")
    if not probe:
        # Reserve a conservative duration for compressed speech without FFprobe.
        return max(1, len(data) / 2000)
    with tempfile.TemporaryDirectory(prefix="smart-notes-probe-") as folder:
        path = Path(folder) / "input"
        await asyncio.to_thread(path.write_bytes, data)
        info = await run_media_conversion(
            [
                probe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                fmt,
                "-show_entries",
                "stream=codec_type:format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
        )
    lines = info.decode("ascii", "ignore").splitlines()
    if "audio" not in lines or "video" in lines:
        raise ValueError("Select an audio-only recording.")
    try:
        return float(lines[-1])
    except ValueError:
        return max(1, len(data) / 2000)


async def encode_audio(data: bytes) -> Attachment:
    fmt, mime = audio_format(data)
    if not mime:
        data = await transcode(data, fmt, "audio")
        fmt, mime = "wav", "audio/wav"
    seconds = await audio_seconds(data, fmt)
    if not 0 < seconds <= MAX_SECONDS:
        raise ValueError("Use a recording up to 20 minutes long.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Converted audio exceeds 32 MiB. Use a shorter clip or MP3.")
    url = await asyncio.to_thread(data_url, mime, data)
    return Attachment("audio", url, math.ceil(seconds * 20), seconds)


async def encode_media(kind: MediaKind, data: bytes, limit: int) -> Attachment:
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("Media must be nonempty and at most 32 MiB.")
    try:
        if kind == "image":
            if data[4:12] in (b"ftypavif", b"ftypavis", b"ftypheic", b"ftypmif1"):
                data = await transcode(data, "mov", "image")
            return await asyncio.to_thread(encode_image, data, limit)
        return await encode_audio(data)
    except (OSError, subprocess.SubprocessError):
        raise ValueError(
            "Could not decode this media file. Check the recording or image format."
        ) from None
