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

import random
from dataclasses import dataclass, field

from .models import (
    GEMINI_METADATA_TTS_MODELS,
    OPENAI_REALTIME_TTS_MODELS,
    TTSDeliveryMode,
    TTSVoiceTarget,
)

LANGUAGE_ALIASES = {
    "arabic": "ar",
    "chinese": "zh",
    "chinese (mandarin)": "zh",
    "english": "en",
    "english (united states)": "en-us",
    "french": "fr",
    "french (france)": "fr-fr",
    "german": "de",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "spanish (spain)": "es-es",
    "swedish": "sv",
    "vietnamese": "vi",
    "vietnamese (north)": "vi",
}


def normalize_tts_language(language: str | None) -> str | None:
    if not language:
        return None
    normalized = language.strip().lower().replace("_", "-")
    if not normalized:
        return None
    return LANGUAGE_ALIASES.get(normalized, normalized)


def tts_language_matches(target_language: str | None, requested: str | None) -> bool:
    target = normalize_tts_language(target_language)
    requested_language = normalize_tts_language(requested)
    if target is None or requested_language is None:
        return True
    return (
        target == requested_language
        or target.split("-", 1)[0] == requested_language.split("-", 1)[0]
    )


def eligible_tts_targets(
    pool: list[TTSVoiceTarget],
    language: str | None = None,
    *,
    delivery: TTSDeliveryMode = "natural",
) -> list[TTSVoiceTarget]:
    eligible = [
        target
        for target in pool
        if target["enabled"]
        and target["provider"]
        and target["model"]
        and target["voice"]
        and tts_language_matches(target.get("language"), language)
    ]
    if not eligible:
        language_suffix = f" for language '{language}'" if language else ""
        raise ValueError(f"No enabled TTS voices are available{language_suffix}.")
    if delivery == "automatic":
        eligible = [
            voice
            for voice in eligible
            if voice["provider"] == "google"
            and voice["model"] in GEMINI_METADATA_TTS_MODELS
        ]
        if not eligible:
            raise ValueError(
                "Automatic delivery requires a Gemini 3.8 TTS voice. Update the voice pool or choose Natural or Custom."
            )
    return eligible


@dataclass
class TTSFailures:
    missing_fish_voices: dict[str, str] = field(default_factory=dict)
    unavailable_models: dict[tuple[str, str], str] = field(default_factory=dict)

    def reason(self, target: TTSVoiceTarget) -> str | None:
        if target["provider"] == "fish" and target["voice"] in self.missing_fish_voices:
            return self.missing_fish_voices[target["voice"]]
        return self.unavailable_models.get((target["provider"], target["model"]))


def select_tts_target(
    pool: list[TTSVoiceTarget],
    *,
    language: str | None,
    delivery: TTSDeliveryMode = "natural",
    failures: TTSFailures | None = None,
) -> TTSVoiceTarget:
    eligible = eligible_tts_targets(pool, language, delivery=delivery)
    if failures is not None:
        available = [target for target in eligible if failures.reason(target) is None]
        if not available:
            raise ValueError(
                f"No usable matching TTS voices remain. {failures.reason(eligible[0])}"
            )
        eligible = available
    return random.choice(eligible)


def tts_audio_extension(target: TTSVoiceTarget) -> str:
    return (
        "wav"
        if (target["provider"] == "google" and "gemini" in target["model"])
        or (
            target["provider"] == "openai"
            and target["model"] in OPENAI_REALTIME_TTS_MODELS
        )
        else "mp3"
    )
