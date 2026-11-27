"""Speech-to-text with faster-whisper, running locally on the CPU.

Interface:
    transcribe("question.wav", language="en") -> ("I want an ipé decking board", "en")
"""
import os
from functools import cache

from language import LANGUAGE_NAMES

# Shop vocabulary nudges Whisper towards the right spelling of rare product words.
DOMAIN_PROMPT = "Decking boards: larch, thermo-ash, ipe, Accoya, Kebony. Terrassendielen, Lärche, Thermoesche."


@cache
def whisper_model():
    from faster_whisper import WhisperModel  # heavy import: load once, on first use
    model_size = os.getenv("WHISPER_MODEL") or "small"
    return WhisperModel(model_size, device="cpu", compute_type="int8")


MIN_LANGUAGE_CONFIDENCE = 0.7  # below this, Whisper's language guess is not trusted
FALLBACK_LANGUAGE = "en"


def transcribe(audio_path: str, language: str | None = None) -> tuple[str, str]:
    """Returns (transcript, language code). language=None auto-detects.

    Whisper transcribes *in* the language it detects, so a wrong guess on a short accented clip comes out
    translated: a 2-second accented "I want to buy a sandwich" was detected as French (48%) and came out
    as "Je veux acheter un sandwich". So a detected language is only kept when it is one of the shop's
    languages AND Whisper is confident; otherwise the clip is transcribed again in English.
    """
    options = dict(beam_size=5, vad_filter=True, initial_prompt=DOMAIN_PROMPT)
    segments, info = whisper_model().transcribe(audio_path, language=language, **options)
    guess_is_unsafe = info.language not in LANGUAGE_NAMES or info.language_probability < MIN_LANGUAGE_CONFIDENCE
    if language is None and guess_is_unsafe:
        segments, info = whisper_model().transcribe(audio_path, language=FALLBACK_LANGUAGE, **options)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    return transcript, info.language
