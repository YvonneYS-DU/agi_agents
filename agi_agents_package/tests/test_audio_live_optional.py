"""
Optional live STT/TTS tests against real OpenAI API.

Skipped unless:
  RUN_LIVE_AUDIO_TESTS=1
  OPENAI_API_KEY is set

Usage:
  RUN_LIVE_AUDIO_TESTS=1 OPENAI_API_KEY=sk-... \\
    python -m unittest agi_agents_package.tests.test_audio_live_optional -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from .conftest_support import make_silent_wav_bytes  # noqa: E402

_LIVE = os.getenv("RUN_LIVE_AUDIO_TESTS") == "1" and bool(os.getenv("OPENAI_API_KEY"))


@unittest.skipUnless(_LIVE, "Set RUN_LIVE_AUDIO_TESTS=1 and OPENAI_API_KEY to run")
class TestLiveTTSThenSTTRoundtrip(unittest.TestCase):
    """
    Live smoke:
      text → TTS audio → STT text (round-trip quality is best-effort)
      streaming text chunks → multiple TTS segments
    """

    def test_tts_produces_audio_file(self) -> None:
        from agi_agents.audio import Audio

        text = "Hello, this is a live text to speech test."
        audio = Audio.text_to_speech(text, voice="alloy", response_format="mp3")
        self.assertIsInstance(audio, (bytes, bytearray))
        self.assertGreater(len(audio), 1000)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fh:
            fh.write(audio)
            path = fh.name
        try:
            self.assertTrue(Path(path).stat().st_size > 1000)
        finally:
            os.unlink(path)

    def test_tts_then_stt_roundtrip_contains_keywords(self) -> None:
        from agi_agents.audio import Audio

        # Use wav for better whisper compatibility in roundtrip
        source = "The weather is sunny today in Singapore."
        audio = Audio.text_to_speech(
            source, voice="alloy", response_format="mp3"
        )
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fh:
            fh.write(audio)
            path = fh.name
        try:
            transcript = Audio.speech_to_text(path, language="en")
            self.assertIsInstance(transcript, str)
            self.assertGreater(len(transcript.strip()), 0)
            # Soft check — Whisper may paraphrase slightly
            lower = transcript.lower()
            self.assertTrue(
                any(k in lower for k in ("weather", "sunny", "singapore", "today")),
                msg=f"unexpected transcript: {transcript!r}",
            )
        finally:
            os.unlink(path)

    def test_streaming_tts_segments(self) -> None:
        from agi_agents.audio import Audio

        chunks = ["First sentence. ", "Second sentence! ", "Third one?"]
        parts = list(
            Audio.stream_text_to_speech(
                iter(chunks),
                sentence_buffer=True,
                min_chars=1,
                voice="alloy",
            )
        )
        self.assertGreaterEqual(len(parts), 1)
        total = sum(len(p) for p in parts)
        self.assertGreater(total, 1000)


@unittest.skipUnless(_LIVE, "Set RUN_LIVE_AUDIO_TESTS=1 and OPENAI_API_KEY to run")
class TestLiveAgentsVoiceAPI(unittest.TestCase):
    def test_agents_text_to_speech(self) -> None:
        from agi_agents import Agents

        audio = Agents.text_to_speech("Live Agents TTS check.", voice="alloy")
        self.assertGreater(len(audio), 1000)

    def test_silent_wav_stt_does_not_crash(self) -> None:
        """Silent audio should still return a string (possibly empty)."""
        from agi_agents import Agents

        wav = make_silent_wav_bytes(duration_ms=400)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(wav)
            path = fh.name
        try:
            text = Agents.speech_to_text(path, language="en")
            self.assertIsInstance(text, str)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
