"""
TTS (text-to-speech) test suite.

Covers:
- plain text → audio bytes
- corpus of zh / en / mixed texts
- base64 / data-url output
- empty text rejection
- output_path write
- Agents.text_to_speech wrappers
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from agi_agents.audio import Audio  # noqa: E402
from agi_agents.agi_agent import Agents  # noqa: E402

from .conftest_support import (  # noqa: E402
    TTS_CORPUS,
    FakeOpenAIClient,
    make_fake_mp3_bytes,
)


class TestTextToSpeechBasic(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeOpenAIClient()

    def test_tts_returns_bytes(self) -> None:
        audio = Audio.text_to_speech("你好", client=self.client)
        self.assertIsInstance(audio, (bytes, bytearray))
        self.assertGreater(len(audio), 0)
        self.assertTrue(audio.startswith(b"FAKE_MP3"))

    def test_tts_call_params(self) -> None:
        Audio.text_to_speech(
            "hello",
            model="tts-1",
            voice="nova",
            response_format="wav",
            speed=1.25,
            instructions="speak slowly",
            client=self.client,
        )
        call = self.client.tts_calls[0]
        self.assertEqual(call["model"], "tts-1")
        self.assertEqual(call["voice"], "nova")
        self.assertEqual(call["response_format"], "wav")
        self.assertEqual(call["speed"], 1.25)
        self.assertEqual(call["input"], "hello")
        self.assertEqual(call["instructions"], "speak slowly")

    def test_tts_empty_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            Audio.text_to_speech("   ", client=self.client)
        with self.assertRaises(ValueError):
            Audio.text_to_speech("", client=self.client)

    def test_tts_base64(self) -> None:
        b64 = Audio.text_to_speech_base64("hi", client=self.client)
        raw = base64.b64decode(b64)
        self.assertTrue(raw.startswith(b"FAKE_MP3"))

    def test_tts_data_url(self) -> None:
        url = Audio.text_to_speech_base64(
            "hi", data_url=True, response_format="mp3", client=self.client
        )
        self.assertTrue(url.startswith("data:audio/mpeg;base64,"))
        b64 = url.split(",", 1)[1]
        self.assertTrue(base64.b64decode(b64).startswith(b"FAKE_MP3"))

    def test_tts_writes_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "nested" / "out.mp3"
            audio = Audio.text_to_speech(
                "path test", output_path=out, client=self.client
            )
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes(), audio)


class TestTextToSpeechCorpus(unittest.TestCase):
    """Full TTS corpus — each sample must produce non-empty audio."""

    def test_corpus_all_cases(self) -> None:
        for case in TTS_CORPUS:
            with self.subTest(case=case["id"]):
                client = FakeOpenAIClient(
                    tts_tag_fn=lambda t, cid=case["id"]: cid
                )
                audio = Audio.text_to_speech(
                    case["text"],
                    voice=case["voice"],
                    client=client,
                )
                self.assertGreaterEqual(len(audio), case["expect_min_bytes"])
                self.assertIn(case["id"].encode("utf-8"), audio)
                self.assertEqual(client.tts_calls[0]["voice"], case["voice"])
                self.assertEqual(client.tts_calls[0]["input"], case["text"])


class TestAgentsTTSWrappers(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeOpenAIClient()

    def test_agents_text_to_speech(self) -> None:
        audio = Agents.text_to_speech("Agents TTS", voice="alloy", client=self.client)
        self.assertTrue(audio.startswith(b"FAKE_MP3"))
        self.assertEqual(self.client.tts_calls[0]["input"], "Agents TTS")

    def test_agents_text_to_speech_base64(self) -> None:
        b64 = Agents.text_to_speech_base64(
            "Agents TTS b64", data_url=False, client=self.client
        )
        self.assertTrue(base64.b64decode(b64).startswith(b"FAKE_MP3"))

    def test_list_voices_non_empty(self) -> None:
        voices = Audio.list_voices()
        self.assertIn("alloy", voices)
        self.assertGreaterEqual(len(voices), 5)


class TestFakeMp3Helper(unittest.TestCase):
    def test_helper_distinct(self) -> None:
        a = make_fake_mp3_bytes("a")
        b = make_fake_mp3_bytes("b")
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
