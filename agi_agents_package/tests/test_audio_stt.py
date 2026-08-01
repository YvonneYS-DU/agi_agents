"""
STT (speech-to-text) test suite.

Covers:
- path / bytes / base64 / BytesIO inputs
- language + prompt passthrough
- response_format variants
- Audio.as_text_input / speech_to_text_async_prep
- Agents.speech_to_text / prepare_voice_input wrappers
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

# Allow `python -m unittest` from package root or repo root
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from agi_agents.audio import Audio  # noqa: E402
from agi_agents.agi_agent import Agents  # noqa: E402

from .conftest_support import (  # noqa: E402
    STT_CORPUS,
    FakeOpenAIClient,
    make_silent_wav_bytes,
)


class TestSpeechToTextInputs(unittest.TestCase):
    """STT accepts multiple audio container types."""

    def setUp(self) -> None:
        self.wav = make_silent_wav_bytes()
        self.client = FakeOpenAIClient(stt_text="转写结果")

    def test_stt_from_bytes(self) -> None:
        text = Audio.speech_to_text(
            self.wav, filename="in.wav", client=self.client
        )
        self.assertEqual(text, "转写结果")
        self.assertEqual(len(self.client.stt_calls), 1)
        call = self.client.stt_calls[0]
        self.assertEqual(call["model"], "whisper-1")
        self.assertEqual(call["file"][0], "in.wav")

    def test_stt_from_path(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(self.wav)
            path = fh.name
        try:
            text = Audio.speech_to_text(path, client=self.client)
            self.assertEqual(text, "转写结果")
            self.assertTrue(self.client.stt_calls[0]["file"][0].endswith(".wav"))
        finally:
            os.unlink(path)

    def test_stt_from_path_object(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(self.wav)
            path = Path(fh.name)
        try:
            text = Audio.speech_to_text(path, client=self.client)
            self.assertEqual(text, "转写结果")
        finally:
            path.unlink(missing_ok=True)

    def test_stt_from_base64(self) -> None:
        b64 = base64.b64encode(self.wav).decode("utf-8")
        text = Audio.speech_to_text(
            b64, filename="b64.wav", client=self.client
        )
        self.assertEqual(text, "转写结果")

    def test_stt_from_data_url(self) -> None:
        b64 = base64.b64encode(self.wav).decode("utf-8")
        data_url = f"data:audio/wav;base64,{b64}"
        text = Audio.speech_to_text(
            data_url, filename="data.wav", client=self.client
        )
        self.assertEqual(text, "转写结果")

    def test_stt_from_bytesio(self) -> None:
        bio = BytesIO(self.wav)
        text = Audio.speech_to_text(
            bio, filename="bio.wav", client=self.client
        )
        self.assertEqual(text, "转写结果")

    def test_stt_missing_file_raises(self) -> None:
        with self.assertRaises(Exception):
            Audio.speech_to_text(
                "/tmp/definitely_missing_audio_xyz.wav",
                client=self.client,
            )


class TestSpeechToTextCorpus(unittest.TestCase):
    """Parameterized STT corpus — expected transcript mapping."""

    def test_corpus_cases(self) -> None:
        wav = make_silent_wav_bytes()
        for case in STT_CORPUS:
            with self.subTest(case=case["id"]):
                client = FakeOpenAIClient(stt_text=case["expected_text"])
                text = Audio.speech_to_text(
                    wav,
                    filename=case["filename"],
                    language=case["language"],
                    client=client,
                )
                self.assertEqual(text, case["expected_text"])
                self.assertEqual(client.stt_calls[0]["language"], case["language"])


class TestSpeechToTextOptions(unittest.TestCase):
    def setUp(self) -> None:
        self.wav = make_silent_wav_bytes()

    def test_prompt_and_temperature_passthrough(self) -> None:
        client = FakeOpenAIClient(stt_text="ok")
        Audio.speech_to_text(
            self.wav,
            filename="a.wav",
            prompt="专有名词: AGI",
            temperature=0.2,
            language="zh",
            client=client,
        )
        call = client.stt_calls[0]
        self.assertEqual(call["prompt"], "专有名词: AGI")
        self.assertEqual(call["temperature"], 0.2)
        self.assertEqual(call["language"], "zh")

    def test_response_format_json(self) -> None:
        client = FakeOpenAIClient(stt_text="json text")
        result = Audio.speech_to_text(
            self.wav,
            filename="a.wav",
            response_format="json",
            client=client,
        )
        self.assertIsInstance(result, dict)
        self.assertEqual(result["text"], "json text")

    def test_async_prep_payload(self) -> None:
        payload = Audio.speech_to_text_async_prep(self.wav, filename="prep.wav")
        self.assertEqual(payload["filename"], "prep.wav")
        self.assertGreater(payload["size_bytes"], 0)
        raw = base64.b64decode(payload["content_base64"])
        self.assertEqual(raw, self.wav)

    def test_as_text_input_builds_chain_dict(self) -> None:
        client = FakeOpenAIClient(stt_text="用户问题内容")
        dic = Audio.as_text_input(
            self.wav,
            param_name="question",
            extra={"detail_parameter": "high"},
            filename="q.wav",
            client=client,
        )
        self.assertEqual(dic["question"], "用户问题内容")
        self.assertEqual(dic["detail_parameter"], "high")


class TestAgentsSTTWrappers(unittest.TestCase):
    """Agents class exposes STT as first-class AI input API."""

    def setUp(self) -> None:
        self.wav = make_silent_wav_bytes()
        self.client = FakeOpenAIClient(stt_text="Agents STT 输入")

    def test_agents_speech_to_text(self) -> None:
        text = Agents.speech_to_text(
            self.wav, filename="a.wav", client=self.client
        )
        self.assertEqual(text, "Agents STT 输入")

    def test_agents_prepare_voice_input(self) -> None:
        dic = Agents.prepare_voice_input(
            self.wav,
            dic={"mode": "fast"},
            param_name="question",
            filename="a.wav",
            client=self.client,
        )
        self.assertEqual(dic["question"], "Agents STT 输入")
        self.assertEqual(dic["mode"], "fast")


if __name__ == "__main__":
    unittest.main()
