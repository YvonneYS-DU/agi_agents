"""
End-to-end Agents voice pipeline tests.

Covers:
- STT → chain (voice as AI input)
- chain → TTS (text reply as speech)
- STT → chain → TTS (voice_chain)
- streaming voice input
- batch to speech with return_text
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from agi_agents.agi_agent import Agents  # noqa: E402
from agi_agents.audio import Audio  # noqa: E402

from .conftest_support import (  # noqa: E402
    FakeChain,
    FakeOpenAIClient,
    make_silent_wav_bytes,
)


class TestVoiceAsAIInput(unittest.TestCase):
    def setUp(self) -> None:
        self.wav = make_silent_wav_bytes()
        self.client = FakeOpenAIClient(stt_text="什么是人工智能？")
        self.chain = FakeChain()

    def test_batch_with_voice_input(self) -> None:
        reply = Agents.chain_batch_generator_with_voice_input(
            self.chain,
            self.wav,
            param_name="question",
            filename="q.wav",
            client=self.client,
        )
        self.assertEqual(reply, "REPLY:什么是人工智能？")
        self.assertEqual(len(self.client.stt_calls), 1)
        self.assertEqual(len(self.chain.invoke_calls), 1)
        self.assertEqual(
            self.chain.invoke_calls[0]["question"],
            "什么是人工智能？",
        )

    def test_batch_with_voice_input_merges_extra_dic(self) -> None:
        reply = Agents.chain_batch_generator_with_voice_input(
            self.chain,
            self.wav,
            dic={"lang": "zh"},
            param_name="question",
            filename="q.wav",
            client=self.client,
        )
        self.assertIn("REPLY:", reply)
        self.assertEqual(self.chain.invoke_calls[0]["lang"], "zh")

    def test_stream_with_voice_input(self) -> None:
        self.chain.stream_chunks = ["答", "案。"]
        chunks = list(
            Agents.chain_stream_generator_with_voice_input(
                self.chain,
                self.wav,
                param_name="question",
                filename="q.wav",
                client=self.client,
            )
        )
        self.assertEqual("".join(chunks), "答案。")
        self.assertEqual(
            self.chain.stream_calls[0]["question"],
            "什么是人工智能？",
        )


class TestChainToSpeech(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeOpenAIClient(tts_tag_fn=lambda t: "out")
        self.chain = FakeChain(reply="模型回复文本")

    def test_batch_to_speech_bytes(self) -> None:
        # FakeChain.invoke returns REPLY:q when question present; without q uses reply
        audio = Agents.chain_batch_generator_to_speech(
            self.chain,
            {"topic": "AI"},
            voice="alloy",
            client=self.client,
        )
        self.assertIsInstance(audio, (bytes, bytearray))
        self.assertTrue(audio.startswith(b"FAKE_MP3"))
        self.assertEqual(self.client.tts_calls[0]["input"], "模型回复文本")

    def test_batch_to_speech_return_text(self) -> None:
        result = Agents.chain_batch_generator_to_speech(
            self.chain,
            {},
            return_text=True,
            client=self.client,
        )
        self.assertIsInstance(result, dict)
        self.assertEqual(result["text"], "模型回复文本")
        self.assertTrue(result["audio"].startswith(b"FAKE_MP3"))


class TestVoiceChainE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.wav = make_silent_wav_bytes()
        self.client = FakeOpenAIClient(
            stt_text="请介绍一下自己",
            tts_tag_fn=lambda t: "e2e",
        )
        self.chain = FakeChain()

    def test_voice_chain_audio_only(self) -> None:
        audio = Agents.voice_chain(
            self.chain,
            self.wav,
            param_name="question",
            filename="ask.wav",
            client=self.client,
        )
        self.assertIsInstance(audio, (bytes, bytearray))
        self.assertTrue(audio.startswith(b"FAKE_MP3"))
        # STT then TTS
        self.assertEqual(len(self.client.stt_calls), 1)
        self.assertEqual(len(self.client.tts_calls), 1)
        self.assertEqual(
            self.client.tts_calls[0]["input"],
            "REPLY:请介绍一下自己",
        )

    def test_voice_chain_return_text(self) -> None:
        result = Agents.voice_chain(
            self.chain,
            self.wav,
            param_name="question",
            filename="ask.wav",
            return_text=True,
            client=self.client,
        )
        self.assertEqual(result["input_text"], "请介绍一下自己")
        self.assertEqual(result["text"], "REPLY:请介绍一下自己")
        self.assertTrue(result["audio"].startswith(b"FAKE_MP3"))

    def test_audio_voice_reply_helper(self) -> None:
        result = Audio.voice_reply(
            self.wav,
            self.chain,
            param_name="question",
            filename="ask.wav",
            return_text=True,
            client=self.client,
        )
        self.assertIn("text", result)
        self.assertIn("audio", result)


class TestPipelineMatrix(unittest.TestCase):
    """
    Compact matrix of AI input/output modality combinations.

    Rows simulate how callers use Agents as an API:
      text-in → text-out
      voice-in → text-out
      text-in → voice-out
      voice-in → voice-out
      text-in → streaming text → voice-out
    """

    def test_modality_matrix(self) -> None:
        wav = make_silent_wav_bytes()
        cases = [
            {
                "id": "text_in_text_out",
                "run": lambda chain, client: Agents.chain_batch_generator(
                    chain, {"question": "纯文本问题"}
                ),
                "assert": lambda out, chain, client: (
                    out == "REPLY:纯文本问题"
                    and len(client.stt_calls) == 0
                    and len(client.tts_calls) == 0
                ),
            },
            {
                "id": "voice_in_text_out",
                "run": lambda chain, client: Agents.chain_batch_generator_with_voice_input(
                    chain, wav, param_name="question", filename="a.wav", client=client
                ),
                "assert": lambda out, chain, client: (
                    out.startswith("REPLY:")
                    and len(client.stt_calls) == 1
                    and len(client.tts_calls) == 0
                ),
            },
            {
                "id": "text_in_voice_out",
                "run": lambda chain, client: Agents.chain_batch_generator_to_speech(
                    chain, {"question": "文字进语音出"}, client=client
                ),
                "assert": lambda out, chain, client: (
                    isinstance(out, (bytes, bytearray))
                    and len(client.stt_calls) == 0
                    and len(client.tts_calls) == 1
                ),
            },
            {
                "id": "voice_in_voice_out",
                "run": lambda chain, client: Agents.voice_chain(
                    chain, wav, param_name="question", filename="a.wav", client=client
                ),
                "assert": lambda out, chain, client: (
                    isinstance(out, (bytes, bytearray))
                    and len(client.stt_calls) == 1
                    and len(client.tts_calls) == 1
                ),
            },
            {
                "id": "text_in_stream_voice_out",
                "run": lambda chain, client: list(
                    Agents.chain_stream_generator_to_speech(
                        chain,
                        {"question": "流式"},
                        min_chars=1,
                        client=client,
                    )
                ),
                "assert": lambda out, chain, client: (
                    isinstance(out, list)
                    and len(out) >= 1
                    and len(client.tts_calls) >= 1
                    and len(chain.stream_calls) == 1
                ),
            },
        ]

        for case in cases:
            with self.subTest(case=case["id"]):
                client = FakeOpenAIClient(
                    stt_text="语音输入内容",
                    tts_tag_fn=lambda t, cid=case["id"]: cid,
                )
                chain = FakeChain(
                    reply="默认回复",
                    stream_chunks=["流。", "式。", "句。"],
                )
                out = case["run"](chain, client)
                self.assertTrue(
                    case["assert"](out, chain, client),
                    msg=f"matrix case failed: {case['id']}",
                )


if __name__ == "__main__":
    unittest.main()
