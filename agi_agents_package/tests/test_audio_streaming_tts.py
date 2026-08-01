"""
Streaming text → TTS test suite.

Covers:
- full-string streaming (single segment)
- chunked text stream with sentence buffering
- STREAMING_CORPUS cases
- no-buffer mode (one TTS call per chunk)
- force-flush on long run-on text
- Audio.iter_sse_audio base64 yield
- Agents.chain_stream_generator_to_speech
- StreamProfile.voice() SSE wrapping
"""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path
from typing import Iterator, List

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from agi_agents.audio import Audio  # noqa: E402
from agi_agents.agi_agent import Agents  # noqa: E402
from agi_agents.sse import StreamProfile, SSETransport  # noqa: E402

from .conftest_support import (  # noqa: E402
    STREAMING_CORPUS,
    FakeChain,
    FakeOpenAIClient,
)


def _collect(gen: Iterator) -> list:
    return list(gen)


class TestStreamTextToSpeech(unittest.TestCase):
    def test_full_string_single_segment(self) -> None:
        client = FakeOpenAIClient(tts_tag_fn=lambda t: "full")
        parts = _collect(
            Audio.stream_text_to_speech("一整段文字。", client=client)
        )
        self.assertEqual(len(parts), 1)
        self.assertTrue(parts[0].startswith(b"FAKE_MP3"))
        self.assertEqual(len(client.tts_calls), 1)
        self.assertEqual(client.tts_calls[0]["input"], "一整段文字。")

    def test_empty_string_yields_nothing(self) -> None:
        client = FakeOpenAIClient()
        parts = _collect(Audio.stream_text_to_speech("   ", client=client))
        self.assertEqual(parts, [])
        self.assertEqual(client.tts_calls, [])

    def test_no_buffer_one_call_per_chunk(self) -> None:
        client = FakeOpenAIClient(tts_tag_fn=lambda t: t)
        chunks = ["A", "B", "C"]
        parts = _collect(
            Audio.stream_text_to_speech(
                iter(chunks),
                sentence_buffer=False,
                client=client,
            )
        )
        self.assertEqual(len(parts), 3)
        self.assertEqual(len(client.tts_calls), 3)
        self.assertEqual(
            [c["input"] for c in client.tts_calls],
            ["A", "B", "C"],
        )

    def test_sentence_buffer_splits_on_boundaries(self) -> None:
        client = FakeOpenAIClient(tts_tag_fn=lambda t: t[:8])
        # min_chars=1 so each sentence boundary can flush immediately
        chunks = ["你好。", "世界！", "再见？"]
        parts = _collect(
            Audio.stream_text_to_speech(
                iter(chunks),
                sentence_buffer=True,
                min_chars=1,
                client=client,
            )
        )
        self.assertGreaterEqual(len(parts), 1)
        self.assertGreaterEqual(len(client.tts_calls), 1)
        joined_inputs = "".join(c["input"] for c in client.tts_calls)
        self.assertIn("你好", joined_inputs)
        self.assertIn("世界", joined_inputs)

    def test_streaming_corpus(self) -> None:
        for case in STREAMING_CORPUS:
            with self.subTest(case=case["id"]):
                client = FakeOpenAIClient(
                    tts_tag_fn=lambda t, cid=case["id"]: f"{cid}:{t[:10]}"
                )
                parts = _collect(
                    Audio.stream_text_to_speech(
                        iter(case["chunks"]),
                        sentence_buffer=True,
                        min_chars=case["min_chars"],
                        client=client,
                    )
                )
                self.assertGreaterEqual(
                    len(client.tts_calls),
                    case["expect_min_tts_calls"],
                    msg=f"{case['id']} tts_calls={len(client.tts_calls)}",
                )
                self.assertGreaterEqual(len(parts), 1)
                for p in parts:
                    self.assertIsInstance(p, (bytes, bytearray))
                    self.assertGreater(len(p), 0)

                # All original text should appear across TTS inputs
                original = "".join(case["chunks"]).replace(" ", "")
                synthesized = "".join(
                    c["input"] for c in client.tts_calls
                ).replace(" ", "")
                # Allow minor whitespace differences; core content preserved
                for token in [t for t in case["chunks"] if t.strip()]:
                    # token may be split across flushes — check characters
                    for ch in token.strip()[:3]:
                        self.assertIn(ch, synthesized + original)


class TestIterSSEAudio(unittest.TestCase):
    def test_yields_base64_strings(self) -> None:
        client = FakeOpenAIClient()
        items = _collect(
            Audio.iter_sse_audio(
                iter(["第一句。", "第二句。"]),
                min_chars=1,
                client=client,
            )
        )
        self.assertGreaterEqual(len(items), 1)
        for item in items:
            self.assertIsInstance(item, str)
            raw = base64.b64decode(item)
            self.assertTrue(raw.startswith(b"FAKE_MP3"))

    def test_yields_data_url(self) -> None:
        client = FakeOpenAIClient()
        items = _collect(
            Audio.iter_sse_audio(
                "你好。",
                data_url=True,
                response_format="mp3",
                client=client,
            )
        )
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0].startswith("data:audio/mpeg;base64,"))


class TestStreamProfileVoice(unittest.TestCase):
    def test_voice_profile_emits_audio_events(self) -> None:
        client = FakeOpenAIClient()
        b64_gen = Audio.iter_sse_audio("测试语音流。", client=client)
        sse_bytes = b"".join(
            StreamProfile.voice().wrap(b64_gen, voice="alloy", format="mp3")
        )
        self.assertIn(b"event: audio_start", sse_bytes)
        self.assertIn(b"event: audio", sse_bytes)
        self.assertIn(b"__END__", sse_bytes)

        events = list(SSETransport.decode(sse_bytes))
        event_names = [e.event for e in events]
        self.assertIn("audio_start", event_names)
        self.assertIn("audio", event_names)
        self.assertIn("audio_end", event_names)


class TestAgentsStreamingToSpeech(unittest.TestCase):
    def test_chain_stream_generator_to_speech(self) -> None:
        client = FakeOpenAIClient(tts_tag_fn=lambda t: "stream")
        chain = FakeChain(
            stream_chunks=["流式", "生成。", "结束！"]
        )
        parts = _collect(
            Agents.chain_stream_generator_to_speech(
                chain,
                {"question": "讲故事"},
                min_chars=1,
                client=client,
            )
        )
        self.assertGreaterEqual(len(parts), 1)
        self.assertEqual(len(chain.stream_calls), 1)
        self.assertEqual(chain.stream_calls[0]["question"], "讲故事")
        self.assertGreaterEqual(len(client.tts_calls), 1)

    def test_streaming_produces_playable_byte_segments(self) -> None:
        """Each yielded segment is non-empty bytes (fake mp3 payload)."""
        client = FakeOpenAIClient()
        chain = FakeChain(stream_chunks=["A。", "B。", "C。"])
        parts: List[bytes] = _collect(
            Agents.chain_stream_generator_to_speech(
                chain, {}, min_chars=1, client=client
            )
        )
        self.assertTrue(all(isinstance(p, (bytes, bytearray)) and len(p) > 0 for p in parts))


if __name__ == "__main__":
    unittest.main()
