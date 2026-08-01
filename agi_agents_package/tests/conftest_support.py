"""
Shared fakes / fixtures for STT · TTS · streaming voice tests.

No real network calls — OpenAI client is fully mocked.
"""

from __future__ import annotations

import base64
import io
import wave
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


def make_silent_wav_bytes(
    duration_ms: int = 300,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Generate a short silent WAV payload for STT input fixtures."""
    n_frames = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * n_frames * channels * sample_width)
    return buf.getvalue()


def make_fake_mp3_bytes(tag: str = "tts") -> bytes:
    """
    Not a real MP3 bitstream — just distinctive bytes for assertions.
    Real decoders are not required for unit tests.
    """
    return f"FAKE_MP3[{tag}]".encode("utf-8") + b"\x00\xff" * 16


@dataclass
class FakeTranscriptionResult:
    text: str

    def model_dump(self) -> Dict[str, Any]:
        return {"text": self.text}


@dataclass
class FakeSpeechResponse:
    content: bytes

    def read(self) -> bytes:
        return self.content


class FakeTranscriptionsAPI:
    def __init__(self, parent: "FakeAudioAPI"):
        self._parent = parent

    def create(self, **kwargs: Any) -> Any:
        self._parent.stt_calls.append(kwargs)
        fmt = kwargs.get("response_format", "text")
        text = self._parent.stt_text
        if fmt == "text":
            return text
        if fmt in ("json", "verbose_json"):
            return FakeTranscriptionResult(text=text)
        return text


class FakeSpeechAPI:
    def __init__(self, parent: "FakeAudioAPI"):
        self._parent = parent

    def create(self, **kwargs: Any) -> FakeSpeechResponse:
        self._parent.tts_calls.append(kwargs)
        text = str(kwargs.get("input", ""))
        tag = self._parent.tts_tag_fn(text) if self._parent.tts_tag_fn else text[:20]
        return FakeSpeechResponse(content=make_fake_mp3_bytes(tag))


class FakeAudioNamespace:
    def __init__(self, parent: "FakeAudioAPI"):
        self.transcriptions = FakeTranscriptionsAPI(parent)
        self.speech = FakeSpeechAPI(parent)


@dataclass
class FakeAudioAPI:
    """Mimics ``client.audio`` with call recording."""

    stt_text: str = "你好，这是语音转文字测试。"
    tts_tag_fn: Optional[Any] = None
    stt_calls: List[Dict[str, Any]] = field(default_factory=list)
    tts_calls: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # bind namespace after dataclass init
        object.__setattr__(self, "_ns", FakeAudioNamespace(self))

    @property
    def audio(self) -> FakeAudioNamespace:
        return self._ns  # type: ignore[attr-defined]


class FakeOpenAIClient:
    """Drop-in replacement for ``openai.OpenAI`` in unit tests."""

    def __init__(
        self,
        *,
        stt_text: str = "你好，这是语音转文字测试。",
        tts_tag_fn: Optional[Any] = None,
        **_kwargs: Any,
    ):
        self._api = FakeAudioAPI(stt_text=stt_text, tts_tag_fn=tts_tag_fn)

    @property
    def audio(self) -> FakeAudioNamespace:
        return self._api.audio

    @property
    def stt_calls(self) -> List[Dict[str, Any]]:
        return self._api.stt_calls

    @property
    def tts_calls(self) -> List[Dict[str, Any]]:
        return self._api.tts_calls


class FakeChain:
    """Minimal stand-in for a LangChain runnable used by Agents voice helpers."""

    def __init__(
        self,
        reply: str = "这是模型的文字回复。",
        stream_chunks: Optional[List[str]] = None,
    ):
        self.reply = reply
        self.stream_chunks = stream_chunks or [
            "第一句。",
            "第二句！",
            "第三句？",
        ]
        self.invoke_calls: List[Dict[str, Any]] = []
        self.stream_calls: List[Dict[str, Any]] = []

    def invoke(self, dic: Dict[str, Any]) -> str:
        self.invoke_calls.append(dict(dic))
        # Echo question into reply when present, for STT→chain assertions
        q = dic.get("question")
        if q:
            return f"REPLY:{q}"
        return self.reply

    def stream(self, dic: Dict[str, Any]) -> Iterator[str]:
        self.stream_calls.append(dict(dic))
        for c in self.stream_chunks:
            yield c

    async def ainvoke(self, dic: Dict[str, Any]) -> str:
        return self.invoke(dic)


# Canonical test corpus -------------------------------------------------------

TTS_CORPUS: List[Dict[str, Any]] = [
    {
        "id": "tts_zh_short",
        "text": "你好，世界。",
        "lang": "zh",
        "voice": "alloy",
        "expect_min_bytes": 1,
    },
    {
        "id": "tts_zh_multi_sentence",
        "text": "第一句。第二句！第三句？",
        "lang": "zh",
        "voice": "nova",
        "expect_min_bytes": 1,
    },
    {
        "id": "tts_en_short",
        "text": "Hello, this is a text to speech test.",
        "lang": "en",
        "voice": "alloy",
        "expect_min_bytes": 1,
    },
    {
        "id": "tts_en_punct",
        "text": "Wait... really? Yes! Let's go.",
        "lang": "en",
        "voice": "echo",
        "expect_min_bytes": 1,
    },
    {
        "id": "tts_mixed",
        "text": "AGI Agents 支持 STT 和 TTS。",
        "lang": "mixed",
        "voice": "shimmer",
        "expect_min_bytes": 1,
    },
    {
        "id": "tts_long",
        "text": (
            "这是一段较长的测试文本，用于验证文字转语音在较长输入下的行为。"
            "我们希望系统能够稳定返回音频字节，并且不会因为长度而截断关键内容。"
        ),
        "lang": "zh",
        "voice": "alloy",
        "expect_min_bytes": 1,
    },
]

STT_CORPUS: List[Dict[str, Any]] = [
    {
        "id": "stt_zh_greeting",
        "expected_text": "你好，这是语音转文字测试。",
        "language": "zh",
        "filename": "zh_greeting.wav",
    },
    {
        "id": "stt_en_greeting",
        "expected_text": "Hello, this is a speech to text test.",
        "language": "en",
        "filename": "en_greeting.wav",
    },
    {
        "id": "stt_zh_question",
        "expected_text": "今天天气怎么样？",
        "language": "zh",
        "filename": "zh_question.wav",
    },
]

STREAMING_CORPUS: List[Dict[str, Any]] = [
    {
        "id": "stream_zh_three_sentences",
        "chunks": ["你好。", "这是流式", "文字输出。", "最后一句！"],
        # With sentence_buffer, expect TTS calls roughly at sentence boundaries
        "expect_min_tts_calls": 1,
        "min_chars": 1,
    },
    {
        "id": "stream_en_punct",
        "chunks": ["Hello ", "world. ", "How are ", "you?"],
        "expect_min_tts_calls": 1,
        "min_chars": 1,
    },
    {
        "id": "stream_force_flush_long",
        # No punctuation — should force-flush when buffer grows
        "chunks": ["字" * 30, "字" * 30, "字" * 30],
        "expect_min_tts_calls": 1,
        "min_chars": 20,
    },
    {
        "id": "stream_single_chunk",
        "chunks": ["一整段没有拆分的文本。"],
        "expect_min_tts_calls": 1,
        "min_chars": 1,
    },
]


def b64_of(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")
