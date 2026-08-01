"""
Audio utilities for speech-to-text (STT) and text-to-speech (TTS).

Provides a Document-style static API so voice can be used as AI input
and as a post-processing step after model output.

Author: YvonneYS-Du
"""

from __future__ import annotations

import base64
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, List, Optional, Union

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore


AudioInput = Union[str, bytes, Path, BytesIO]


class Audio:
    """
    Speech utilities for STT / TTS via OpenAI-compatible APIs.

    Typical AI input flow:
        text = Audio.speech_to_text("question.wav")
        reply = Agents.chain_batch_generator(chain, {"question": text})
        audio_bytes = Audio.text_to_speech(reply)

    Streaming TTS over model chunks:
        for chunk in Audio.stream_text_to_speech(
            Agents.chain_stream_generator(chain, {"question": text})
        ):
            play_or_send(chunk)
    """

    DEFAULT_STT_MODEL = "whisper-1"
    DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
    DEFAULT_TTS_VOICE = "alloy"
    DEFAULT_TTS_FORMAT = "mp3"

    SUPPORTED_AUDIO_EXTENSIONS = {
        ".mp3",
        ".mp4",
        ".mpeg",
        ".mpga",
        ".m4a",
        ".wav",
        ".webm",
        ".ogg",
        ".flac",
    }

    def __init__(self) -> None:
        self.supported_formats = {
            "audio": sorted(self.SUPPORTED_AUDIO_EXTENSIONS),
        }

    # ------------------------------------------------------------------
    # Client helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_openai() -> None:
        if OpenAI is None:
            raise ImportError(
                "openai package is required for Audio features. "
                "Install with: pip install openai>=1.76.0"
            )

    @staticmethod
    def _get_client(
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Any:
        """
        Build or reuse an OpenAI client.

        Args:
            api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
            base_url: Optional custom API base URL (Azure / proxy / compatible).
            client: Pre-built OpenAI client instance. If provided, other
                client construction args are ignored.
            **client_kwargs: Extra kwargs forwarded to OpenAI(...).
        """
        Audio._require_openai()
        if client is not None:
            return client

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key and "api_key" not in client_kwargs:
            raise ValueError(
                "OpenAI API key is required. Pass api_key=... or set OPENAI_API_KEY."
            )

        kwargs: Dict[str, Any] = dict(client_kwargs)
        if resolved_key and "api_key" not in kwargs:
            kwargs["api_key"] = resolved_key
        if base_url and "base_url" not in kwargs:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    @staticmethod
    def _guess_filename(audio: AudioInput, filename: Optional[str] = None) -> str:
        if filename:
            return filename
        if isinstance(audio, Path):
            return audio.name
        if isinstance(audio, str) and not Audio._looks_like_base64(audio):
            # path-like string
            name = Path(audio).name
            if name:
                return name
        return "audio.webm"

    @staticmethod
    def _looks_like_base64(value: str) -> bool:
        if value.startswith("data:audio"):
            return True
        # Heuristic: pure base64 payloads are long and have no path separators
        if ("/" in value or "\\" in value) and Path(value).exists():
            return False
        if len(value) > 256 and "\n" not in value[:64]:
            try:
                base64.b64decode(value[:64], validate=False)
                return True
            except Exception:
                return False
        return False

    @staticmethod
    def _normalize_audio_to_file_tuple(
        audio: AudioInput,
        filename: Optional[str] = None,
    ) -> tuple:
        """
        Normalize path / bytes / base64 / file-like into an OpenAI files tuple.

        Returns:
            (filename, file_obj_or_bytes, content_type_hint)
            Caller must close file objects opened from disk.
        """
        name = Audio._guess_filename(audio, filename)
        suffix = Path(name).suffix.lower() or ".webm"
        content_type = {
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".webm": "audio/webm",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".mp4": "audio/mp4",
            ".mpeg": "audio/mpeg",
            ".mpga": "audio/mpeg",
        }.get(suffix, "application/octet-stream")

        if isinstance(audio, BytesIO):
            audio.seek(0)
            return (name, audio, content_type)

        if isinstance(audio, (bytes, bytearray)):
            return (name, BytesIO(bytes(audio)), content_type)

        if isinstance(audio, Path) or (
            isinstance(audio, str) and not Audio._looks_like_base64(audio)
        ):
            path = Path(audio)
            if not path.exists():
                raise FileNotFoundError(f"Audio file not found: {path}")
            fh = open(path, "rb")
            return (path.name if not filename else filename, fh, content_type)

        if isinstance(audio, str):
            payload = audio
            if payload.startswith("data:audio") and "," in payload:
                payload = payload.split(",", 1)[1]
            raw = base64.b64decode(payload)
            return (name, BytesIO(raw), content_type)

        raise TypeError(
            "audio must be a file path, bytes, base64 string, Path, or BytesIO"
        )

    # ------------------------------------------------------------------
    # Speech-to-Text (STT)
    # ------------------------------------------------------------------

    @staticmethod
    def speech_to_text(
        audio: AudioInput,
        *,
        model: str = DEFAULT_STT_MODEL,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
        response_format: str = "text",
        filename: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Union[str, Dict[str, Any]]:
        """
        Convert speech audio to text (OpenAI Whisper / compatible STT).

        Args:
            audio: File path, raw bytes, base64 string, Path, or BytesIO.
            model: STT model name. Default ``whisper-1``.
            language: Optional ISO-639-1 language code (e.g. ``"zh"``, ``"en"``).
            prompt: Optional vocabulary / style hint for the decoder.
            temperature: Sampling temperature for decoding.
            response_format: ``"text"`` | ``"json"`` | ``"verbose_json"`` | ``"srt"`` | ``"vtt"``.
            filename: Override upload filename (helps format detection).
            api_key: OpenAI API key (or set OPENAI_API_KEY).
            base_url: Optional custom endpoint.
            client: Optional pre-built OpenAI client.
            **client_kwargs: Extra OpenAI client constructor kwargs.

        Returns:
            Transcript string when ``response_format="text"``, otherwise a dict-like
            response payload from the API.

        Example:
            >>> text = Audio.speech_to_text("question.wav", language="zh")
            >>> text = Audio.speech_to_text(audio_bytes, filename="input.webm")
        """
        oai = Audio._get_client(
            api_key=api_key, base_url=base_url, client=client, **client_kwargs
        )
        name, file_obj, _content_type = Audio._normalize_audio_to_file_tuple(
            audio, filename=filename
        )
        close_after = hasattr(file_obj, "close") and not isinstance(file_obj, BytesIO)

        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "file": (name, file_obj),
                "response_format": response_format,
                "temperature": temperature,
            }
            if language:
                kwargs["language"] = language
            if prompt:
                kwargs["prompt"] = prompt

            result = oai.audio.transcriptions.create(**kwargs)

            if response_format == "text":
                if isinstance(result, str):
                    return result
                # SDK may return an object with .text
                return getattr(result, "text", str(result))

            if hasattr(result, "model_dump"):
                return result.model_dump()
            if hasattr(result, "to_dict"):
                return result.to_dict()
            if isinstance(result, dict):
                return result
            return {"text": getattr(result, "text", str(result))}
        except Exception as e:
            raise Exception(f"Speech-to-text failed: {e}") from e
        finally:
            if close_after:
                try:
                    file_obj.close()
                except Exception:
                    pass

    @staticmethod
    def speech_to_text_async_prep(
        audio: AudioInput,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Normalize audio input into a serializable payload for later STT calls.

        Useful when you want to accept uploads in a web layer and hand off
        a stable dict to a worker / chain input.

        Returns:
            Dict with keys: ``filename``, ``content_base64``, ``size_bytes``.
        """
        name, file_obj, _ = Audio._normalize_audio_to_file_tuple(audio, filename=filename)
        close_after = hasattr(file_obj, "close") and not isinstance(file_obj, BytesIO)
        try:
            if hasattr(file_obj, "read"):
                raw = file_obj.read()
            else:
                raw = bytes(file_obj)
            return {
                "filename": name,
                "content_base64": base64.b64encode(raw).decode("utf-8"),
                "size_bytes": len(raw),
            }
        finally:
            if close_after:
                try:
                    file_obj.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Text-to-Speech (TTS)
    # ------------------------------------------------------------------

    @staticmethod
    def text_to_speech(
        text: str,
        *,
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        response_format: str = DEFAULT_TTS_FORMAT,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> bytes:
        """
        Convert text to speech audio bytes (OpenAI TTS / compatible).

        Args:
            text: Text to synthesize.
            model: TTS model, e.g. ``gpt-4o-mini-tts`` or ``tts-1``.
            voice: Voice id, e.g. ``alloy``, ``echo``, ``fable``, ``onyx``,
                ``nova``, ``shimmer``, ``coral``, ``verse``, ``ballad``,
                ``ash``, ``sage``, ``amuch``, ``dan``.
            response_format: ``mp3`` | ``opus`` | ``aac`` | ``flac`` | ``wav`` | ``pcm``.
            speed: Playback speed multiplier (``0.25`` – ``4.0``).
            instructions: Optional speaking-style instructions (supported by
                newer TTS models such as ``gpt-4o-mini-tts``).
            output_path: If set, also write audio bytes to this file path.
            api_key / base_url / client: Same as :meth:`speech_to_text`.

        Returns:
            Raw audio bytes.

        Example:
            >>> audio = Audio.text_to_speech("你好，世界", voice="alloy")
            >>> Path("out.mp3").write_bytes(audio)
        """
        if not text or not str(text).strip():
            raise ValueError("text must be a non-empty string")

        oai = Audio._get_client(
            api_key=api_key, base_url=base_url, client=client, **client_kwargs
        )

        kwargs: Dict[str, Any] = {
            "model": model,
            "voice": voice,
            "input": str(text),
            "response_format": response_format,
            "speed": speed,
        }
        if instructions:
            kwargs["instructions"] = instructions

        try:
            response = oai.audio.speech.create(**kwargs)
            # openai SDK: response.content is bytes; .read() also works on stream response
            if hasattr(response, "content") and isinstance(response.content, (bytes, bytearray)):
                audio_bytes = bytes(response.content)
            elif hasattr(response, "read"):
                audio_bytes = response.read()
            else:
                audio_bytes = bytes(response)

            if output_path is not None:
                path = Path(output_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(audio_bytes)

            return audio_bytes
        except Exception as e:
            raise Exception(f"Text-to-speech failed: {e}") from e

    @staticmethod
    def text_to_speech_base64(
        text: str,
        *,
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        response_format: str = DEFAULT_TTS_FORMAT,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        data_url: bool = False,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> str:
        """
        Convert text to speech and return base64 (optionally as a data URL).

        Useful for JSON APIs and frontend ``<audio src="data:audio/mp3;base64,...">``.
        """
        audio_bytes = Audio.text_to_speech(
            text,
            model=model,
            voice=voice,
            response_format=response_format,
            speed=speed,
            instructions=instructions,
            api_key=api_key,
            base_url=base_url,
            client=client,
            **client_kwargs,
        )
        b64 = base64.b64encode(audio_bytes).decode("utf-8")
        if not data_url:
            return b64
        mime = {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "aac": "audio/aac",
            "flac": "audio/flac",
            "wav": "audio/wav",
            "pcm": "audio/pcm",
        }.get(response_format, "application/octet-stream")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def stream_text_to_speech(
        text_or_chunks: Union[str, Iterator[str]],
        *,
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        response_format: str = DEFAULT_TTS_FORMAT,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        sentence_buffer: bool = True,
        min_chars: int = 40,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Generator[bytes, None, None]:
        """
        Stream TTS audio bytes from a full string or an iterator of text chunks.

        When ``sentence_buffer=True`` (default), incoming stream chunks are
        accumulated until a sentence boundary (or ``min_chars``) so TTS quality
        stays natural while still starting playback early.

        Yields:
            Audio byte segments (same format as ``response_format``).

        Example:
            >>> for audio_part in Audio.stream_text_to_speech(text_stream):
            ...     socket.send(audio_part)
        """
        oai = Audio._get_client(
            api_key=api_key, base_url=base_url, client=client, **client_kwargs
        )

        def _tts_once(segment: str) -> bytes:
            segment = segment.strip()
            if not segment:
                return b""
            kwargs: Dict[str, Any] = {
                "model": model,
                "voice": voice,
                "input": segment,
                "response_format": response_format,
                "speed": speed,
            }
            if instructions:
                kwargs["instructions"] = instructions
            response = oai.audio.speech.create(**kwargs)
            if hasattr(response, "content") and isinstance(response.content, (bytes, bytearray)):
                return bytes(response.content)
            if hasattr(response, "read"):
                return response.read()
            return bytes(response)

        if isinstance(text_or_chunks, str):
            audio = _tts_once(text_or_chunks)
            if audio:
                yield audio
            return

        if not sentence_buffer:
            for chunk in text_or_chunks:
                audio = _tts_once(str(chunk))
                if audio:
                    yield audio
            return

        buffer = ""
        boundaries = ("。", "！", "？", "；", "\n", ".", "!", "?", ";")
        try:
            for chunk in text_or_chunks:
                buffer += str(chunk)
                while True:
                    cut = -1
                    for i, ch in enumerate(buffer):
                        if ch in boundaries and i + 1 >= min_chars:
                            cut = i + 1
                            break
                    if cut < 0 and len(buffer) >= max(min_chars * 3, 120):
                        # force flush on long run-on text
                        cut = len(buffer)
                    if cut < 0:
                        break
                    segment, buffer = buffer[:cut], buffer[cut:]
                    audio = _tts_once(segment)
                    if audio:
                        yield audio
            if buffer.strip():
                audio = _tts_once(buffer)
                if audio:
                    yield audio
        except Exception as e:
            raise Exception(f"Streaming text-to-speech failed: {e}") from e

    # ------------------------------------------------------------------
    # AI input helpers (STT → chain dict)
    # ------------------------------------------------------------------

    @staticmethod
    def as_text_input(
        audio: AudioInput,
        *,
        param_name: str = "question",
        extra: Optional[Dict[str, Any]] = None,
        model: str = DEFAULT_STT_MODEL,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        filename: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Transcribe audio and return a chain invoke dict for Agents.

        This is the primary bridge from voice input → AI chain input.

        Example:
            >>> chain = Agents.chain_create(
            ...     model=llm,
            ...     text_prompt_template="Answer: {question}",
            ... )
            >>> invoke_dict = Audio.as_text_input("ask.wav", param_name="question")
            >>> reply = Agents.chain_batch_generator(chain, invoke_dict)
        """
        text = Audio.speech_to_text(
            audio,
            model=model,
            language=language,
            prompt=prompt,
            filename=filename,
            api_key=api_key,
            base_url=base_url,
            client=client,
            **client_kwargs,
        )
        if not isinstance(text, str):
            text = text.get("text", str(text))  # type: ignore[union-attr]

        payload: Dict[str, Any] = {param_name: text}
        if extra:
            payload.update(extra)
        return payload

    @staticmethod
    def voice_reply(
        audio: AudioInput,
        chain: Any,
        *,
        param_name: str = "question",
        extra: Optional[Dict[str, Any]] = None,
        stt_model: str = DEFAULT_STT_MODEL,
        tts_model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        response_format: str = DEFAULT_TTS_FORMAT,
        language: Optional[str] = None,
        tts_instructions: Optional[str] = None,
        return_text: bool = False,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Union[bytes, Dict[str, Any]]:
        """
        End-to-end voice pipeline: STT → Agents chain → TTS.

        Args:
            audio: User voice input.
            chain: LangChain runnable from ``Agents.chain_create``.
            param_name: Template variable name for transcribed text.
            extra: Extra invoke variables for the chain.
            return_text: If True, return ``{"text": ..., "audio": bytes}``.
                If False (default), return audio bytes only.

        Example:
            >>> audio_out = Audio.voice_reply("ask.wav", chain)
            >>> Path("answer.mp3").write_bytes(audio_out)
        """
        # Local import avoids circular import at module load time
        from .agi_agent import Agents

        invoke_dict = Audio.as_text_input(
            audio,
            param_name=param_name,
            extra=extra,
            model=stt_model,
            language=language,
            api_key=api_key,
            base_url=base_url,
            client=client,
            **client_kwargs,
        )
        reply = Agents.chain_batch_generator(chain, invoke_dict)
        reply_text = reply if isinstance(reply, str) else str(reply)

        audio_bytes = Audio.text_to_speech(
            reply_text,
            model=tts_model,
            voice=voice,
            response_format=response_format,
            instructions=tts_instructions,
            api_key=api_key,
            base_url=base_url,
            client=client,
            **client_kwargs,
        )
        if return_text:
            return {
                "text": reply_text,
                "input_text": invoke_dict.get(param_name),
                "audio": audio_bytes,
            }
        return audio_bytes

    @staticmethod
    def save_temp_audio(audio_bytes: bytes, suffix: str = ".mp3") -> str:
        """
        Write audio bytes to a temporary file and return its path.

        Caller is responsible for deleting the file when done.
        """
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        Path(path).write_bytes(audio_bytes)
        return path

    @staticmethod
    def list_voices() -> List[str]:
        """Return commonly available OpenAI TTS voice ids."""
        return [
            "alloy",
            "ash",
            "ballad",
            "coral",
            "echo",
            "fable",
            "onyx",
            "nova",
            "sage",
            "shimmer",
            "verse",
        ]

    @staticmethod
    def iter_sse_audio(
        text_or_chunks: Union[str, Iterator[str]],
        *,
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_TTS_VOICE,
        response_format: str = DEFAULT_TTS_FORMAT,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        sentence_buffer: bool = True,
        min_chars: int = 40,
        data_url: bool = False,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        **client_kwargs: Any,
    ) -> Generator[str, None, None]:
        """
        Yield base64 audio strings for ``StreamProfile.voice().wrap(...)``.

        Example:
            >>> from agi_agents.sse import StreamProfile
            >>> gen = Audio.iter_sse_audio(Agents.chain_stream_generator(chain, dic))
            >>> for b in StreamProfile.voice().wrap(gen, voice="alloy"):
            ...     yield b
        """
        mime = {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "aac": "audio/aac",
            "flac": "audio/flac",
            "wav": "audio/wav",
            "pcm": "audio/pcm",
        }.get(response_format, "application/octet-stream")

        for audio_bytes in Audio.stream_text_to_speech(
            text_or_chunks,
            model=model,
            voice=voice,
            response_format=response_format,
            speed=speed,
            instructions=instructions,
            sentence_buffer=sentence_buffer,
            min_chars=min_chars,
            api_key=api_key,
            base_url=base_url,
            client=client,
            **client_kwargs,
        ):
            b64 = base64.b64encode(audio_bytes).decode("utf-8")
            if data_url:
                yield f"data:{mime};base64,{b64}"
            else:
                yield b64
