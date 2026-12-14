import asyncio
import os
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompt import TAT_STAGES, build_initial_session_instruction

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DEFAULT_LIVE_MODEL = os.environ.get(
    "GEMINI_LIVE_MODEL",
    "gemini-3.1-flash-live-preview",
)
DEFAULT_SYSTEM_INSTRUCTION = build_initial_session_instruction(TAT_STAGES[0], "en")


def create_live_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )


def float32_to_pcm16_16k_bytes(samples: np.ndarray, src_sr: int) -> bytes:
    """Converts float32/int audio into 16 kHz, 16-bit mono little-endian PCM bytes."""
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size == 0:
        return b""

    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / (32768.0 if peak <= 32768.0 else peak)

    if src_sr != 16000:
        duration = arr.shape[0] / float(src_sr)
        dst_len = max(1, int(round(duration * 16000)))
        x_old = np.linspace(0.0, duration, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, duration, num=dst_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm16.tobytes()


def _sanitize_pcm16_bytes(pcm_bytes: bytes) -> bytes:
    """Ensures even byte length for 16-bit (2-byte) samples."""
    even_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    return pcm_bytes[:even_len] if even_len > 0 else b""


class LiveAudioEngine:
    """Handles Gemini Live WebSocket session, 16 kHz PCM input, and 24 kHz PCM output."""

    def __init__(
        self,
        model: str = DEFAULT_LIVE_MODEL,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.model = model
        self.system_instruction = system_instruction
        self.client = client or create_live_client()

    def build_config(self, system_instruction: Optional[str] = None) -> types.LiveConnectConfig:
        instruction = (
            system_instruction
            if system_instruction is not None
            else self.system_instruction
        )
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=instruction)]
            ),
        )

    def connect(self, system_instruction: Optional[str] = None):
        return self.client.aio.live.connect(
            model=self.model,
            config=self.build_config(system_instruction=system_instruction),
        )

    async def send_pcm16_16k(self, session, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        await session.send_realtime_input(
            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
        )

    async def iter_events(self, session) -> AsyncIterator[dict]:
        async for response in session.receive():
            server_content = getattr(response, "server_content", None)
            if not server_content:
                continue

            in_tx = getattr(server_content, "input_transcription", None)
            if in_tx and getattr(in_tx, "text", None):
                yield {"type": "user_text", "text": in_tx.text}

            out_tx = getattr(server_content, "output_transcription", None)
            if out_tx and getattr(out_tx, "text", None):
                yield {"type": "bot_text", "text": out_tx.text}

            if getattr(server_content, "interrupted", False):
                yield {"type": "interrupted"}
                continue

            model_turn = getattr(server_content, "model_turn", None)
            if model_turn and getattr(model_turn, "parts", None):
                for part in model_turn.parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        clean_chunk = _sanitize_pcm16_bytes(inline_data.data)
                        if clean_chunk:
                            yield {"type": "bot_audio_24k", "data": clean_chunk}

            if getattr(server_content, "turn_complete", False):
                yield {"type": "turn_complete"}

    async def run_audio_turn(
        self,
        audio_tuple: tuple[int, np.ndarray],
        system_instruction: Optional[str] = None,
        chunk_bytes: int = 3200,
        realtime_pacing: bool = True,
        recv_timeout: float = 20.0,
    ) -> tuple[Optional[tuple[int, np.ndarray]], str, str, str]:
        src_sr, samples = audio_tuple
        arr = np.asarray(samples, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0

        pcm_16k = float32_to_pcm16_16k_bytes(arr, int(src_sr))
        if not pcm_16k:
            return None, "", "", "Empty audio input."

        user_parts: list[str] = []
        bot_parts: list[str] = []
        bot_pcm_chunks: list[bytes] = []

        async with self.connect(system_instruction=system_instruction) as session:
            for offset in range(0, len(pcm_16k), chunk_bytes):
                chunk = pcm_16k[offset : offset + chunk_bytes]
                await self.send_pcm16_16k(session, chunk)
                if realtime_pacing:
                    await asyncio.sleep(0.10)

            await session.send_realtime_input(audio_stream_end=True)

            async def _collect_turn() -> None:
                async for event in self.iter_events(session):
                    etype = event["type"]
                    if etype == "user_text":
                        user_parts.append(event["text"])
                    elif etype == "bot_text":
                        bot_parts.append(event["text"])
                    elif etype == "bot_audio_24k":
                        bot_pcm_chunks.append(event["data"])
                    elif etype == "turn_complete":
                        break

            try:
                await asyncio.wait_for(_collect_turn(), timeout=recv_timeout)
            except asyncio.TimeoutError:
                pass

        user_text = "".join(user_parts).strip()
        bot_text = "".join(bot_parts).strip()
        merged_pcm = _sanitize_pcm16_bytes(b"".join(bot_pcm_chunks))

        if not merged_pcm:
            return None, user_text, bot_text, f"No 24 kHz audio returned (rms={rms:.5f})."

        reply_int16 = np.frombuffer(merged_pcm, dtype=np.int16)
        return (24000, reply_int16), user_text, bot_text, f"Done ({len(merged_pcm)} bytes @ 24 kHz)."
