import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Optional

import gradio as gr
import numpy as np
from fastrtc import AsyncStreamHandler, WebRTC
from google.genai import types
from websockets.exceptions import ConnectionClosed

from dialogue_engine import (
    LiveAudioEngine,
    _sanitize_pcm16_bytes,
    build_turn_instruction,
    float32_to_pcm16_16k_bytes,
)
from prompt import TAT_STAGES, build_initial_session_instruction

engine = LiveAudioEngine()

LOG_ROOT = Path(__file__).resolve().parent / "logs"
SESSION_LOG_DIR = LOG_ROOT / "sessions"
ALL_TURNS_LOG_PATH = LOG_ROOT / "all_turns.jsonl"

SESSION_HISTORIES: dict[str, list[dict]] = defaultdict(list)
LATEST_SESSION_KEY: dict[str, str] = {"current": "default"}


def _to_24k_1xN_float32(pcm_int16: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_int16, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size == 0:
        return np.zeros((1, 0), dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / (32768.0 if peak <= 32768.0 else peak)
    return np.clip(arr, -1.0, 1.0).reshape(1, -1).astype(np.float32)


def _append_jsonl(session_key: str, record: dict) -> None:
    SESSION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with (SESSION_LOG_DIR / f"{session_key}.jsonl").open("a", encoding="utf-8") as f:
        f.write(line)
    with ALL_TURNS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


class LiveGeminiStreamHandler(AsyncStreamHandler):
    """Streams 16 kHz mic frames continuously to Gemini Live and emits 24 kHz audio."""

    def __init__(self, expected_layout: str = "mono", output_sample_rate: int = 24000) -> None:
        super().__init__(expected_layout=expected_layout, output_sample_rate=output_sample_rate)
        self._out_queue: asyncio.Queue = asyncio.Queue()
        self._session_cm = None
        self._session = None
        self._recv_task: Optional[asyncio.Task] = None
        self._conn_lock = asyncio.Lock()
        self._closed = False
        self._session_key = "default"
        self._stage = TAT_STAGES[0]
        self._language = "en"
        self._user_buf: list[str] = []
        self._bot_buf: list[str] = []
        self._rx_frame_count = 0
        self._pcm_send_buf = bytearray()
        self._in_speech = False
        self._last_speech_ts = 0.0
        self._utterance_end_ts: Optional[float] = None
        self._flushed_this_pause = False
        self._suppress_bot_audio = False
        self._awaiting_initial_greeting = False
        self._did_initial_greeting = False

    def copy(self) -> "LiveGeminiStreamHandler":
        return LiveGeminiStreamHandler(
            expected_layout=self.expected_layout,
            output_sample_rate=self.output_sample_rate,
        )

    async def _close_session_locked(self) -> None:
        if self._recv_task is not None and not self._recv_task.done():
            self._recv_task.cancel()
            await asyncio.gather(self._recv_task, return_exceptions=True)
        self._recv_task = None

        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(None, None, None)
            except Exception:
                pass
            self._session_cm = None
        self._session = None

    async def _ensure_session(self) -> None:
        if self._closed:
            return
        async with self._conn_lock:
            if (
                self._closed
                or (
                    self._session is not None
                    and self._recv_task is not None
                    and not self._recv_task.done()
                )
            ):
                return

            await self._close_session_locked()

            args = list(self.latest_args or [])
            print(f"[LIVE_STREAM] latest_args={args!r}", flush=True)

            if len(args) >= 4 and args[0] == "__webrtc_value__":
                self._session_key = str(args[1] or "default")
                self._stage = str(args[2] or TAT_STAGES[0])
                self._language = str(args[3] or "en")
            elif len(args) >= 3:
                self._session_key = str(args[0] or "default")
                self._stage = str(args[1] or TAT_STAGES[0])
                self._language = str(args[2] or "en")
            elif len(args) == 2:
                self._stage = str(args[0] or TAT_STAGES[0])
                self._language = str(args[1] or "en")
            elif len(args) == 1:
                self._stage = str(args[0] or TAT_STAGES[0])

            LATEST_SESSION_KEY["current"] = self._session_key

            if self._session_key != "default" and SESSION_HISTORIES.get("default"):
                SESSION_HISTORIES[self._session_key].extend(SESSION_HISTORIES["default"])
                SESSION_HISTORIES["default"].clear()

            base_instruction = build_initial_session_instruction(self._stage, self._language)
            prior_turns = SESSION_HISTORIES.get(self._session_key, [])
            instruction = build_turn_instruction(
                base_instruction=base_instruction,
                history_turns=prior_turns,
            )

            self._session_cm = engine.connect(system_instruction=instruction)
            self._session = await self._session_cm.__aenter__()
            self._recv_task = asyncio.create_task(self._receive_loop())
            print(
                f"[LIVE_STREAM] Session opened key={self._session_key} stage={self._stage!r}",
                flush=True,
            )

            if not self._did_initial_greeting and not prior_turns:
                self._did_initial_greeting = True
                self._awaiting_initial_greeting = True
                greeting_prompt = (
                    "Start the session now by greeting the participant warmly in one short, natural sentence "
                    "and asking an easy opening question to begin."
                    if self._language == "en"
                    else "现在开始对话：用一句简短自然的问候语向对方打招呼，并提出一个轻松的开场问题。"
                )
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=greeting_prompt)],
                    ),
                    turn_complete=True,
                )

    async def start_up(self) -> None:
        try:
            await asyncio.wait_for(self.wait_for_args(), timeout=5.0)
        except asyncio.TimeoutError:
            pass
        await self._ensure_session()

    async def _receive_loop(self) -> None:
        try:
            while not self._closed and self._session is not None:
                try:
                    async for response in self._session.receive():
                        if self._closed:
                            return
                        server_content = getattr(response, "server_content", None)
                        if not server_content:
                            continue

                        in_tx = getattr(server_content, "input_transcription", None)
                        if in_tx and getattr(in_tx, "text", None):
                            if not self._user_buf:
                                print(f"[TIMING] first_in_tx text={in_tx.text!r}", flush=True)
                            self._user_buf.append(in_tx.text)

                        out_tx = getattr(server_content, "output_transcription", None)
                        if out_tx and getattr(out_tx, "text", None):
                            self._bot_buf.append(out_tx.text)

                        if getattr(server_content, "interrupted", False):
                            print("[LIVE_EVENT] interrupted -> suppressing & draining bot audio", flush=True)
                            self._suppress_bot_audio = True
                            while not self._out_queue.empty():
                                try:
                                    self._out_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            continue

                        model_turn = getattr(server_content, "model_turn", None)
                        if model_turn and getattr(model_turn, "parts", None):
                            for part in model_turn.parts:
                                inline_data = getattr(part, "inline_data", None)
                                if inline_data and getattr(inline_data, "data", None):
                                    if self._suppress_bot_audio:
                                        continue
                                    clean = _sanitize_pcm16_bytes(inline_data.data)
                                    if clean:
                                        if self._utterance_end_ts is not None:
                                            lag = time.monotonic() - self._utterance_end_ts
                                            print(f"[TIMING] first_bot_audio lag_after_pause={lag:.2f}s", flush=True)
                                            self._utterance_end_ts = None
                                        pcm_arr = np.frombuffer(clean, dtype=np.int16)
                                        await self._out_queue.put((24000, _to_24k_1xN_float32(pcm_arr)))

                        if getattr(server_content, "turn_complete", False):
                            self._suppress_bot_audio = False
                            u_text = "".join(self._user_buf).strip()
                            b_text = "".join(self._bot_buf).strip()
                            if self._awaiting_initial_greeting and not u_text and b_text:
                                u_text = "[Greeting]"
                            self._awaiting_initial_greeting = False
                            print(f"[LIVE_EVENT] turn_complete | you={u_text!r} | bot={b_text!r}", flush=True)
                            if u_text or b_text:
                                SESSION_HISTORIES[self._session_key].append(
                                    {
                                        "stage": self._stage,
                                        "user_text": u_text,
                                        "bot_text": b_text,
                                    }
                                )
                                _append_jsonl(
                                    self._session_key,
                                    {
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "session_key": self._session_key,
                                        "stage": self._stage,
                                        "language": self._language,
                                        "user_text": u_text,
                                        "bot_text": b_text,
                                    },
                                )
                            self._user_buf.clear()
                            self._bot_buf.clear()
                    await asyncio.sleep(0.05)
                except StopAsyncIteration:
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            print("[LIVE_STREAM] receive loop cancelled", flush=True)
            self._session = None
        except ConnectionClosed as exc:
            print(f"[LIVE_STREAM] receive loop closed: {exc}", flush=True)
            self._session = None
        except Exception as exc:
            print(f"[LIVE_STREAM] receive loop error: {exc}", flush=True)
            self._session = None

    async def receive(self, frame: tuple[int, np.ndarray]) -> None:
        if self._closed or frame is None:
            return
        if self._session is None or self._recv_task is None or self._recv_task.done():
            await self._ensure_session()
        if self._session is None:
            return

        src_sr, samples = frame
        norm = np.asarray(samples, dtype=np.float32).squeeze()
        if norm.ndim > 1:
            norm = norm.mean(axis=-1)
        if norm.size == 0:
            return
        if float(np.max(np.abs(norm))) > 1.5:
            norm = norm / 32768.0
        norm = np.clip(norm, -1.0, 1.0).astype(np.float32)
        frame_rms = float(np.sqrt(np.mean(norm ** 2)))

        pcm_16k = float32_to_pcm16_16k_bytes(norm, int(src_sr))
        if not pcm_16k:
            return

        self._rx_frame_count += 1
        if self._rx_frame_count % 50 == 1:
            print(f"[MIC_RX] frames={self._rx_frame_count} sr={src_sr} rms={frame_rms:.4f}", flush=True)

        now = time.monotonic()
        onset_thresh = 0.11
        quiet_thresh = 0.075

        if frame_rms >= onset_thresh:
            if not self._in_speech:
                self._in_speech = True
                self._utterance_end_ts = None
                self._flushed_this_pause = False
                self._suppress_bot_audio = False
                while not self._out_queue.empty():
                    try:
                        self._out_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                print(f"[TIMING] speech_started at={now:.3f} rms={frame_rms:.4f}", flush=True)
            self._last_speech_ts = now
            self._pcm_send_buf.extend(pcm_16k)
        elif self._in_speech:
            self._pcm_send_buf.extend(pcm_16k)
            if frame_rms <= quiet_thresh and (now - self._last_speech_ts) >= 1.1:
                self._in_speech = False
                if self._utterance_end_ts is None:
                    self._utterance_end_ts = now
                    print(f"[TIMING] speech_ended at={now:.3f} rms={frame_rms:.4f}", flush=True)
                if not self._flushed_this_pause:
                    self._flushed_this_pause = True
                    flush_bytes = bytes(self._pcm_send_buf) + (b"\x00" * 6400)
                    self._pcm_send_buf.clear()
                    try:
                        await self._session.send_realtime_input(
                            audio=types.Blob(data=flush_bytes, mime_type="audio/pcm;rate=16000")
                        )
                    except ConnectionClosed as exc:
                        print(f"[LIVE_STREAM] flush closed: {exc}", flush=True)
                        self._session = None
                    return

        if len(self._pcm_send_buf) >= 3200:
            chunk = bytes(self._pcm_send_buf)
            self._pcm_send_buf.clear()
            try:
                await self._session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )
            except ConnectionClosed as exc:
                print(f"[LIVE_STREAM] send_realtime_input closed: {exc}", flush=True)
                self._session = None

    async def emit(self):
        if self._closed and self._out_queue.empty():
            return None
        try:
            item = await asyncio.wait_for(self._out_queue.get(), timeout=0.2)
        except asyncio.TimeoutError:
            return None
        if item is None:
            return None
        return item

    async def shutdown(self) -> None:
        self._closed = True
        async with self._conn_lock:
            await self._close_session_locked()
        await self._out_queue.put(None)


def sync_transcript(last_count: int):
    key = LATEST_SESSION_KEY.get("current") or "default"
    history = SESSION_HISTORIES.get(key, [])
    if len(history) == last_count:
        return gr.skip(), last_count, gr.skip()

    messages: list[dict] = []
    for turn in history:
        u_t = (turn.get("user_text") or "").strip()
        b_t = (turn.get("bot_text") or "").strip()
        messages.append({"role": "user", "content": f"[{key}] {u_t or '[no transcript]'}"})
        messages.append({"role": "assistant", "content": b_t or "[no response text]"})

    return messages, len(history), f"Session {key} · Completed turns: {len(history)}"


def clear_chat():
    key = LATEST_SESSION_KEY.get("current") or "default"
    SESSION_HISTORIES[key].clear()
    SESSION_HISTORIES["default"].clear()
    return [], 0, "Conversation cleared."


def build_ui() -> gr.Blocks:
    handler = LiveGeminiStreamHandler()

    with gr.Blocks(title="MindMirror — Live Conversational Stream") as demo:
        gr.Markdown("### MindMirror Continuous Live Voice Dialogue")

        rendered_count_state = gr.State(0)

        with gr.Row():
            stage_dd = gr.Dropdown(
                choices=TAT_STAGES,
                value=TAT_STAGES[0],
                label="Initial TAT Stage",
                interactive=True,
            )
            lang_dd = gr.Dropdown(
                choices=["en", "zh"],
                value="en",
                label="Language",
                interactive=True,
            )
            clear_btn = gr.Button("Clear Chat", variant="secondary", interactive=True)

        with gr.Row():
            webrtc = WebRTC(
                mode="send-receive",
                modality="audio",
                label="Live Voice Stream",
            )

        status_box = gr.Textbox(label="Status", interactive=False)

        chatbot = gr.Chatbot(
            label="Conversation History",
            height=420,
            type="messages",
            allow_tags=False,
        )

        timer = gr.Timer(2.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[rendered_count_state],
            outputs=[chatbot, rendered_count_state, status_box],
            queue=False,
        )

        webrtc.stream(
            fn=handler,
            inputs=[webrtc, stage_dd, lang_dd],
            outputs=[webrtc],
        )
        clear_btn.click(
            fn=clear_chat,
            inputs=None,
            outputs=[chatbot, rendered_count_state, status_box],
            queue=False,
        )

    demo.queue()
    return demo


def main() -> None:
    demo = build_ui()
    demo.launch()


if __name__ == "__main__":
    main()
