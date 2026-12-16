import os
import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Optional
import uuid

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

_orig_webrtc_preprocess = WebRTC.preprocess


def _safe_webrtc_preprocess(self, payload):
    if payload is None:
        return None
    return _orig_webrtc_preprocess(self, payload)


WebRTC.preprocess = _safe_webrtc_preprocess

engine = LiveAudioEngine()

LOG_ROOT = Path(__file__).resolve().parent / "logs"
SESSION_LOG_DIR = LOG_ROOT / "sessions"
ALL_TURNS_LOG_PATH = LOG_ROOT / "all_turns.jsonl"

VALID_USER_KEYS = ("admin", "user")
DEFAULT_USER_KEY = "user"
MAX_CONCURRENT_SESSIONS = 3

# Keyed by (normalized_user_key, session_id)
SESSION_HISTORIES: dict[tuple[str, str], list[dict]] = defaultdict(list)
ACTIVE_HANDLERS: dict[str, "LiveGeminiStreamHandler"] = {}
ACTIVE_HANDLERS_LOCK = asyncio.Lock()

CUSTOM_CSS = """
#voice-stream {
    overflow: hidden !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    height: auto !important;
    min-height: 350px !important;
    max-height: 350px !important;
    padding: 8px 12px 12px 12px !important;
    position: relative !important;
    z-index: 2 !important;
    margin-bottom: 8px !important;
}

#voice-stream .audio-container,
#voice-stream .full-screen {
    position: relative !important;
    inset: auto !important;
    width: 100% !important;
    height: auto !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    overflow: hidden !important;
}

#voice-stream .gradio-webrtc-waveContainer,
#voice-stream .wave-container {
    width: 100% !important;
    height: 250px !important;
    min-height: 250px !important;
    max-height: 250px !important;
    overflow: hidden !important;
    position: relative !important;
}

#voice-stream .wave-svg {
    width: 100% !important;
    height: 300px !important;
    min-height: 300px !important;
    max-height: 300px !important;
    overflow: visible !important;
    position: relative !important;
    top: 0 !important;
    margin-top: 0px !important;
    transform: none !important;
}

#voice-stream .button-wrap {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 8px !important;
    width: fit-content !important;
    max-width: 100% !important;
    margin: 8px auto 4px auto !important;
    transform: none !important;
    position: relative !important;
    z-index: 3 !important;
}

#voice-stream .button-wrap > button {
    width: auto !important;
    min-width: 0 !important;
    max-width: none !important;
    flex: 0 0 auto !important;
    margin: 0 !important;
}

#chat-history-box textarea {
    height: 150px !important;
    min-height: 150px !important;
    max-height: 150px !important;
    overflow-y: auto !important;
    resize: none !important;
    position: relative !important;
    z-index: 1 !important;
}
"""


def _normalize_user_key(raw_key: Optional[str]) -> str:
    cleaned = (raw_key or "").strip().lower()
    return cleaned if cleaned in VALID_USER_KEYS else DEFAULT_USER_KEY


def _safe_log_filename_key(raw_key: Optional[str]) -> str:
    cleaned = (raw_key or DEFAULT_USER_KEY).strip().lower()
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cleaned)
    return safe or DEFAULT_USER_KEY


def _format_messages(key: str, history: list[dict]) -> list[dict]:
    messages: list[dict] = []
    for turn in history:
        u_t = (turn.get("user_text") or "").strip()
        b_t = (turn.get("bot_text") or "").strip()
        messages.append({"role": "user", "content": f"[{key}] {u_t or '[no transcript]'}"})
        messages.append({"role": "assistant", "content": b_t or "[no response text]"})
    return messages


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
    safe_key = _safe_log_filename_key(session_key)
    SESSION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with (SESSION_LOG_DIR / f"{safe_key}.jsonl").open("a", encoding="utf-8") as f:
        f.write(line)
    with ALL_TURNS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


class LiveGeminiStreamHandler(AsyncStreamHandler):
    """Streams 16 kHz mic frames continuously to Gemini Live and emits 24 kHz audio."""

    def __init__(self, expected_layout: str = "mono", output_sample_rate: int = 24000) -> None:
        super().__init__(expected_layout=expected_layout, output_sample_rate=output_sample_rate)
        self._instance_id = uuid.uuid4().hex[:8]
        self._out_queue: asyncio.Queue = asyncio.Queue()
        self._session_cm = None
        self._session = None
        self._recv_task: Optional[asyncio.Task] = None
        self._conn_lock = asyncio.Lock()
        self._closed = False
        self._session_key = DEFAULT_USER_KEY
        self._client_session_id = self._instance_id
        self._stage = TAT_STAGES[0]
        self._language = "en"
        self._user_buf: list[str] = []
        self._bot_buf: list[str] = []
        self._rx_frame_count = 0
        self._pcm_send_buf = bytearray()
        self._in_speech = False
        self._speech_start_ts: Optional[float] = None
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

    async def _register_active_handler(self) -> None:
        async with ACTIVE_HANDLERS_LOCK:
            existing = ACTIVE_HANDLERS.get(self._instance_id)
            if existing is None and len(ACTIVE_HANDLERS) >= MAX_CONCURRENT_SESSIONS:
                print(
                    f"[LIVE_STREAM] Warning: active sessions ({len(ACTIVE_HANDLERS)}) reached cap ({MAX_CONCURRENT_SESSIONS})",
                    flush=True,
                )
            ACTIVE_HANDLERS[self._instance_id] = self

    async def _unregister_active_handler(self) -> None:
        async with ACTIVE_HANDLERS_LOCK:
            ACTIVE_HANDLERS.pop(self._instance_id, None)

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

            if not self.latest_args:
                try:
                    await asyncio.wait_for(self.wait_for_args(), timeout=3.0)
                except asyncio.TimeoutError:
                    pass

            args = list(self.latest_args or [])
            print(f"[LIVE_STREAM] inst={self._instance_id} latest_args={args!r}", flush=True)

            self._stage = TAT_STAGES[0]
            self._client_session_id = self._instance_id

            # FastRTC passes ['__webrtc_value__', webrtc_id, lang_dd, locked_key_box, session_id]
            if len(args) >= 4 and args[0] == "__webrtc_value__":
                self._language = str(args[2] or "en")
                self._session_key = _normalize_user_key(str(args[3] or DEFAULT_USER_KEY))
                if len(args) >= 5 and args[4]:
                    self._client_session_id = str(args[4]).strip()
            elif len(args) >= 3:
                self._language = str(args[1] or "en")
                self._session_key = _normalize_user_key(str(args[2] or DEFAULT_USER_KEY))
                if len(args) >= 4 and args[3]:
                    self._client_session_id = str(args[3]).strip()
            elif len(args) == 2:
                self._language = str(args[1] or "en")
            elif len(args) == 1:
                self._language = str(args[0] or "en")

            if self._session_key not in VALID_USER_KEYS:
                self._session_key = DEFAULT_USER_KEY

            await self._register_active_handler()

            base_instruction = build_initial_session_instruction(self._stage, self._language)
            prior_turns = SESSION_HISTORIES.get((self._session_key, self._client_session_id), [])
            instruction = build_turn_instruction(
                base_instruction=base_instruction,
                history_turns=prior_turns,
            )

            self._session_cm = engine.connect(system_instruction=instruction)
            self._session = await self._session_cm.__aenter__()
            self._recv_task = asyncio.create_task(self._receive_loop())
            print(
                f"[LIVE_STREAM] Session opened key={self._session_key} sid={self._client_session_id} lang={self._language!r}",
                flush=True,
            )

            if not self._did_initial_greeting and not prior_turns:
                self._did_initial_greeting = True
                self._awaiting_initial_greeting = True
                self._suppress_bot_audio = False
                greeting_prompt = (
                    "Start the session now by greeting the participant warmly in one short, natural sentence "
                    "and asking an easy opening question to begin."
                    if self._language == "en"
                    else "请用中文语音回答并开始对话：用一句简短自然的中文问候语向对方打招呼，并提出一个轻松的开场问题。"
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
                                print(f"[TIMING] first_in_tx key={self._session_key} text={in_tx.text!r}", flush=True)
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
                            audio_parts = 0
                            for part in model_turn.parts:
                                inline_data = getattr(part, "inline_data", None)
                                if inline_data and getattr(inline_data, "data", None):
                                    audio_parts += 1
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
                            print(f"[AUDIO_PARTS] lang={self._language} count={audio_parts}", flush=True)

                        if getattr(server_content, "turn_complete", False):
                            if self._utterance_end_ts is not None:
                                total_turn_lag = time.monotonic() - self._utterance_end_ts
                                print(f"[TIMING] turn_complete lag_after_pause={total_turn_lag:.2f}s", flush=True)
                                self._utterance_end_ts = None
                            self._suppress_bot_audio = False
                            u_text = "".join(self._user_buf).strip()
                            b_text = "".join(self._bot_buf).strip()
                            if self._awaiting_initial_greeting and not u_text and b_text:
                                u_text = "[Greeting]"
                            self._awaiting_initial_greeting = False
                            print(
                                f"[LIVE_EVENT] turn_complete | key={self._session_key} | you={u_text!r} | bot={b_text!r}",
                                flush=True,
                            )
                            if u_text or b_text:
                                entry = {
                                    "stage": self._stage,
                                    "session_id": self._client_session_id,
                                    "user_text": u_text,
                                    "bot_text": b_text,
                                }
                                SESSION_HISTORIES[(self._session_key, self._client_session_id)].append(entry)
                                print(
                                    f"[HISTORY_APPEND] key={self._session_key} sid={self._client_session_id} count={len(SESSION_HISTORIES[(self._session_key, self._client_session_id)])}",
                                    flush=True,
                                )
                                _append_jsonl(
                                    self._session_key,
                                    {
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "session_key": self._session_key,
                                        "session_id": self._client_session_id,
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

        if frame_rms <= 1e-6 and not self._in_speech:
            return

        self._rx_frame_count += 1
        if self._rx_frame_count % 50 == 1:
            print(f"[MIC_RX] key={self._session_key} frames={self._rx_frame_count} sr={src_sr} rms={frame_rms:.4f}", flush=True)

        now = time.monotonic()
        onset_thresh = 0.045
        quiet_thresh = 0.025
        silence_sec = 0.75
        max_speech_sec = 10.0

        if frame_rms >= onset_thresh:
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ts = now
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
            exceeded_max = (
                self._speech_start_ts is not None
                and (now - self._speech_start_ts) >= max_speech_sec
            )
            quiet_long_enough = (
                frame_rms <= quiet_thresh
                and (now - self._last_speech_ts) >= silence_sec
            )
            if quiet_long_enough or exceeded_max:
                self._in_speech = False
                self._speech_start_ts = None
                if self._utterance_end_ts is None:
                    self._utterance_end_ts = now
                    reason = "max_duration" if exceeded_max else "silence"
                    print(f"[TIMING] speech_ended ({reason}) at={now:.3f} rms={frame_rms:.4f}", flush=True)
                if not self._flushed_this_pause:
                    self._flushed_this_pause = True
                    flush_bytes = bytes(self._pcm_send_buf)
                    self._pcm_send_buf.clear()
                    if flush_bytes:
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
        await self._unregister_active_handler()
        await self._out_queue.put(None)


def sync_transcript(
    last_count: Optional[int],
    locked_key: Optional[str],
    session_id: Optional[str],
    current_messages: Optional[list[dict]],
):
    prev_count = last_count if isinstance(last_count, int) else 0
    raw_sid = session_id() if callable(session_id) else session_id
    sid = str(raw_sid or "").strip()
    if not sid:
        return gr.skip(), prev_count, gr.skip()

    key = _normalize_user_key(locked_key)
    history = SESSION_HISTORIES.get((key, sid), [])
    ui_empty = not current_messages
    if len(history) == prev_count and not ui_empty:
        return gr.skip(), prev_count, gr.skip()

    messages = _format_messages(key, history)
    return messages, len(history), f"User '{key}' · Session {sid} · Completed turns: {len(history)}"


def _new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def _initialize_session(choice: str, raw_user_key: str):
    selected_lang = "zh" if choice == "zh" else "en"
    selected_key = _normalize_user_key(raw_user_key)
    sid = _new_session_id()
    history = SESSION_HISTORIES.get((selected_key, sid), [])
    messages = _format_messages(selected_key, history)

    return (
        gr.update(value=selected_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),
        gr.update(visible=True),
        messages,
        len(history),
        sid,
        f"Initialized as '{selected_key}' ({selected_lang}) · Session {sid} · Prior turns: {len(history)}.",
    )


def build_ui() -> gr.Blocks:
    handler = LiveGeminiStreamHandler()

    with gr.Blocks(title="MindMirror — Live Conversational Stream", css=CUSTOM_CSS) as demo:
        gr.Markdown("### MindMirror Continuous Live Voice Dialogue")

        rendered_count_state = gr.State(0)
        session_id_state = gr.State(_new_session_id())
        en_state = gr.State("en")
        zh_state = gr.State("zh")

        with gr.Group(visible=True) as init_panel:
            gr.Markdown("#### Initialize Session")
            gr.Markdown("Enter key code ('admin' or 'user') and choose language. Both lock after initialization.")

            user_key_box = gr.Textbox(
                label="Key Code ('admin' or 'user')",
                value=DEFAULT_USER_KEY,
                placeholder="admin or user",
                interactive=True,
            )

            with gr.Row():
                pick_en_btn = gr.Button("Start with English (en)", variant="primary")
                pick_zh_btn = gr.Button("Start with 中文 (zh)", variant="secondary")

        with gr.Column(visible=False) as main_ui:
            with gr.Row(visible=False):
                lang_dd = gr.Dropdown(
                    choices=["en", "zh"],
                    value="en",
                    label="Language (Locked)",
                    interactive=False,
                )
                locked_key_box = gr.Textbox(
                    label="Key Code (Locked)",
                    value=DEFAULT_USER_KEY,
                    interactive=False,
                )

            webrtc = WebRTC(
                mode="send-receive",
                modality="audio",
                label="Live Voice Stream",
                elem_id="voice-stream",
                button_labels={
                    "start": "Start Chat",
                    "stop": "Stop",
                    "waiting": "Connecting...",
                },
                rtc_configuration={"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
            )

            status_box = gr.Textbox(
                label="Status",
                value="Waiting for initialization...",
                interactive=False,
            )

            chatbot = gr.Chatbot(
                label="Conversation History",
                height=220,
                type="messages",
                allow_tags=False,
                elem_id="chat-history",
            )

        init_outputs = [
            lang_dd,
            locked_key_box,
            init_panel,
            main_ui,
            chatbot,
            rendered_count_state,
            session_id_state,
            status_box,
        ]

        pick_en_btn.click(
            fn=_initialize_session,
            inputs=[en_state, user_key_box],
            outputs=init_outputs,
            queue=False,
        )
        pick_zh_btn.click(
            fn=_initialize_session,
            inputs=[zh_state, user_key_box],
            outputs=init_outputs,
            queue=False,
        )

        timer = gr.Timer(2.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[rendered_count_state, locked_key_box, session_id_state, chatbot],
            outputs=[chatbot, rendered_count_state, status_box],
            queue=False,
        )

        webrtc.stream(
            fn=handler,
            inputs=[webrtc, lang_dd, locked_key_box, session_id_state],
            outputs=[webrtc],
            concurrency_limit=MAX_CONCURRENT_SESSIONS,
            send_input_on="change",
        )

    demo.queue()
    return demo


def main() -> None:
    demo = build_ui()
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    demo.launch(server_name=host, server_port=7860)


if __name__ == "__main__":
    main()
