import asyncio
import time
from typing import Optional
import uuid

import numpy as np
from fastrtc import AsyncStreamHandler, WebRTC
from google.genai import types
from websockets.exceptions import ConnectionClosed
from collections import deque

from phase2.core.dialogue_engine import (
    LiveAudioEngine,
    _sanitize_pcm16_bytes,
    build_turn_instruction,
    float32_to_pcm16_16k_bytes,
)
from phase2.core.prompt import (
    TAT_STAGES,
    build_initial_session_instruction,
    build_session_greeting_prompt,
    build_silence_nudge_prompt,
)
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    BOT_PLAYING_KEYS,
    BOT_PLAYING_UNTIL,
    MAX_SILENCE_NUDGES,
    SILENCE_NUDGE_SEC,
    append_turn_log,
    get_or_load_key_history,
    is_bot_audio_playing,
    next_turn_id,
    normalize_user_key,
    remaining_lease_sec,
    save_turn_audio_wav,
    set_bot_playing_state,
    touch_key_lease,
)

_orig_webrtc_preprocess = WebRTC.preprocess


def _safe_webrtc_preprocess(self, payload):
    if payload is None:
        return None
    return _orig_webrtc_preprocess(self, payload)


WebRTC.preprocess = _safe_webrtc_preprocess

MAX_CONCURRENT_SESSIONS = 3
ACTIVE_HANDLERS: dict[str, "LiveGeminiStreamHandler"] = {}
ACTIVE_HANDLERS_LOCK = asyncio.Lock()

PRE_ROLL_BYTES = 9600
SPEECH_RMS_MIN = 0.006
RMS_WINDOW_SEC = 1.5
FLAT_SPAN_MAX = 0.06
OSC_SPAN_MAX = 0.08
OSC_MIN_FLIPS = 4
SPEECH_HOLD_SEC = 1.2


def to_24k_1xN_float32(pcm_int16: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_int16, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size == 0:
        return np.zeros((1, 0), dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / (32768.0 if peak <= 32768.0 else peak)
    return np.clip(arr, -1.0, 1.0).reshape(1, -1).astype(np.float32)


class LiveGeminiStreamHandler(AsyncStreamHandler):
    """Streams 16 kHz mic frames continuously to Gemini Live and emits 24 kHz audio."""

    def __init__(
        self,
        engine: Optional[LiveAudioEngine] = None,
        expected_layout: str = "mono",
        output_sample_rate: int = 24000,
    ) -> None:
        super().__init__(expected_layout=expected_layout, output_sample_rate=output_sample_rate)
        self._engine = engine or LiveAudioEngine()
        self._instance_id = uuid.uuid4().hex[:8]
        self._out_queue: asyncio.Queue = asyncio.Queue()
        self._session_cm = None
        self._session = None
        self._recv_task: Optional[asyncio.Task] = None
        self._conn_lock = asyncio.Lock()
        self._closed = False
        self._session_key = ""
        self._client_session_id = self._instance_id
        self._stage = TAT_STAGES[0]
        self._language = "en"
        self._user_buf: list[str] = []
        self._bot_buf: list[str] = []
        self._rx_frame_count = 0
        self._pcm_send_buf = bytearray()
        self._pre_roll_buf: deque[bytes] = deque()
        self._pre_roll_bytes: int = 0
        self._turn_audio_buf = bytearray()
        self._in_speech: bool = False
        self._speech_start_ts: Optional[float] = None
        self._last_speech_ts = 0.0
        self._utterance_end_ts: Optional[float] = None
        self._flushed_this_pause = False
        self._recent_rms: list[tuple[float, float]] = []
        self._noise_band: Optional[tuple[float, float]] = None
        self._osc_hold_sec: float = SPEECH_HOLD_SEC
        self._bot_audio_playing_until: float = 0.0
        self._bot_turn_active: bool = False
        self._suppress_bot_audio = False
        self._awaiting_initial_greeting = False
        self._did_initial_greeting = False
        self._silence_nudges_sent: int = 0
        self._last_activity_ts: float = time.monotonic()
        self._pending_nudge_attempt: Optional[int] = None
        self._nudge_task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._current_turn_is_nudge = False

    def copy(self) -> "LiveGeminiStreamHandler":
        return LiveGeminiStreamHandler(
            engine=self._engine,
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
        for task in (self._nudge_task, self._recv_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._nudge_task = None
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

            self._stage = TAT_STAGES[0]
            self._client_session_id = self._instance_id

            if len(args) >= 4 and args[0] == "__webrtc_value__":
                self._language = str(args[2] or "en")
                self._session_key = normalize_user_key(str(args[3] or ""))
                if len(args) >= 5 and args[4]:
                    self._client_session_id = str(args[4]).strip()
            elif len(args) >= 3:
                self._language = str(args[1] or "en")
                self._session_key = normalize_user_key(str(args[2] or ""))
                if len(args) >= 4 and args[3]:
                    self._client_session_id = str(args[3]).strip()
            elif len(args) == 2:
                self._language = str(args[1] or "en")
            elif len(args) == 1:
                self._language = str(args[0] or "en")

            await self._register_active_handler()
            touch_key_lease(self._session_key, self._client_session_id)

            base_instruction = build_initial_session_instruction(self._stage, self._language)
            prior_turns = get_or_load_key_history(self._session_key)
            instruction = build_turn_instruction(
                base_instruction=base_instruction,
                history_turns=prior_turns,
            )

            self._loop = asyncio.get_running_loop()
            self._last_activity_ts = time.monotonic()
            self._pending_nudge_attempt = None
            self._session_cm = self._engine.connect(system_instruction=instruction)
            self._session = await self._session_cm.__aenter__()
            self._recv_task = asyncio.create_task(self._receive_loop())
            self._nudge_task = asyncio.create_task(self._silence_nudge_loop())
            print(
                f"[LIVE_STREAM] Session opened key={self._session_key} sid={self._client_session_id} lang={self._language!r} prior_turns={len(prior_turns)}",
                flush=True,
            )

            if not self._did_initial_greeting:
                self._did_initial_greeting = True
                self._awaiting_initial_greeting = True
                self._suppress_bot_audio = False
                greeting_prompt = build_session_greeting_prompt(
                    language=self._language,
                    is_returning=bool(prior_turns),
                )
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=greeting_prompt)],
                    ),
                    turn_complete=True,
                )

    def _push_pre_roll(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        self._pre_roll_buf.append(pcm_16k)
        self._pre_roll_bytes += len(pcm_16k)
        while self._pre_roll_bytes > PRE_ROLL_BYTES and self._pre_roll_buf:
            evicted = self._pre_roll_buf.popleft()
            self._pre_roll_bytes -= len(evicted)

    def _begin_turn_audio(self, include_pre_roll: bool = True) -> None:
        self._turn_audio_buf.clear()
        if include_pre_roll and self._pre_roll_buf:
            self._turn_audio_buf.extend(b"".join(self._pre_roll_buf))
            self._pre_roll_buf.clear()
            self._pre_roll_bytes = 0

    def _clear_turn_audio(self) -> None:
        self._turn_audio_buf.clear()
        self._pre_roll_buf.clear()
        self._pre_roll_bytes = 0
        self._in_speech = False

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
                            self._user_buf.append(in_tx.text)

                        out_tx = getattr(server_content, "output_transcription", None)
                        if out_tx and getattr(out_tx, "text", None):
                            self._bot_buf.append(out_tx.text)

                        if getattr(server_content, "interrupted", False):
                            self._suppress_bot_audio = True
                            self._bot_turn_active = False
                            self._bot_audio_playing_until = 0.0
                            set_bot_playing_state(self._session_key, False)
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
                                            self._utterance_end_ts = None
                                        self._bot_turn_active = True
                                        pcm_arr = np.frombuffer(clean, dtype=np.int16)
                                        chunk_24k = to_24k_1xN_float32(pcm_arr)
                                        chunk_dur = float(chunk_24k.shape[-1]) / 24000.0
                                        until_ts = time.monotonic() + chunk_dur + 0.50
                                        self._bot_audio_playing_until = max(self._bot_audio_playing_until, until_ts)
                                        set_bot_playing_state(self._session_key, True, until_ts)
                                        touch_key_lease(self._session_key, self._client_session_id)
                                        await self._out_queue.put((24000, chunk_24k))

                        if getattr(server_content, "turn_complete", False):
                            if self._utterance_end_ts is not None:
                                self._utterance_end_ts = None
                            self._bot_turn_active = False
                            self._suppress_bot_audio = False
                            done_ts = max(self._bot_audio_playing_until, time.monotonic() + 0.50)
                            self._bot_audio_playing_until = done_ts
                            BOT_PLAYING_UNTIL[self._session_key] = done_ts
                            BOT_PLAYING_KEYS.discard(self._session_key)
                            u_text = "".join(self._user_buf).strip()
                            b_text = "".join(self._bot_buf).strip()
                            is_greeting = self._awaiting_initial_greeting and not u_text and bool(b_text)
                            if is_greeting:
                                u_text = "[Greeting]"
                            self._awaiting_initial_greeting = False

                            is_nudge = self._current_turn_is_nudge
                            self._current_turn_is_nudge = False

                            turn_pcm_bytes = bytes(self._turn_audio_buf)
                            self._clear_turn_audio()

                            if is_greeting:
                                turn_type = "greeting"
                            elif is_nudge or (not u_text and not turn_pcm_bytes):
                                turn_type = "silence_nudge"
                            else:
                                turn_type = "user_turn"

                            print(
                                f"[LIVE_EVENT] turn_complete | key={self._session_key} | type={turn_type} | "
                                f"you={u_text!r} | bot={b_text!r}",
                                flush=True,
                            )
                            if u_text or b_text:
                                turn_id = next_turn_id(self._session_key)
                                audio_path = None
                                audio_dur = None
                                audio_flag = None
                                if turn_type == "user_turn" and u_text:
                                    audio_path, audio_dur, audio_flag = await asyncio.to_thread(
                                        save_turn_audio_wav,
                                        self._session_key,
                                        turn_id,
                                        turn_pcm_bytes,
                                        16000,
                                    )
                                append_turn_log(
                                    session_key=self._session_key,
                                    session_id=self._client_session_id,
                                    stage=self._stage,
                                    language=self._language,
                                    user_text=u_text,
                                    bot_text=b_text,
                                    turn_id=turn_id,
                                    turn_type=turn_type,
                                    audio_path=audio_path,
                                    audio_duration_sec=audio_dur,
                                    audio_quality_flag=audio_flag,
                                    scored=False,
                                )
                            self._user_buf.clear()
                            self._bot_buf.clear()

                        if (
                            self._pending_nudge_attempt is not None
                            and not self._closed
                            and self._session is not None
                            and not self._bot_turn_active
                        ):
                            attempt = self._pending_nudge_attempt
                            self._pending_nudge_attempt = None
                            self._suppress_bot_audio = False
                            touch_key_lease(self._session_key, self._client_session_id)
                            nudge_prompt = build_silence_nudge_prompt(
                                language=self._language,
                                attempt=attempt,
                                max_attempts=MAX_SILENCE_NUDGES,
                            )
                            self._current_turn_is_nudge = True
                            await self._session.send_client_content(
                                turns=types.Content(
                                    role="user",
                                    parts=[types.Part.from_text(text=nudge_prompt)],
                                ),
                                turn_complete=True,
                            )
                            print(
                                f"[SILENCE_NUDGE] sent attempt={attempt}/{MAX_SILENCE_NUDGES} "
                                f"key={self._session_key} sid={self._client_session_id}",
                                flush=True,
                            )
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

    async def _silence_nudge_loop(self) -> None:
        try:
            while not self._closed and self._session is not None:
                await asyncio.sleep(1.0)
                if self._closed or self._session is None:
                    return
                now_ts = time.monotonic()
                lease_info = ACTIVE_KEY_LEASES.get(self._session_key)
                if not isinstance(lease_info, dict) or lease_info.get("session_id") != self._client_session_id:
                    continue
                if is_bot_audio_playing(self._session_key, now_ts):
                    self._last_activity_ts = now_ts
                    continue
                if self._in_speech or self._bot_turn_active or not self._out_queue.empty():
                    continue

                if self._silence_nudges_sent >= MAX_SILENCE_NUDGES:
                    continue

                last_ref = max(float(lease_info.get("last_seen", now_ts)), float(self._last_activity_ts))
                silent_for = now_ts - last_ref

                if silent_for >= SILENCE_NUDGE_SEC:
                    attempt = self._silence_nudges_sent + 1
                    self._silence_nudges_sent = attempt
                    self._pending_nudge_attempt = None
                    self._last_activity_ts = now_ts
                    self._suppress_bot_audio = False
                    touch_key_lease(self._session_key, self._client_session_id)
                    nudge_prompt = build_silence_nudge_prompt(
                        language=self._language,
                        attempt=attempt,
                        max_attempts=MAX_SILENCE_NUDGES,
                    )
                    try:
                        self._current_turn_is_nudge = True
                        await self._session.send_client_content(
                            turns=types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=nudge_prompt)],
                            ),
                            turn_complete=True,
                        )
                        print(
                            f"[SILENCE_NUDGE] sent attempt={attempt}/{MAX_SILENCE_NUDGES} "
                            f"silent_for={silent_for:.1f}s key={self._session_key} sid={self._client_session_id}",
                            flush=True,
                        )
                    except ConnectionClosed as exc:
                        print(f"[SILENCE_NUDGE] send closed: {exc}", flush=True)
                        self._session = None
                        return
        except asyncio.CancelledError:
            return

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

        now = time.monotonic()
        self._recent_rms.append((now, frame_rms))
        self._recent_rms = [(t, r) for (t, r) in self._recent_rms if (now - t) <= RMS_WINDOW_SEC]

        vals = np.array([r for (_t, r) in self._recent_rms], dtype=np.float32)
        max_speech_sec = 10.0

        recent_span = float(np.max(vals) - np.min(vals)) if vals.size >= 3 else 0.0
        is_narrow_or_flat = (vals.size >= 4) and (recent_span <= FLAT_SPAN_MAX)

        centered = vals - float(np.mean(vals)) if vals.size >= 4 else np.array([], dtype=np.float32)
        sign_flips = int(np.sum(np.diff(np.signbit(centered)) != 0)) if centered.size >= 2 else 0
        is_oscillating_noise = (vals.size >= 6) and (sign_flips >= OSC_MIN_FLIPS) and (recent_span <= OSC_SPAN_MAX)

        is_ambient_or_silence = (frame_rms < SPEECH_RMS_MIN) or is_narrow_or_flat or is_oscillating_noise

        if is_ambient_or_silence:
            if self._noise_band is None and vals.size >= 4:
                pad = max(0.015, 0.40 * recent_span)
                self._noise_band = (float(np.min(vals)) - pad, float(np.max(vals)) + pad)
        elif self._noise_band is not None:
            low_b, high_b = self._noise_band
            if frame_rms < low_b or frame_rms > high_b:
                self._noise_band = None

        user_actively_speaking = (frame_rms >= SPEECH_RMS_MIN) and (not is_ambient_or_silence)
        still_playing = (
            self._bot_turn_active
            or (not self._out_queue.empty())
            or (now < self._bot_audio_playing_until)
        )
        if still_playing:
            set_bot_playing_state(self._session_key, True, max(self._bot_audio_playing_until, now + 0.25))
            touch_key_lease(self._session_key, self._client_session_id)
        else:
            BOT_PLAYING_KEYS.discard(self._session_key)

        if user_actively_speaking:
            if (not still_playing) and 0 < self._silence_nudges_sent < MAX_SILENCE_NUDGES:
                self._silence_nudges_sent = 0
            self._pending_nudge_attempt = None
            self._last_activity_ts = now
            touch_key_lease(self._session_key, self._client_session_id)
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ts = now
                self._utterance_end_ts = None
                self._flushed_this_pause = False
                self._suppress_bot_audio = False
                if not self._turn_audio_buf:
                    self._begin_turn_audio(include_pre_roll=True)
                while not self._out_queue.empty():
                    try:
                        self._out_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
            self._last_speech_ts = now
            self._pcm_send_buf.extend(pcm_16k)
            self._turn_audio_buf.extend(pcm_16k)
        elif self._in_speech:
            self._pcm_send_buf.extend(pcm_16k)
            self._turn_audio_buf.extend(pcm_16k)
            exceeded_max = (
                self._speech_start_ts is not None
                and (now - self._speech_start_ts) >= max_speech_sec
            )
            settled_long_enough = (now - self._last_speech_ts) >= self._osc_hold_sec
            if settled_long_enough or exceeded_max:
                self._in_speech = False
                self._speech_start_ts = None
                if self._utterance_end_ts is None:
                    self._utterance_end_ts = now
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
        else:
            self._push_pre_roll(pcm_16k)
            if self._rx_frame_count % 50 == 0:
                cur_rem = remaining_lease_sec(self._session_key, self._client_session_id)
                print(
                    f"[VAD_IDLE] key={self._session_key} sid={self._client_session_id} "
                    f"in_speech={self._in_speech} rms={frame_rms:.4f} span={recent_span:.4f} "
                    f"flips={sign_flips} lease_rem={cur_rem}s",
                    flush=True,
                )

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
        _sr, arr = item
        dur = float(arr.shape[-1]) / float(_sr or 24000)
        until_ts = time.monotonic() + dur + 0.50
        self._bot_audio_playing_until = max(self._bot_audio_playing_until, until_ts)
        set_bot_playing_state(self._session_key, True, until_ts)
        touch_key_lease(self._session_key, self._client_session_id)
        return item

    async def shutdown(self) -> None:
        self._closed = True
        self._bot_turn_active = False
        self._bot_audio_playing_until = 0.0
        set_bot_playing_state(self._session_key, False)
        async with self._conn_lock:
            await self._close_session_locked()
        await self._unregister_active_handler()
        await self._out_queue.put(None)
