import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Optional
import uuid

import numpy as np
from fastrtc import AsyncStreamHandler, WebRTC
from google.genai import types
from websockets.exceptions import ConnectionClosed

from phase2.core.audio_capture import TurnAudioCapture
from phase2.core.audio_utils import (
    float32_to_pcm16_16k_bytes,
    normalize_mono_float32,
    sanitize_pcm16_bytes,
)
from phase2.core.config import (
    MAX_CONCURRENT_SESSIONS,
    MAX_SILENCE_NUDGES,
    SILENCE_NUDGE_SEC,
)
from phase2.core.dialogue_engine import (
    LiveAudioEngine,
    build_turn_instruction,
)
from phase2.core.feature_extractor import get_feature_extractor
from phase2.core.personality_engine import PersonalityEngine, get_personality_engine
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
    append_turn_log,
    append_turn_scoring_log,
    get_or_load_key_history,
    is_bot_audio_playing,
    next_turn_id,
    normalize_user_key,
    save_turn_audio_wav,
    save_turn_features_npz,
    set_bot_playing_state,
    touch_key_lease,
    user_log_path,
)

_orig_webrtc_preprocess = WebRTC.preprocess


def _safe_webrtc_preprocess(self, payload):
    if payload is None:
        return None
    return _orig_webrtc_preprocess(self, payload)


WebRTC.preprocess = _safe_webrtc_preprocess

ACTIVE_HANDLERS: dict[str, "LiveGeminiStreamHandler"] = {}
ACTIVE_HANDLERS_LOCK = asyncio.Lock()

_SCORING_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mindmirror_score")
_SCORING_TASKS: set[asyncio.Task] = set()


def _run_turn_scoring_sync(
    audio_source: Optional[str | bytes],
    transcript: str,
) -> tuple[dict, np.ndarray, np.ndarray]:
    extractor = get_feature_extractor()
    engine = get_personality_engine()

    u_a, u_l, t_feat_ms, duration_sec = extractor.extract(audio_source, transcript)
    result = engine.predict(u_a, u_l)

    t_total_ms = float(t_feat_ms) + float(result.t_inf_ms)
    denom_ms = max(float(duration_sec) * 1000.0, 1e-6)
    rtf = t_total_ms / denom_ms

    payload = {
        "predictions": result.predictions,
        "latencies_ms": result.latencies_ms,
        "t_feat_ms": round(float(t_feat_ms), 3),
        "t_inf_ms": float(result.t_inf_ms),
        "t_total_ms": round(t_total_ms, 3),
        "rtf": round(float(rtf), 4),
        "audio_duration_sec": round(float(duration_sec), 3),
        "alpha_t": result.alpha_t,
    }
    return payload, np.asarray(u_a, dtype=np.float32), np.asarray(u_l, dtype=np.float32)


def get_active_draft_transcript(session_key: str, session_id: str) -> tuple[str, str, bool]:
    norm_key = (session_key or "").strip().lower()
    sid = (session_id or "").strip()
    if not norm_key or not sid:
        return "", "", False
    for handler in ACTIVE_HANDLERS.values():
        if (
            not handler._closed
            and (handler._session_key or "").strip().lower() == norm_key
            and (handler._client_session_id or "").strip() == sid
        ):
            return handler.get_draft_transcript()
    return "", "", False


def get_active_user_voice_state(session_key: str, session_id: str) -> tuple[bool, float]:
    norm_key = (session_key or "").strip().lower()
    sid = (session_id or "").strip()
    if not norm_key or not sid:
        return False, 0.0
    for handler in ACTIVE_HANDLERS.values():
        if (
            not handler._closed
            and (handler._session_key or "").strip().lower() == norm_key
            and (handler._client_session_id or "").strip() == sid
        ):
            return handler.get_user_voice_state()
    return False, 0.0


def to_24k_1xN_float32(pcm_int16: np.ndarray) -> np.ndarray:
    arr = normalize_mono_float32(pcm_int16)
    if arr.size == 0:
        return np.zeros((1, 0), dtype=np.float32)
    return arr.reshape(1, -1).astype(np.float32)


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
        self._utterance_end_ts: Optional[float] = None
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
        self._capture = TurnAudioCapture()
        self._user_speaking: bool = False
        self._user_rms_level: float = 0.0
        self._last_scoring_result: Optional[dict] = None

    def copy(self) -> "LiveGeminiStreamHandler":
        return LiveGeminiStreamHandler(
            engine=self._engine,
            expected_layout=self.expected_layout,
            output_sample_rate=self.output_sample_rate,
        )

    def get_user_voice_state(self) -> tuple[bool, float]:
        if not self._capture.in_speech:
            return False, 0.0
        return bool(self._user_speaking), float(self._user_rms_level)

    def get_draft_transcript(self) -> tuple[str, str, bool]:
        user_draft = "".join(self._user_buf)
        bot_draft = "".join(self._bot_buf)
        return user_draft, bot_draft, bool(self._awaiting_initial_greeting)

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
            self._capture.reset_for_new_session()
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

    async def start_up(self) -> None:
        try:
            await asyncio.wait_for(self.wait_for_args(), timeout=5.0)
        except asyncio.TimeoutError:
            pass
        await self._ensure_session()

    async def _score_turn_background(
        self,
        turn_id: str,
        audio_source: Optional[str | bytes],
        transcript: str,
    ) -> None:
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
            payload, u_a, u_l = await loop.run_in_executor(
                _SCORING_EXECUTOR,
                _run_turn_scoring_sync,
                audio_source,
                transcript,
            )
            if self._closed:
                return
            feature_path = await asyncio.to_thread(
                save_turn_features_npz,
                self._session_key,
                turn_id,
                u_a,
                u_l,
                self._client_session_id,
            )
            if feature_path is None:
                print(
                    f"[SCORING_BG] warning: missing feature_path for turn_id={turn_id} key={self._session_key}",
                    flush=True,
                )
            payload["turn_id"] = turn_id
            payload["session_key"] = self._session_key
            payload["session_id"] = self._client_session_id
            payload["feature_path"] = feature_path
            self._last_scoring_result = payload
            await asyncio.to_thread(
                append_turn_scoring_log,
                self._session_key,
                self._client_session_id,
                turn_id,
                payload,
            )
        except Exception as exc:
            print(
                f"[SCORING_BG] turn_id={turn_id} key={self._session_key} error={exc}",
                flush=True,
            )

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
                                    clean = sanitize_pcm16_bytes(inline_data.data)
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
                            self._capture.clear_utterance_end()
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

                            turn_pcm_bytes = self._capture.take_turn_pcm_and_reset()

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
                                        self._capture.hold_sec,
                                    )
                                    wav_path = user_log_path(self._session_key, "audio") / f"{turn_id}.wav"
                                    scoring_source = (
                                        str(wav_path)
                                        if (audio_path and wav_path.exists())
                                        else turn_pcm_bytes
                                    )
                                    task = asyncio.create_task(
                                        self._score_turn_background(
                                            turn_id=turn_id,
                                            audio_source=scoring_source,
                                            transcript=u_text,
                                        )
                                    )
                                    _SCORING_TASKS.add(task)
                                    task.add_done_callback(_SCORING_TASKS.discard)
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
                if self._capture.in_speech or self._bot_turn_active or not self._out_queue.empty():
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
        norm = normalize_mono_float32(samples)
        if norm.size == 0:
            return
        frame_rms = float(np.sqrt(np.mean(norm ** 2)))

        pcm_16k = float32_to_pcm16_16k_bytes(norm, int(src_sr))
        if not pcm_16k:
            return

        if frame_rms <= 1e-6 and not self._capture.in_speech:
            return

        self._rx_frame_count += 1

        now = time.monotonic()
        user_actively_speaking, active_thresh = self._capture.eval_rms_gate(frame_rms)

        if user_actively_speaking or self._capture.in_speech:
            denom = max(active_thresh * 3.0, 0.02)
            raw_level = max(0.0, min(1.0, (frame_rms - active_thresh * 0.6) / denom))
            if user_actively_speaking:
                self._user_speaking = True
                self._user_rms_level = max(raw_level, self._user_rms_level * 0.55 + raw_level * 0.45)
            else:
                self._user_rms_level *= 0.75
                if self._user_rms_level < 0.05:
                    self._user_speaking = False
                    self._user_rms_level = 0.0
        else:
            self._user_speaking = False
            self._user_rms_level = 0.0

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
            if not self._capture.in_speech:
                self._utterance_end_ts = None
                self._suppress_bot_audio = False
                self._capture.begin_turn(
                    now=now,
                    include_pre_roll=True,
                    clear_existing=not bool(self._capture.turn_audio_buf),
                )
                while not self._out_queue.empty():
                    try:
                        self._out_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
            self._capture.append_active(pcm_16k, now=now)
        elif self._capture.in_speech:
            flush_bytes = self._capture.handle_pause(
                pcm_16k=pcm_16k,
                frame_rms=frame_rms,
                active_thresh=active_thresh,
                now=now,
            )
            if not self._capture.in_speech:
                if self._utterance_end_ts is None:
                    self._utterance_end_ts = now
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
            self._capture.push_pre_roll(pcm_16k, frame_rms=frame_rms)

        chunk = self._capture.pop_send_chunk()
        if chunk:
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
        self._user_speaking = False
        self._user_rms_level = 0.0
        self._bot_turn_active = False
        self._bot_audio_playing_until = 0.0
        set_bot_playing_state(self._session_key, False)
        pending_scoring = [t for t in _SCORING_TASKS if not t.done()]
        for task in pending_scoring:
            task.cancel()
        if pending_scoring:
            await asyncio.gather(*pending_scoring, return_exceptions=True)
        async with self._conn_lock:
            await self._close_session_locked()
        await self._unregister_active_handler()
        await self._out_queue.put(None)
