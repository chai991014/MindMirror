import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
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
    KEY_LEASE_TTL_SEC,
    MAX_CONCURRENT_SESSIONS,
    MAX_SILENCE_NUDGES,
    MIN_VALID_TURN_SEC,
    SILENCE_NUDGE_SEC,
    STAGE_TRANSITION_CONFIGS,
)
from phase2.core.dialogue_engine import (
    LiveAudioEngine,
    build_turn_instruction,
)
from phase2.core.feature_extractor import get_feature_extractor
from phase2.core.personality_engine import get_personality_engine
from phase2.core.prompt import (
    TAT_STAGES,
    build_initial_session_instruction,
    build_session_goodbye_prompt,
    build_session_greeting_prompt,
    build_silence_nudge_prompt,
    build_stage_transition_cue,
)
from phase2.services.admin_manager import (
    get_key_voice_gender,
    get_user_status,
    voice_gender_to_live_name,
)
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    BOT_PLAYING_KEYS,
    BOT_PLAYING_UNTIL,
    append_turn_log,
    append_turn_scoring_log,
    clear_conversation_lease,
    derive_stage_state_from_turns,
    get_or_load_key_history,
    is_bot_audio_playing,
    next_turn_id,
    normalize_user_key,
    save_turn_audio_wav,
    save_turn_features_npz,
    set_bot_playing_state,
    set_user_status,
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

_SCORING_EXECUTOR = ThreadPoolExecutor(max_workers=5, thread_name_prefix="mindmirror_score")


def _dbg(tag: str, msg: str) -> None:
    print(f"[DBG_{tag}] t={time.monotonic():.2f} {msg}", flush=True)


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


def _has_scored_turn_sync(scores_path_str: str, target_turn_id: str) -> bool:
    scores_path = Path(scores_path_str)
    if not scores_path.exists():
        return False
    try:
        with scores_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and item.get("turn_id") == target_turn_id:
                    return True
    except OSError:
        return False
    return False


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


def _count_active_handlers_locked(
    exclude_instance_id: Optional[str] = None,
    exclude_session_key: Optional[str] = None,
) -> int:
    norm_exclude_key = (exclude_session_key or "").strip().lower()
    active_keys: set[str] = set()
    stale_ids: list[str] = []

    for inst_id, h in ACTIVE_HANDLERS.items():
        if h._closed:
            stale_ids.append(inst_id)
            continue
        if exclude_instance_id and inst_id == exclude_instance_id:
            continue
        h_key = (h._session_key or "").strip().lower()
        if norm_exclude_key and h_key == norm_exclude_key:
            continue
        active_keys.add(h_key or f"__inst:{inst_id}")

    for inst_id in stale_ids:
        ACTIVE_HANDLERS.pop(inst_id, None)

    return len(active_keys)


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


def schedule_close_handlers_for_key(
    session_key: str,
    keep_session_id: Optional[str] = None,
    reason: str = "preempted",
) -> int:
    norm_key = (session_key or "").strip().lower()
    keep_sid = (keep_session_id or "").strip()
    if not norm_key:
        return 0

    targets: list[LiveGeminiStreamHandler] = []
    for h in list(ACTIVE_HANDLERS.values()):
        if h._closed or h._shutting_down:
            continue
        if (h._session_key or "").strip().lower() != norm_key:
            continue
        if keep_sid and (h._client_session_id or "").strip() == keep_sid:
            continue
        targets.append(h)

    for h in targets:
        _dbg("PREEMPT", f"schedule_close key={norm_key} old_sid={h._client_session_id} keep_sid={keep_sid} reason={reason}")
        h.schedule_shutdown(reason=reason)
    return len(targets)


def to_24k_1xN_float32(pcm_int16: np.ndarray) -> np.ndarray:
    arr = normalize_mono_float32(pcm_int16)
    if arr.size == 0:
        return np.zeros((1, 0), dtype=np.float32)
    return arr.reshape(1, -1).astype(np.float32)


class LiveGeminiStreamHandler(AsyncStreamHandler):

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
        self._shutting_down = False
        self._shutdown_task: Optional[asyncio.Task] = None
        self._has_opened_once = False
        self._session_key = ""
        self._client_session_id = self._instance_id
        self._stage = TAT_STAGES[0]
        self._language = "en"
        self._voice_gender = "male"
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
        self._current_turn_is_stage_cue = False
        self._current_turn_is_goodbye = False
        self._capture = TurnAudioCapture()
        self._user_speaking: bool = False
        self._user_rms_level: float = 0.0
        self._last_scoring_result: Optional[dict] = None
        self._raw_turns: int = 0
        self._stage_turns: int = 0
        self._stage_audio_sec: float = 0.0
        self._stage_complete_pending: bool = False
        self._pending_transition_reason: Optional[str] = None
        self._pending_stage_cue: Optional[str] = None
        self._session_finished: bool = False
        self._goodbye_sent: bool = False
        self._goodbye_finalize_task: Optional[asyncio.Task] = None
        self._awaiting_goodbye_audio: bool = False
        self._goodbye_turn_completed: bool = False
        self._last_scored_turn_id: Optional[str] = None
        self._scoring_tasks: set[asyncio.Task] = set()

    def _tag(self) -> str:
        return f"inst={self._instance_id} key={self._session_key or '-'} sid={self._client_session_id}"

    def schedule_shutdown(self, reason: str) -> None:
        if self._closed or self._shutting_down:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        if self._shutdown_task is None or self._shutdown_task.done():
            _dbg("SHUTDOWN", f"schedule reason={reason} {self._tag()}")
            if loop.is_running():
                loop.call_soon_threadsafe(self._spawn_shutdown_on_loop, loop, reason)

    def _spawn_shutdown_on_loop(self, loop: asyncio.AbstractEventLoop, reason: str) -> None:
        if self._closed or self._shutting_down:
            return
        if self._shutdown_task is None or self._shutdown_task.done():
            self._shutdown_task = loop.create_task(self.shutdown(reason=reason))

    def copy(self) -> "LiveGeminiStreamHandler":
        child = LiveGeminiStreamHandler(
            engine=self._engine,
            expected_layout=self.expected_layout,
            output_sample_rate=self.output_sample_rate,
        )
        _dbg("COPY", f"parent={self._instance_id} -> child={child._instance_id}")
        return child

    def get_user_voice_state(self) -> tuple[bool, float]:
        if not self._capture.in_speech:
            return False, 0.0
        return bool(self._user_speaking), float(self._user_rms_level)

    def get_draft_transcript(self) -> tuple[str, str, bool]:
        user_draft = "".join(self._user_buf)
        bot_draft = "".join(self._bot_buf)
        return user_draft, bot_draft, bool(self._awaiting_initial_greeting)

    async def _register_active_handler(self) -> None:
        _dbg("REG", f"wait_lock {self._tag()} locked={ACTIVE_HANDLERS_LOCK.locked()}")
        async with ACTIVE_HANDLERS_LOCK:
            existing = ACTIVE_HANDLERS.get(self._instance_id)
            active_count = _count_active_handlers_locked(
                exclude_instance_id=self._instance_id,
                exclude_session_key=self._session_key or None,
            )
            if existing is None and active_count >= MAX_CONCURRENT_SESSIONS:
                print(
                    f"[LIVE_STREAM] Warning: active sessions ({active_count}) reached cap ({MAX_CONCURRENT_SESSIONS})",
                    flush=True,
                )
            ACTIVE_HANDLERS[self._instance_id] = self
            _dbg("REG", f"done {self._tag()} total_handlers={len(ACTIVE_HANDLERS)} active_other={active_count}")

    async def _unregister_active_handler(self) -> None:
        _dbg("UNREG", f"wait_lock {self._tag()} locked={ACTIVE_HANDLERS_LOCK.locked()}")
        async with ACTIVE_HANDLERS_LOCK:
            existed = ACTIVE_HANDLERS.pop(self._instance_id, None) is not None
            _dbg("UNREG", f"done {self._tag()} existed={existed} total_handlers={len(ACTIVE_HANDLERS)}")

    async def _close_session_locked(self) -> None:
        current_task = asyncio.current_task()
        _dbg("CLOSE_SESS", f"enter {self._tag()} has_cm={self._session_cm is not None} has_sess={self._session is not None}")
        for name, task in (
            ("goodbye_finalize", self._goodbye_finalize_task),
            ("nudge", self._nudge_task),
            ("recv", self._recv_task),
        ):
            if task is not None and task is not current_task and not task.done():
                _dbg("CLOSE_SESS", f"cancel_task {name} {self._tag()}")
                task.cancel()
                t0 = time.monotonic()
                try:
                    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2.0)
                except asyncio.TimeoutError:
                    _dbg("CLOSE_SESS", f"gather_timeout {name} {self._tag()}")
                _dbg("CLOSE_SESS", f"gathered_task {name} {self._tag()} elapsed={time.monotonic()-t0:.2f}s")
        self._goodbye_finalize_task = None
        self._awaiting_goodbye_audio = False
        self._goodbye_turn_completed = False
        self._current_turn_is_stage_cue = False
        self._current_turn_is_goodbye = False
        self._nudge_task = None
        self._recv_task = None

        if self._session_cm is not None:
            t0 = time.monotonic()
            _dbg("CLOSE_SESS", f"aexit_begin {self._tag()}")
            try:
                await asyncio.wait_for(
                    self._session_cm.__aexit__(None, None, None),
                    timeout=3.0,
                )
                _dbg("CLOSE_SESS", f"aexit_ok {self._tag()} elapsed={time.monotonic()-t0:.2f}s")
            except Exception as exc:
                _dbg("CLOSE_SESS", f"aexit_err {self._tag()} elapsed={time.monotonic()-t0:.2f}s err={exc!r}")
            self._session_cm = None
        self._session = None

    async def _send_system_prompt(self, text: str, log_tag: str, turn_complete: bool = True) -> bool:
        if self._closed or self._session is None or not text:
            return False
        try:
            self._suppress_bot_audio = False
            touch_key_lease(self._session_key, self._client_session_id)
            await self._session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=text)],
                ),
                turn_complete=turn_complete,
            )
            print(
                f"[{log_tag}] sent turn_complete={turn_complete} "
                f"key={self._session_key} sid={self._client_session_id}",
                flush=True,
            )
            return True
        except ConnectionClosed as exc:
            print(f"[{log_tag}] send closed: {exc}", flush=True)
            self._session = None
            return False
        except Exception as exc:
            print(f"[{log_tag}] send error: {exc}", flush=True)
            return False

    async def _send_pending_stage_cue(self) -> bool:
        if not self._pending_stage_cue:
            return False
        if self._bot_turn_active:
            return False
        ok = await self._send_system_prompt(self._pending_stage_cue, "STAGE_CUE", turn_complete=False)
        if ok:
            self._pending_stage_cue = None
            self._current_turn_is_stage_cue = False
        return ok

    async def _finalize_goodbye_after_playback(self) -> None:
        try:
            deadline = time.monotonic() + 30.0
            saw_goodbye_audio = False
            while not self._closed and time.monotonic() < deadline:
                now_ts = time.monotonic()
                if not self._awaiting_goodbye_audio:
                    saw_goodbye_audio = True
                queue_busy = not self._out_queue.empty()
                playing = is_bot_audio_playing(self._session_key, now_ts) or self._bot_turn_active
                goodbye_done = self._goodbye_turn_completed and (not self._awaiting_goodbye_audio)
                if goodbye_done and (not queue_busy) and (not playing):
                    await asyncio.sleep(1.2)
                    if self._out_queue.empty() and not (
                        is_bot_audio_playing(self._session_key) or self._bot_turn_active
                    ):
                        break
                await asyncio.sleep(0.2)

            if self._closed:
                return

            if not saw_goodbye_audio and self._goodbye_turn_completed:
                print(
                    f"[SESSION_COMPLETE] warning: goodbye completed without observed audio "
                    f"key={self._session_key} sid={self._client_session_id}",
                    flush=True,
                )

            target_turn_id = self._last_scored_turn_id
            if target_turn_id and self._session_key:
                scores_path = str(user_log_path(self._session_key, "scores.jsonl"))
                score_deadline = time.monotonic() + 15.0
                while not self._closed and time.monotonic() < score_deadline:
                    found = await asyncio.to_thread(
                        _has_scored_turn_sync,
                        scores_path,
                        target_turn_id,
                    )
                    if found:
                        break
                    await asyncio.sleep(0.3)

            if self._session_key:
                set_user_status(self._session_key, "completed")
                clear_conversation_lease(self._session_key, self._client_session_id)
            print(
                f"[SESSION_COMPLETE] key={self._session_key} sid={self._client_session_id}",
                flush=True,
            )
        except asyncio.CancelledError:
            return

    async def _ensure_session(self, allow_reopen_without_lease: bool = False) -> None:
        if self._closed or self._shutting_down:
            _dbg("ENSURE", f"skip_closed {self._tag()}")
            return
        t_lock = time.monotonic()
        _dbg("ENSURE", f"wait_conn_lock {self._tag()} locked={self._conn_lock.locked()}")
        async with self._conn_lock:
            _dbg("ENSURE", f"got_conn_lock {self._tag()} wait={time.monotonic()-t_lock:.2f}s")
            if (
                self._closed
                or self._shutting_down
                or (
                    self._session is not None
                    and self._recv_task is not None
                    and not self._recv_task.done()
                )
            ):
                _dbg("ENSURE", f"already_ready_or_closed {self._tag()}")
                return

            await self._close_session_locked()

            if not self.latest_args:
                _dbg("ENSURE", f"wait_for_args {self._tag()}")
                try:
                    await asyncio.wait_for(self.wait_for_args(), timeout=3.0)
                except asyncio.TimeoutError:
                    _dbg("ENSURE", f"wait_for_args_timeout {self._tag()}")

            args = list(self.latest_args or [])

            self._stage = TAT_STAGES[0]
            self._client_session_id = self._instance_id

            if len(args) >= 4 and args[0] == "__webrtc_value__":
                self._language = str(args[2] or "en")
                self._session_key = normalize_user_key(str(args[3] or ""))
                if len(args) >= 5 and args[4]:
                    self._client_session_id = str(args[4]).strip()
                if len(args) >= 6 and args[5]:
                    self._voice_gender = str(args[5]).strip()
            elif len(args) >= 3:
                self._language = str(args[1] or "en")
                self._session_key = normalize_user_key(str(args[2] or ""))
                if len(args) >= 4 and args[3]:
                    self._client_session_id = str(args[3]).strip()
                if len(args) >= 5 and args[4]:
                    self._voice_gender = str(args[4]).strip()
            elif len(args) == 2:
                self._language = str(args[1] or "en")
            elif len(args) == 1:
                self._language = str(args[0] or "en")

            _dbg("ENSURE", f"parsed_args {self._tag()} lang={self._language} voice={self._voice_gender} argc={len(args)}")

            if self._has_opened_once and not allow_reopen_without_lease and self._session_key:
                lease_info = ACTIVE_KEY_LEASES.get(self._session_key)
                if not isinstance(lease_info, dict) or lease_info.get("session_id") != self._client_session_id:
                    _dbg("ENSURE", f"block_reopen_no_lease {self._tag()} lease={lease_info}")
                    self.schedule_shutdown("reopen_without_lease")
                    return

            await self._register_active_handler()
            touch_key_lease(self._session_key, self._client_session_id)

            if self._session_key and get_user_status(self._session_key) == "completed":
                self._session_finished = True
                self._goodbye_sent = True
                clear_conversation_lease(self._session_key, self._client_session_id)
                print(
                    f"[LIVE_STREAM] Skip reopen; already completed key={self._session_key} sid={self._client_session_id}",
                    flush=True,
                )
                return

            state = derive_stage_state_from_turns(self._session_key)
            self._stage = state["stage"]
            self._raw_turns = state["raw_turns"]
            self._stage_turns = state["stage_turns"]
            self._stage_audio_sec = state["stage_audio_sec"]
            self._stage_complete_pending = state["stage_complete"]
            self._session_finished = state["session_finished"]
            pending_next_stage = state["pending_next_stage"]
            self._pending_transition_reason = state.get("pending_transition_reason")
            self._pending_stage_cue = None
            self._goodbye_sent = False
            self._awaiting_goodbye_audio = False
            self._goodbye_turn_completed = False

            base_instruction = build_initial_session_instruction(self._language)
            prior_turns = get_or_load_key_history(self._session_key)
            instruction = build_turn_instruction(
                base_instruction=base_instruction,
                history_turns=prior_turns,
            )

            voice_gender = (
                getattr(self, "_voice_gender", None)
                or get_key_voice_gender(self._session_key, default="male")
            )
            voice_name = voice_gender_to_live_name(voice_gender)

            self._loop = asyncio.get_running_loop()
            self._last_activity_ts = time.monotonic()
            self._pending_nudge_attempt = None
            self._capture.reset_for_new_session()
            self._session_cm = self._engine.connect(
                system_instruction=instruction,
                voice_name=voice_name,
            )
            t_conn = time.monotonic()
            _dbg("ENSURE", f"aenter_begin {self._tag()} voice={voice_name}")
            self._session = await self._session_cm.__aenter__()
            self._has_opened_once = True
            _dbg("ENSURE", f"aenter_ok {self._tag()} elapsed={time.monotonic()-t_conn:.2f}s")
            self._recv_task = asyncio.create_task(self._receive_loop())
            self._nudge_task = asyncio.create_task(self._silence_nudge_loop())
            print(
                f"[LIVE_STREAM] Session opened key={self._session_key} sid={self._client_session_id} lang={self._language!r} prior_turns={len(prior_turns)}",
                flush=True,
            )

            if self._session_finished and not self._goodbye_sent:
                self._did_initial_greeting = True
                self._awaiting_initial_greeting = False
                self._user_speaking = False
                self._user_rms_level = 0.0
                self._capture.reset_for_new_session()
                if self._session is not None:
                    try:
                        await self._session.send_realtime_input(audio_stream_end=True)
                    except Exception:
                        pass
                goodbye_prompt = build_session_goodbye_prompt(self._language)
                self._awaiting_goodbye_audio = True
                self._goodbye_turn_completed = False
                ok = await self._send_system_prompt(goodbye_prompt, "SESSION_GOODBYE")
                if ok:
                    self._goodbye_sent = True
                    if self._goodbye_finalize_task is None or self._goodbye_finalize_task.done():
                        self._goodbye_finalize_task = asyncio.create_task(
                            self._finalize_goodbye_after_playback()
                        )
                else:
                    self._awaiting_goodbye_audio = False
            elif not self._did_initial_greeting:
                self._did_initial_greeting = True
                self._awaiting_initial_greeting = True
                self._suppress_bot_audio = False
                greeting_prompt = build_session_greeting_prompt(
                    language=self._language,
                    is_returning=bool(prior_turns),
                    current_stage=self._stage,
                    pending_transition_stage=pending_next_stage,
                )
                _dbg("ENSURE", f"send_greeting_begin {self._tag()}")
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=greeting_prompt)],
                    ),
                    turn_complete=True,
                )
                _dbg("ENSURE", f"send_greeting_ok {self._tag()}")

    async def start_up(self) -> None:
        self._loop = asyncio.get_running_loop()
        _dbg("STARTUP", f"enter {self._tag()}")
        try:
            await asyncio.wait_for(self.wait_for_args(), timeout=5.0)
        except asyncio.TimeoutError:
            _dbg("STARTUP", f"wait_for_args_timeout {self._tag()}")
        await self._ensure_session(allow_reopen_without_lease=True)
        _dbg("STARTUP", f"exit {self._tag()}")

    async def _score_turn_background(
        self,
        turn_id: str,
        audio_source: Optional[str | bytes],
        transcript: str,
    ) -> None:
        if self._closed:
            return
        task = asyncio.current_task()
        if task is not None:
            self._scoring_tasks.add(task)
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
        except asyncio.CancelledError:
            return
        except Exception as exc:
            print(
                f"[SCORING_BG] turn_id={turn_id} key={self._session_key} error={exc}",
                flush=True,
            )
        finally:
            if task is not None:
                self._scoring_tasks.discard(task)

    async def _receive_loop(self) -> None:
        _dbg("RECV", f"start {self._tag()}")
        try:
            while not self._closed and self._session is not None:
                try:
                    async for response in self._session.receive():
                        if self._closed:
                            _dbg("RECV", f"exit_closed {self._tag()}")
                            return
                        server_content = getattr(response, "server_content", None)
                        if not server_content:
                            continue

                        in_tx = getattr(server_content, "input_transcription", None)
                        if in_tx and getattr(in_tx, "text", None) and not (self._goodbye_sent or self._session_finished):
                            self._user_buf.append(in_tx.text)

                        out_tx = getattr(server_content, "output_transcription", None)
                        if out_tx and getattr(out_tx, "text", None):
                            self._bot_buf.append(out_tx.text)

                        if getattr(server_content, "interrupted", False):
                            if self._goodbye_sent:
                                continue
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
                                    if self._suppress_bot_audio and not self._goodbye_sent:
                                        continue
                                    clean = sanitize_pcm16_bytes(inline_data.data)
                                    if clean:
                                        if self._utterance_end_ts is not None:
                                            self._utterance_end_ts = None
                                        self._bot_turn_active = True
                                        if self._goodbye_sent:
                                            self._awaiting_goodbye_audio = False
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
                            if self._goodbye_sent and not self._awaiting_goodbye_audio:
                                self._goodbye_turn_completed = True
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

                            is_stage_cue = self._current_turn_is_stage_cue
                            self._current_turn_is_stage_cue = False

                            is_goodbye = self._current_turn_is_goodbye
                            self._current_turn_is_goodbye = False

                            turn_pcm_bytes = self._capture.take_turn_pcm_and_reset()

                            if is_greeting:
                                turn_type = "greeting"
                            elif is_nudge:
                                turn_type = "silence_nudge"
                            elif is_stage_cue and not u_text and not turn_pcm_bytes:
                                turn_type = "stage_cue"
                            elif self._goodbye_sent or self._session_finished:
                                turn_type = "goodbye"
                            elif not u_text and not turn_pcm_bytes:
                                turn_type = "silence_nudge"
                            else:
                                turn_type = "user_turn"

                            print(
                                f"[LIVE_EVENT] turn_complete | key={self._session_key} | type={turn_type} | "
                                f"you={u_text!r} | bot={b_text!r}",
                                flush=True,
                            )
                            if (
                                not self._session_finished
                                and not self._goodbye_sent
                                and turn_type in ("greeting", "user_turn", "stage_cue")
                            ):
                                self._capture.start_thinking_capture()
                            cue_send_failed = False
                            should_send_stage_cue = False
                            should_send_goodbye = False

                            if u_text or b_text or turn_pcm_bytes:
                                turn_id = next_turn_id(self._session_key)
                                audio_path = None
                                audio_dur = None
                                audio_flag = None
                                logged_stage = self._stage
                                transition_reason: Optional[str] = None
                                stage_complete_flag = False
                                just_finished_final_stage = False

                                if self._stage_complete_pending and turn_type == "user_turn" and not self._session_finished:
                                    stage_idx = TAT_STAGES.index(self._stage) if self._stage in TAT_STAGES else 0
                                    transition_reason = self._pending_transition_reason
                                    if stage_idx + 1 < len(TAT_STAGES):
                                        self._stage = TAT_STAGES[stage_idx + 1]
                                        logged_stage = self._stage
                                        should_send_stage_cue = True
                                    else:
                                        self._session_finished = True
                                        logged_stage = self._stage
                                        self._pending_stage_cue = None
                                        just_finished_final_stage = True
                                        should_send_goodbye = True
                                    self._raw_turns = 0
                                    self._stage_turns = 0
                                    self._stage_audio_sec = 0.0
                                    self._stage_complete_pending = False
                                    self._pending_transition_reason = None

                                if turn_type == "user_turn":
                                    audio_path, audio_dur, audio_flag = await asyncio.to_thread(
                                        save_turn_audio_wav,
                                        self._session_key,
                                        turn_id,
                                        turn_pcm_bytes,
                                        16000,
                                        self._capture.hold_sec,
                                    )
                                    dur_sec = float(audio_dur or 0.0)
                                    self._raw_turns += 1
                                    self._stage_audio_sec += dur_sec
                                    if dur_sec >= MIN_VALID_TURN_SEC:
                                        self._stage_turns += 1

                                    cfg = STAGE_TRANSITION_CONFIGS.get(self._stage)
                                    if cfg and (not self._session_finished) and (not self._stage_complete_pending):
                                        hit_target = (
                                            self._stage_turns >= int(cfg["min_turns"])
                                            and self._stage_audio_sec >= float(cfg["target_audio_sec"])
                                        )
                                        hit_soft_cap = (
                                            self._stage_turns >= int(cfg["max_turns"])
                                            and self._stage_audio_sec >= float(cfg["min_audio_sec"])
                                        )
                                        if hit_target or hit_soft_cap:
                                            reason = "audio_target" if hit_target else "soft_cap"
                                            self._stage_complete_pending = True
                                            self._pending_transition_reason = reason
                                            transition_reason = reason
                                            stage_complete_flag = True
                                            stage_idx = TAT_STAGES.index(self._stage) if self._stage in TAT_STAGES else 0
                                            if stage_idx + 1 < len(TAT_STAGES):
                                                next_stage = TAT_STAGES[stage_idx + 1]
                                                self._pending_stage_cue = build_stage_transition_cue(next_stage, self._language)
                                            else:
                                                self._pending_stage_cue = None

                                    if u_text:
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
                                        self._last_scored_turn_id = turn_id
                                        self._scoring_tasks.add(task)
                                        task.add_done_callback(self._scoring_tasks.discard)

                                if stage_complete_flag:
                                    logged_reason = transition_reason
                                else:
                                    logged_reason = None

                                append_turn_log(
                                    session_key=self._session_key,
                                    session_id=self._client_session_id,
                                    stage=logged_stage,
                                    language=self._language,
                                    user_text=u_text,
                                    bot_text=b_text,
                                    turn_id=turn_id,
                                    turn_type=turn_type,
                                    audio_path=audio_path,
                                    audio_duration_sec=audio_dur,
                                    audio_quality_flag=audio_flag,
                                    raw_turns=self._raw_turns,
                                    stage_turns=self._stage_turns,
                                    stage_audio_sec=round(self._stage_audio_sec, 3),
                                    transition_reason=logged_reason,
                                    stage_complete=stage_complete_flag,
                                )

                                cue_attempted = False
                                if should_send_goodbye and not self._goodbye_sent:
                                    cue_attempted = True
                                    self._user_speaking = False
                                    self._user_rms_level = 0.0
                                    self._capture.reset_for_new_session()
                                    if self._session is not None:
                                        try:
                                            await self._session.send_realtime_input(audio_stream_end=True)
                                        except Exception:
                                            pass
                                    goodbye_prompt = build_session_goodbye_prompt(self._language)
                                    self._awaiting_goodbye_audio = True
                                    self._goodbye_turn_completed = False
                                    ok = await self._send_system_prompt(goodbye_prompt, "SESSION_GOODBYE")
                                    cue_send_failed = not ok
                                    if ok:
                                        self._goodbye_sent = True
                                        self._current_turn_is_goodbye = True
                                        if self._goodbye_finalize_task is None or self._goodbye_finalize_task.done():
                                            self._goodbye_finalize_task = asyncio.create_task(
                                                self._finalize_goodbye_after_playback()
                                            )
                                    else:
                                        self._awaiting_goodbye_audio = False
                                elif should_send_stage_cue and self._pending_stage_cue:
                                    cue_attempted = True
                                    ok = await self._send_pending_stage_cue()
                                    cue_send_failed = not ok

                                print(
                                    f"[STAGE_DBG] logged key={self._session_key} turn_id={turn_id} "
                                    f"type={turn_type} stage={logged_stage!r} complete={stage_complete_flag} "
                                    f"finished={self._session_finished or just_finished_final_stage} "
                                    f"reason={logged_reason!r} cue_pending={bool(self._pending_stage_cue)} "
                                    f"cue_attempted={cue_attempted} cue_failed={cue_send_failed}",
                                    flush=True,
                                )
                            self._user_buf.clear()
                            self._bot_buf.clear()

                        if (
                            self._pending_nudge_attempt is not None
                            and not self._closed
                            and not self._session_finished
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
                            self._capture.discard_thinking()
                            self._capture.clear_turn()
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
            print(f"[LIVE_STREAM] receive loop cancelled {self._tag()}", flush=True)
            print(f"[LIVE_STREAM] recv_exc leases={list(ACTIVE_KEY_LEASES.keys())} {self._tag()}", flush=True)
            self._session = None
        except ConnectionClosed as exc:
            print(f"[LIVE_STREAM] receive loop closed: {exc} {self._tag()}", flush=True)
            print(f"[LIVE_STREAM] recv_exc leases={list(ACTIVE_KEY_LEASES.keys())} {self._tag()}", flush=True)
            self._session = None
        except Exception as exc:
            print(f"[LIVE_STREAM] receive loop error: {exc!r} {self._tag()}", flush=True)
            print(f"[LIVE_STREAM] recv_exc leases={list(ACTIVE_KEY_LEASES.keys())} {self._tag()}", flush=True)
            self._session = None

    async def _silence_nudge_loop(self) -> None:
        _dbg("NUDGE", f"start {self._tag()}")
        mismatch_ticks = 0
        try:
            while not self._closed and not self._shutting_down and self._session is not None:
                await asyncio.sleep(1.0)
                if self._closed or self._shutting_down or self._session_finished or self._session is None:
                    _dbg("NUDGE", f"stop_state {self._tag()} closed={self._closed} fin={self._session_finished} sess={self._session is not None}")
                    return
                now_ts = time.monotonic()
                lease_info = ACTIVE_KEY_LEASES.get(self._session_key)
                if not isinstance(lease_info, dict) or lease_info.get("session_id") != self._client_session_id:
                    mismatch_ticks += 1
                    _dbg("NUDGE", f"lease_mismatch ticks={mismatch_ticks} {self._tag()} lease={lease_info}")
                    if mismatch_ticks >= 2:
                        _dbg("NUDGE", f"skip_shutdown_on_mismatch {self._tag()}")
                        return
                    continue
                mismatch_ticks = 0

                if is_bot_audio_playing(self._session_key, now_ts):
                    self._last_activity_ts = now_ts
                    continue
                if self._capture.in_speech or self._bot_turn_active or not self._out_queue.empty():
                    continue

                last_ref = max(float(lease_info.get("last_seen", now_ts)), float(self._last_activity_ts))
                silent_for = now_ts - last_ref

                if self._silence_nudges_sent >= MAX_SILENCE_NUDGES:
                    if silent_for >= KEY_LEASE_TTL_SEC:
                        print(
                            f"[SILENCE_RECYCLE] closing idle session silent_for={silent_for:.1f}s "
                            f"key={self._session_key} sid={self._client_session_id}",
                            flush=True,
                        )
                        clear_conversation_lease(self._session_key, self._client_session_id)
                        _dbg(
                            "RECYCLE",
                            f"no_shutdown_done {self._tag()} recv_done={self._recv_task.done() if self._recv_task else None} "
                            f"sess_none={self._session is None} out_q={self._out_queue.qsize()} leases={list(ACTIVE_KEY_LEASES.keys())}",
                        )
                        return
                    continue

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
                        self._capture.discard_thinking()
                        self._capture.clear_turn()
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
            _dbg("NUDGE", f"cancelled {self._tag()}")
            return

    async def receive(self, frame: tuple[int, np.ndarray]) -> None:
        if self._closed or self._shutting_down or self._session_finished or self._goodbye_sent or frame is None:
            self._user_speaking = False
            self._user_rms_level = 0.0
            return
        if self._session is None or self._recv_task is None or self._recv_task.done():
            if self._rx_frame_count % 25 == 0:
                _dbg(
                    "RX_STATE",
                    f"{self._tag()} closed={self._closed} shutting={self._shutting_down} "
                    f"sess_none={self._session is None} lease={ACTIVE_KEY_LEASES.get(self._session_key)}",
                )

            _dbg("RX", f"re_ensure {self._tag()} sess={self._session is not None} recv_done={self._recv_task.done() if self._recv_task else None}")
            await self._ensure_session(allow_reopen_without_lease=False)
        if self._closed or self._shutting_down or self._session is None:
            return

        lease_info = ACTIVE_KEY_LEASES.get(self._session_key)
        if isinstance(lease_info, dict):
            active_sid = str(lease_info.get("session_id") or "").strip()
            if active_sid and active_sid != self._client_session_id:
                if self._rx_frame_count % 50 == 0:
                    _dbg("RX", f"sid_mismatch_drop {self._tag()} active_sid={active_sid}")
                self._user_speaking = False
                self._user_rms_level = 0.0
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
            if not still_playing and self._capture.capturing_thinking:
                self._capture.append_thinking(pcm_16k)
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
            await asyncio.sleep(0.02)
            return (24000, np.zeros((1, 480), dtype=np.float32))
        try:
            item = await asyncio.wait_for(self._out_queue.get(), timeout=0.2)
        except asyncio.TimeoutError:
            return None
        if item is None:
            _dbg("EMIT", f"sentinel_none_before_return {self._tag()} closed={self._closed}")
            return (24000, np.zeros((1, 480), dtype=np.float32))
        _sr, arr = item
        dur = float(arr.shape[-1]) / float(_sr or 24000)
        until_ts = time.monotonic() + dur + 0.50
        self._bot_audio_playing_until = max(self._bot_audio_playing_until, until_ts)
        set_bot_playing_state(self._session_key, True, until_ts)
        touch_key_lease(self._session_key, self._client_session_id)
        return item

    async def shutdown(self, reason: str = "manual") -> None:
        if self._closed:
            return
        if self._shutting_down and self._shutdown_task is not None and self._shutdown_task is not asyncio.current_task():
            try:
                await asyncio.wait_for(self._shutdown_task, timeout=3.0)
            except Exception:
                pass
            return

        self._shutting_down = True
        _dbg("SHUTDOWN", f"enter reason={reason} {self._tag()} conn_locked={self._conn_lock.locked()}")
        self._closed = True
        self._user_speaking = False
        self._user_rms_level = 0.0
        self._bot_turn_active = False
        self._bot_audio_playing_until = 0.0
        set_bot_playing_state(self._session_key, False)

        current_task = asyncio.current_task()
        pending_scoring = [t for t in self._scoring_tasks if t is not current_task and not t.done()]
        for task in pending_scoring:
            task.cancel()
        if pending_scoring:
            try:
                await asyncio.wait_for(asyncio.gather(*pending_scoring, return_exceptions=True), timeout=2.0)
            except asyncio.TimeoutError:
                pass

        try:
            async with asyncio.timeout(3.0):
                async with self._conn_lock:
                    await self._close_session_locked()
        except Exception as exc:
            _dbg("SHUTDOWN", f"close_lock_err reason={reason} {self._tag()} err={exc!r}")
            self._session_cm = None
            self._session = None

        await self._unregister_active_handler()
        try:
            self._out_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        _dbg("SHUTDOWN", f"exit reason={reason} {self._tag()}")
