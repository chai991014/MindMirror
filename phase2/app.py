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
from prompt import (
    TAT_STAGES,
    build_initial_session_instruction,
    build_session_greeting_prompt,
    build_silence_nudge_prompt,
)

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

CSS_PATH = Path(__file__).resolve().parent / "assets" / "app.css"
CUSTOM_CSS = CSS_PATH.read_text(encoding="utf-8")

DEFAULT_USER_KEY = "user"
MAX_CONCURRENT_SESSIONS = 3

# Keyed by (normalized_user_key, session_id)
SESSION_HISTORIES: dict[tuple[str, str], list[dict]] = defaultdict(list)
ACTIVE_HANDLERS: dict[str, "LiveGeminiStreamHandler"] = {}
ACTIVE_HANDLERS_LOCK = asyncio.Lock()

KEY_LEASE_TTL_SEC = 60.0
SILENCE_NUDGE_SEC = 15.0
MAX_SILENCE_NUDGES = 3

# Keyed by normalized_user_key -> {"session_id": str, "last_seen": float}
ACTIVE_KEY_LEASES: dict[str, dict] = {}
BOT_PLAYING_UNTIL: dict[str, float] = {}
BOT_PLAYING_KEYS: set[str] = set()


def _normalize_user_key(raw_key: Optional[str]) -> str:
    cleaned = (raw_key or "").strip().lower()
    return cleaned or DEFAULT_USER_KEY

def _prune_expired_leases(now: Optional[float] = None) -> None:
    ts = now if now is not None else time.monotonic()
    expired = [
        k for k, info in ACTIVE_KEY_LEASES.items()
        if (ts - float(info.get("last_seen", 0.0))) > KEY_LEASE_TTL_SEC
    ]
    for k in expired:
        ACTIVE_KEY_LEASES.pop(k, None)


def _touch_key_lease(user_key: Optional[str], session_id: Optional[str] = None) -> None:
    key = (user_key or "").strip().lower()
    if not key:
        return
    now = time.monotonic()
    _prune_expired_leases(now)
    current = ACTIVE_KEY_LEASES.get(key)
    if current is not None:
        if session_id and current.get("session_id") not in (None, session_id):
            return
        current["last_seen"] = now


def _is_lease_valid(user_key: Optional[str], session_id: Optional[str]) -> bool:
    key = (user_key or "").strip().lower()
    sid = (session_id or "").strip()
    if not key or not sid:
        return False
    _prune_expired_leases()
    current = ACTIVE_KEY_LEASES.get(key)
    return current is not None and current.get("session_id") == sid


def _set_bot_playing_state(user_key: Optional[str], active: bool, until_ts: Optional[float] = None) -> None:
    key = (user_key or "").strip().lower()
    if not key:
        return
    if active:
        BOT_PLAYING_KEYS.add(key)
        if until_ts is not None:
            BOT_PLAYING_UNTIL[key] = max(BOT_PLAYING_UNTIL.get(key, 0.0), until_ts)
    else:
        BOT_PLAYING_KEYS.discard(key)
        BOT_PLAYING_UNTIL.pop(key, None)


def _is_bot_audio_playing(user_key: Optional[str], now: Optional[float] = None) -> bool:
    key = (user_key or "").strip().lower()
    if not key:
        return False
    ts = now if now is not None else time.monotonic()
    if key in BOT_PLAYING_KEYS:
        return True
    until = BOT_PLAYING_UNTIL.get(key, 0.0)
    if ts < until:
        return True
    BOT_PLAYING_UNTIL.pop(key, None)
    return False


def _remaining_lease_sec(user_key: Optional[str], session_id: Optional[str]) -> int:
    key = (user_key or "").strip().lower()
    sid = (session_id or "").strip()
    if not key or not sid:
        return 0
    current = ACTIVE_KEY_LEASES.get(key)
    if not current or current.get("session_id") != sid:
        return 0
    now = time.monotonic()
    playing = _is_bot_audio_playing(key, now)
    if playing:
        current["last_seen"] = now
    last_seen = float(current.get("last_seen", now))
    elapsed = now - last_seen
    raw_rem = KEY_LEASE_TTL_SEC - elapsed
    print(
        f"[LEASE_MATH] key={key} sid={sid} elapsed={elapsed:.2f}s raw_rem={raw_rem:.2f}s "
        f"bot_playing={playing}",
        flush=True,
    )
    return max(0, int(raw_rem))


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


def _load_history_from_disk(user_key: str) -> list[dict]:
    safe_key = _safe_log_filename_key(user_key)
    log_path = SESSION_LOG_DIR / f"{safe_key}.jsonl"
    if not log_path.exists():
        return []
    turns: list[dict] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and (item.get("user_text") or item.get("bot_text")):
                turns.append(
                    {
                        "stage": item.get("stage") or TAT_STAGES[0],
                        "session_id": item.get("session_id") or "",
                        "user_text": item.get("user_text") or "",
                        "bot_text": item.get("bot_text") or "",
                    }
                )
    return turns


def _get_or_load_key_history(user_key: str) -> list[dict]:
    key = _normalize_user_key(user_key)
    existing = [
        turn
        for (k, _sid), turns in SESSION_HISTORIES.items()
        if k == key
        for turn in turns
    ]
    if existing:
        return existing
    loaded = _load_history_from_disk(key)
    if loaded:
        SESSION_HISTORIES[(key, "disk_history")].extend(loaded)
    return loaded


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
        self._recent_rms: list[tuple[float, float]] = []
        self._noise_band: Optional[tuple[float, float]] = None
        self._osc_hold_sec: float = 0.75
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

            await self._register_active_handler()
            _touch_key_lease(self._session_key, self._client_session_id)

            base_instruction = build_initial_session_instruction(self._stage, self._language)
            prior_turns = _get_or_load_key_history(self._session_key)
            instruction = build_turn_instruction(
                base_instruction=base_instruction,
                history_turns=prior_turns,
            )

            self._loop = asyncio.get_running_loop()
            self._last_activity_ts = time.monotonic()
            self._pending_nudge_attempt = None
            self._session_cm = engine.connect(system_instruction=instruction)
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
                            self._bot_turn_active = False
                            self._bot_audio_playing_until = 0.0
                            _set_bot_playing_state(self._session_key, False)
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
                                        self._bot_turn_active = True
                                        pcm_arr = np.frombuffer(clean, dtype=np.int16)
                                        chunk_24k = _to_24k_1xN_float32(pcm_arr)
                                        chunk_dur = float(chunk_24k.shape[-1]) / 24000.0
                                        until_ts = time.monotonic() + chunk_dur + 0.50
                                        self._bot_audio_playing_until = max(self._bot_audio_playing_until, until_ts)
                                        _set_bot_playing_state(self._session_key, True, until_ts)
                                        _touch_key_lease(self._session_key, self._client_session_id)
                                        await self._out_queue.put((24000, chunk_24k))

                        if getattr(server_content, "turn_complete", False):
                            if self._utterance_end_ts is not None:
                                total_turn_lag = time.monotonic() - self._utterance_end_ts
                                print(f"[TIMING] turn_complete lag_after_pause={total_turn_lag:.2f}s", flush=True)
                                self._utterance_end_ts = None
                            self._bot_turn_active = False
                            self._suppress_bot_audio = False
                            done_ts = max(self._bot_audio_playing_until, time.monotonic() + 0.50)
                            self._bot_audio_playing_until = done_ts
                            BOT_PLAYING_UNTIL[self._session_key] = done_ts
                            BOT_PLAYING_KEYS.discard(self._session_key)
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

                        if (
                                self._pending_nudge_attempt is not None
                                and not self._closed
                                and self._session is not None
                                and not self._bot_turn_active
                        ):
                            attempt = self._pending_nudge_attempt
                            self._pending_nudge_attempt = None
                            self._suppress_bot_audio = False
                            _touch_key_lease(self._session_key, self._client_session_id)
                            nudge_prompt = build_silence_nudge_prompt(
                                language=self._language,
                                attempt=attempt,
                                max_attempts=MAX_SILENCE_NUDGES,
                            )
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
                if _is_bot_audio_playing(self._session_key, now_ts):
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
                    _touch_key_lease(self._session_key, self._client_session_id)
                    nudge_prompt = build_silence_nudge_prompt(
                        language=self._language,
                        attempt=attempt,
                        max_attempts=MAX_SILENCE_NUDGES,
                    )
                    print(
                        f"[NUDGE_DEBUG] firing attempt={attempt}/{MAX_SILENCE_NUDGES} "
                        f"silent_for={silent_for:.1f}s last_seen_reset=True key={self._session_key} sid={self._client_session_id}",
                        flush=True,
                    )
                    try:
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
        if self._rx_frame_count % 50 == 1:
            print(f"[MIC_RX] key={self._session_key} frames={self._rx_frame_count} sr={src_sr} rms={frame_rms:.4f}", flush=True)

        now = time.monotonic()
        self._recent_rms.append((now, frame_rms))
        self._recent_rms = [(t, r) for (t, r) in self._recent_rms if (now - t) <= 1.5]

        vals = np.array([r for (_t, r) in self._recent_rms], dtype=np.float32)
        max_speech_sec = 10.0

        is_repeating_pattern = False
        if vals.size >= 6:
            half = vals.size // 2
            h1, h2 = vals[:half], vals[half:]
            h1_low, h1_high = float(np.min(h1)), float(np.max(h1))
            h2_low, h2_high = float(np.min(h2)), float(np.max(h2))
            span = max(float(np.max(vals) - np.min(vals)), 1e-6)
            band_similar = (
                abs(h2_low - h1_low) <= max(0.004, 0.25 * span)
                and abs(h2_high - h1_high) <= max(0.004, 0.25 * span)
                and abs(float(np.mean(h2)) - float(np.mean(h1))) <= max(0.004, 0.20 * span)
            )
            centered = vals - float(np.mean(vals))
            sign_flips = int(np.sum(np.diff(np.signbit(centered)) != 0))
            is_repeating_pattern = band_similar and (sign_flips >= 3)

        recent_span = float(np.max(vals) - np.min(vals)) if vals.size >= 3 else 0.0
        is_narrow_or_flat = (vals.size >= 4) and (recent_span <= 0.06)

        centered = vals - float(np.mean(vals)) if vals.size >= 4 else np.array([], dtype=np.float32)
        sign_flips = int(np.sum(np.diff(np.signbit(centered)) != 0)) if centered.size >= 2 else 0
        is_oscillating_noise = (vals.size >= 6) and (sign_flips >= 4) and (recent_span <= 0.08)

        is_ambient_or_silence = (frame_rms < 0.01) or is_narrow_or_flat or is_oscillating_noise

        if is_ambient_or_silence:
            if self._noise_band is None and vals.size >= 4:
                pad = max(0.015, 0.40 * recent_span)
                self._noise_band = (float(np.min(vals)) - pad, float(np.max(vals)) + pad)
        elif self._noise_band is not None:
            low_b, high_b = self._noise_band
            if frame_rms < low_b or frame_rms > high_b:
                self._noise_band = None

        user_actively_speaking = (frame_rms >= 0.01) and (not is_ambient_or_silence)
        still_playing = (
                self._bot_turn_active
                or (not self._out_queue.empty())
                or (now < self._bot_audio_playing_until)
        )
        if still_playing:
            _set_bot_playing_state(self._session_key, True, max(self._bot_audio_playing_until, now + 0.25))
            _touch_key_lease(self._session_key, self._client_session_id)
        else:
            BOT_PLAYING_KEYS.discard(self._session_key)

        if user_actively_speaking:
            if (not still_playing) and 0 < self._silence_nudges_sent < MAX_SILENCE_NUDGES:
                print(
                    f"[NUDGE_DEBUG] reset nudges (was {self._silence_nudges_sent}) "
                    f"key={self._session_key} sid={self._client_session_id}",
                    flush=True,
                )
                self._silence_nudges_sent = 0
            self._pending_nudge_attempt = None
            self._last_activity_ts = now
            _touch_key_lease(self._session_key, self._client_session_id)
            if self._rx_frame_count % 25 == 0 or not self._in_speech:
                rem_after_touch = _remaining_lease_sec(self._session_key, self._client_session_id)
                print(
                    f"[VAD_SPEAK] key={self._session_key} sid={self._client_session_id} "
                    f"rms={frame_rms:.4f} span={recent_span:.4f} flips={sign_flips} "
                    f"band={self._noise_band} lease_refreshed_rem={rem_after_touch}s",
                    flush=True,
                )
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
                print(
                    f"[TIMING] speech_started at={now:.3f} rms={frame_rms:.4f} band={self._noise_band}",
                    flush=True,
                )
            self._last_speech_ts = now
            self._pcm_send_buf.extend(pcm_16k)
        elif self._in_speech:
            self._pcm_send_buf.extend(pcm_16k)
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
                    reason = "max_duration" if exceeded_max else "noise_settled"
                    print(
                        f"[TIMING] speech_ended ({reason}) at={now:.3f} rms={frame_rms:.4f}",
                        flush=True,
                    )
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
            if self._rx_frame_count % 50 == 0:
                cur_rem = _remaining_lease_sec(self._session_key, self._client_session_id)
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
        _set_bot_playing_state(self._session_key, True, until_ts)
        _touch_key_lease(self._session_key, self._client_session_id)
        return item

    async def shutdown(self) -> None:
        self._closed = True
        self._bot_turn_active = False
        self._bot_audio_playing_until = 0.0
        _set_bot_playing_state(self._session_key, False)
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
        print("[EXPIRY_SYNC] skipped: empty session_id", flush=True)
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    key = _normalize_user_key(locked_key)
    lease_info = ACTIVE_KEY_LEASES.get(key)
    if not isinstance(lease_info, dict) or lease_info.get("session_id") != sid:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    rem = _remaining_lease_sec(key, sid)
    valid = _is_lease_valid(key, sid)
    print(
        f"[EXPIRY_SYNC] key={key} sid={sid} lease_sid={lease_info.get('session_id') if lease_info else None} "
        f"rem={rem}s valid={valid}",
        flush=True,
    )
    if rem <= 0 or not valid:
        current_lease = ACTIVE_KEY_LEASES.get(key)
        taken_over = isinstance(current_lease, dict) and current_lease.get("session_id") not in (None, sid)
        if not taken_over:
            ACTIVE_KEY_LEASES.pop(key, None)
        reason_text = (
            f"Session `{sid}` for key **`{key}`** was claimed on another device."
            if taken_over
            else f"Session `{sid}` for key **`{key}`** expired due to inactivity."
        )
        print(
            f"[EXPIRY_TRIGGER] key={key} sid={sid} taken_over={taken_over} -> showing expired_panel",
            flush=True,
        )
        return (
            gr.skip(),
            prev_count,
            f"Session {sid} for key '{key}' is no longer active.",
            gr.update(visible=False),
            gr.update(visible=True),
            reason_text,
            "0s (Expired)",
        )

    now_ts = time.monotonic()
    playing_now = _is_bot_audio_playing(key, now_ts)

    countdown_text = f"{rem}s (Playing)" if playing_now else f"{rem}s"
    history = _get_or_load_key_history(key)
    ui_empty = not current_messages
    if len(history) == prev_count and not ui_empty:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), countdown_text

    messages = _format_messages(key, history)
    return (
        messages,
        len(history),
        f"User '{key}' · Session {sid} · Completed turns: {len(history)}",
        gr.update(visible=True),
        gr.update(visible=False),
        gr.skip(),
        countdown_text,
    )


def _new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def _initialize_session(choice: str, raw_user_key: str):
    selected_lang = "zh" if choice == "zh" else "en"
    selected_key = _normalize_user_key(raw_user_key)

    now = time.monotonic()
    _prune_expired_leases(now)
    existing = ACTIVE_KEY_LEASES.get(selected_key)
    if existing:
        existing_sid = existing.get("session_id", "active")
        err_msg = f"Error: Key '{selected_key}' is already in use on another device (Session {existing_sid})."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            err_msg,
            gr.skip(),
        )

    sid = _new_session_id()
    ACTIVE_KEY_LEASES[selected_key] = {"session_id": sid, "last_seen": now}
    history = _get_or_load_key_history(selected_key)
    messages = _format_messages(selected_key, history)

    return (
        gr.update(value=selected_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        messages,
        0,
        sid,
        f"Initialized as '{selected_key}' ({selected_lang}) · Session {sid} · Prior turns: {len(history)}.",
        "",
        f"{int(KEY_LEASE_TTL_SEC)}s",
    )


def build_ui() -> gr.Blocks:
    handler = LiveGeminiStreamHandler()

    with gr.Blocks(title="MindMirror", css=CUSTOM_CSS) as demo:
        gr.Markdown("### MindMirror")

        rendered_count_state = gr.State(0)
        session_id_state = gr.State(_new_session_id())
        en_state = gr.State("en")
        zh_state = gr.State("zh")

        with gr.Group(visible=True) as init_panel:
            gr.Markdown("#### Initialize Session")
            gr.Markdown("Enter your key code and choose language")

            user_key_box = gr.Textbox(
                label="Key",
                placeholder="Enter key code",
                interactive=True,
            )

            with gr.Row():
                pick_en_btn = gr.Button("Start with English (en)", variant="primary")
                pick_zh_btn = gr.Button("Start with 中文 (zh)", variant="secondary")

            init_error_box = gr.Textbox(
                label="Session Notice",
                value="",
                interactive=False,
                visible=True,
            )

        with gr.Group(visible=False) as expired_panel:
            gr.Markdown("#### Session Expired")
            expired_msg_box = gr.Markdown("Your session expired due to inactivity or was taken over on another device.")
            rejoin_btn = gr.Button("Return to Start Screen", variant="primary")

        with gr.Column(visible=False) as main_ui:
            with gr.Row(visible=True):
                lang_dd = gr.Dropdown(
                    choices=["en", "zh"],
                    value="en",
                    label="Language",
                    interactive=False,
                )
                locked_key_box = gr.Textbox(
                    label="Key",
                    value=DEFAULT_USER_KEY,
                    interactive=False,
                )
                expiry_countdown_box = gr.Textbox(
                    label="Session Expiry Countdown",
                    value="--",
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
            expired_panel,
            chatbot,
            rendered_count_state,
            session_id_state,
            status_box,
            init_error_box,
            expiry_countdown_box,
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

        def _return_to_start(locked_key: Optional[str], sid: Optional[str]):
            key = _normalize_user_key(locked_key)
            clean_sid = str(sid or "").strip()
            current = ACTIVE_KEY_LEASES.get(key)
            if isinstance(current, dict) and (not clean_sid or current.get("session_id") == clean_sid):
                ACTIVE_KEY_LEASES.pop(key, None)
            _set_bot_playing_state(key, False)
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                "",
                0,
                "--",
            )

        rejoin_btn.click(
            fn=_return_to_start,
            inputs=[locked_key_box, session_id_state],
            outputs=[
                init_panel,
                main_ui,
                expired_panel,
                init_error_box,
                session_id_state,
                rendered_count_state,
                expiry_countdown_box,
            ],
            queue=False,
        )

        timer = gr.Timer(2.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[rendered_count_state, locked_key_box, session_id_state, chatbot],
            outputs=[
                chatbot,
                rendered_count_state,
                status_box,
                main_ui,
                expired_panel,
                expired_msg_box,
                expiry_countdown_box,
            ],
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
