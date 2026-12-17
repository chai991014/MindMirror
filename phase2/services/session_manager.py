from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Optional
import uuid
import wave

from phase2.core.prompt import TAT_STAGES

USER_DB_ROOT = Path(__file__).resolve().parent.parent / "user_db"
USERS_DB_DIR = USER_DB_ROOT / "users"

SAVE_TURN_AUDIO = True
MIN_AUDIO_SEC = 0.5
MAX_AUDIO_SEC = 30.0
DEFAULT_SPEECH_HOLD_SEC = 2.5
DEFAULT_TAIL_TRIM_RATIO = 0.8

KEY_LEASE_TTL_SEC = 60.0
SILENCE_NUDGE_SEC = 10.0
MAX_SILENCE_NUDGES = 3

# Keyed by (normalized_user_key, session_id)
SESSION_HISTORIES: dict[tuple[str, str], list[dict]] = defaultdict(list)

# Keyed by normalized_user_key -> {"session_id": str, "last_seen": float}
ACTIVE_KEY_LEASES: dict[str, dict] = {}
BOT_PLAYING_UNTIL: dict[str, float] = {}
BOT_PLAYING_KEYS: set[str] = set()


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def normalize_user_key(raw_key: Optional[str]) -> str:
    return (raw_key or "").strip().lower()


def safe_log_filename_key(raw_key: Optional[str]) -> str:
    cleaned = normalize_user_key(raw_key)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cleaned)
    return safe or "unknown"


def user_dir(user_key: str) -> Path:
    return USERS_DB_DIR / safe_log_filename_key(user_key)


def turns_file_path(user_key: str) -> Path:
    return user_dir(user_key) / "turns.jsonl"


def prune_expired_leases(now: Optional[float] = None) -> None:
    ts = now if now is not None else time.monotonic()
    expired = [
        k for k, info in ACTIVE_KEY_LEASES.items()
        if (ts - float(info.get("last_seen", 0.0))) > KEY_LEASE_TTL_SEC
    ]
    for k in expired:
        ACTIVE_KEY_LEASES.pop(k, None)


def start_conversation_lease(user_key: str, session_id: str, now: Optional[float] = None) -> None:
    key = normalize_user_key(user_key)
    sid = (session_id or "").strip()
    if not key or not sid:
        return
    ts = now if now is not None else time.monotonic()
    prune_expired_leases(ts)
    ACTIVE_KEY_LEASES[key] = {"session_id": sid, "last_seen": ts}


def clear_conversation_lease(user_key: Optional[str], session_id: Optional[str] = None) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    clean_sid = (session_id or "").strip()
    current = ACTIVE_KEY_LEASES.get(key)
    if isinstance(current, dict) and (not clean_sid or current.get("session_id") == clean_sid):
        ACTIVE_KEY_LEASES.pop(key, None)
    set_bot_playing_state(key, False)


def touch_key_lease(user_key: Optional[str], session_id: Optional[str] = None) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    now = time.monotonic()
    prune_expired_leases(now)
    current = ACTIVE_KEY_LEASES.get(key)
    if current is not None:
        if session_id and current.get("session_id") not in (None, session_id):
            return
        current["last_seen"] = now


def is_lease_valid(user_key: Optional[str], session_id: Optional[str]) -> bool:
    key = normalize_user_key(user_key)
    sid = (session_id or "").strip()
    if not key or not sid:
        return False
    prune_expired_leases()
    current = ACTIVE_KEY_LEASES.get(key)
    return current is not None and current.get("session_id") == sid


def set_bot_playing_state(
    user_key: Optional[str],
    active: bool,
    until_ts: Optional[float] = None,
) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    if active:
        BOT_PLAYING_KEYS.add(key)
        if until_ts is not None:
            BOT_PLAYING_UNTIL[key] = max(BOT_PLAYING_UNTIL.get(key, 0.0), until_ts)
    else:
        BOT_PLAYING_KEYS.discard(key)
        BOT_PLAYING_UNTIL.pop(key, None)


def is_bot_audio_playing(user_key: Optional[str], now: Optional[float] = None) -> bool:
    key = normalize_user_key(user_key)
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


def remaining_lease_sec(user_key: Optional[str], session_id: Optional[str]) -> int:
    key = normalize_user_key(user_key)
    sid = (session_id or "").strip()
    if not key or not sid:
        return 0
    current = ACTIVE_KEY_LEASES.get(key)
    if not current or current.get("session_id") != sid:
        return 0
    now = time.monotonic()
    playing = is_bot_audio_playing(key, now)
    if playing:
        current["last_seen"] = now
    last_seen = float(current.get("last_seen", now))
    elapsed = now - last_seen
    raw_rem = KEY_LEASE_TTL_SEC - elapsed
    return max(0, int(raw_rem))


def format_messages(key: str, history: list[dict]) -> list[dict]:
    messages: list[dict] = []
    for turn in history:
        u_t = (turn.get("user_text") or "").strip()
        b_t = (turn.get("bot_text") or "").strip()
        messages.append({"role": "user", "content": f"[{key}] {u_t or '[no transcript]'}"})
        messages.append({"role": "assistant", "content": b_t or "[no response text]"})
    return messages


def append_turn_log(
    session_key: str,
    session_id: str,
    stage: str,
    language: str,
    user_text: str,
    bot_text: str,
    turn_id: Optional[str] = None,
    turn_type: str = "user_turn",
    audio_path: Optional[str] = None,
    audio_duration_sec: Optional[float] = None,
    audio_quality_flag: Optional[str] = None,
    scored: bool = False,
) -> dict:
    resolved_turn_id = turn_id or next_turn_id(session_key)
    entry = {
        "turn_id": resolved_turn_id,
        "turn_type": turn_type,
        "stage": stage,
        "session_id": session_id,
        "user_text": user_text,
        "bot_text": bot_text,
        "audio_path": audio_path,
        "audio_duration_sec": audio_duration_sec,
        "audio_quality_flag": audio_quality_flag,
        "scored": scored,
    }
    norm_key = normalize_user_key(session_key)
    SESSION_HISTORIES[(norm_key, session_id)].append(entry)

    target_dir = user_dir(session_key)
    target_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "session_key": session_key,
        "session_id": session_id,
        "turn_id": resolved_turn_id,
        "turn_type": turn_type,
        "stage": stage,
        "language": language,
        "user_text": user_text,
        "bot_text": bot_text,
        "audio_path": audio_path,
        "audio_duration_sec": audio_duration_sec,
        "audio_quality_flag": audio_quality_flag,
        "scored": scored,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with turns_file_path(session_key).open("a", encoding="utf-8") as f:
        f.write(line)
    return entry


def load_history_from_disk(user_key: str) -> list[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return []
    log_path = turns_file_path(key)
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


def get_or_load_key_history(user_key: str) -> list[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return []
    existing = [
        turn
        for (k, _sid), turns in SESSION_HISTORIES.items()
        if k == key
        for turn in turns
    ]
    if existing:
        return existing
    loaded = load_history_from_disk(key)
    if loaded:
        SESSION_HISTORIES[(key, "disk_history")].extend(loaded)
    return loaded


def clear_user_session_state(user_key: str, delete_turns_file: bool = True) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return

    ACTIVE_KEY_LEASES.pop(key, None)
    set_bot_playing_state(key, False)

    matching_hist_keys = [k_pair for k_pair in SESSION_HISTORIES.keys() if k_pair[0] == key]
    for k_pair in matching_hist_keys:
        SESSION_HISTORIES.pop(k_pair, None)

    if delete_turns_file:
        path = turns_file_path(key)
        if path.exists():
            path.unlink(missing_ok=True)
        audio_dir = user_audio_dir(key)
        if audio_dir.exists():
            shutil.rmtree(audio_dir, ignore_errors=True)


def user_audio_dir(user_key: str) -> Path:
    return user_dir(user_key) / "audio"


def next_turn_id(user_key: str) -> str:
    log_path = turns_file_path(user_key)
    count = 0
    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
    return f"turn_{count + 1:03d}"


def trim_end_by_hold_ratio(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC,
    trim_ratio: float = DEFAULT_TAIL_TRIM_RATIO,
    min_keep_sec: float = MIN_AUDIO_SEC,
) -> bytes:
    if not pcm16_bytes or sample_rate <= 0:
        return pcm16_bytes

    bytes_per_sample = 2  # mono int16
    total_samples = len(pcm16_bytes) // bytes_per_sample
    min_samples = int(round(min_keep_sec * sample_rate))
    if total_samples <= min_samples:
        return pcm16_bytes

    trim_sec = max(0.0, hold_sec * max(0.0, trim_ratio))
    trim_samples = int(round(trim_sec * sample_rate))
    keep_samples = max(min_samples, total_samples - trim_samples)
    return pcm16_bytes[: keep_samples * bytes_per_sample]


def save_turn_audio_wav(
    user_key: str,
    turn_id: str,
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC,
    trim_ratio: float = DEFAULT_TAIL_TRIM_RATIO,
) -> tuple[Optional[str], float, str]:
    raw_duration_sec = round(len(pcm16_bytes) / float(sample_rate * 2), 3) if pcm16_bytes else 0.0

    if not SAVE_TURN_AUDIO or not pcm16_bytes:
        return None, raw_duration_sec, "empty" if not pcm16_bytes else "saving_disabled"

    if raw_duration_sec < MIN_AUDIO_SEC:
        return None, raw_duration_sec, "too_short"

    final_pcm = trim_end_by_hold_ratio(
        pcm16_bytes,
        sample_rate=sample_rate,
        hold_sec=hold_sec,
        trim_ratio=trim_ratio,
    )
    duration_sec = round(len(final_pcm) / float(sample_rate * 2), 3) if final_pcm else 0.0
    quality_flag = "unusually_long" if duration_sec > MAX_AUDIO_SEC else "ok"

    audio_dir = user_audio_dir(user_key)
    audio_dir.mkdir(parents=True, exist_ok=True)
    wav_path = audio_dir / f"{turn_id}.wav"

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # PCM16 = 2 bytes per sample
        wf.setframerate(sample_rate)
        wf.writeframes(final_pcm)

    return f"audio/{turn_id}.wav", duration_sec, quality_flag
