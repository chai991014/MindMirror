from datetime import datetime, timezone
import json
import numpy as np
from pathlib import Path
import shutil
import threading
import time
from typing import Optional
import uuid

from phase2.core.audio_utils import (
    DEFAULT_SPEECH_HOLD_SEC,
    DEFAULT_TAIL_TRIM_RATIO,
    save_turn_audio_wav as _save_turn_audio_wav,
)
from phase2.core.config import (
    KEY_LEASE_TTL_SEC,
    MAX_AUDIO_SEC,
    MIN_AUDIO_SEC,
    MIN_VALID_TURN_SEC,
    SAVE_TURN_AUDIO,
    STAGE_TRANSITION_CONFIGS,
)
from phase2.core.prompt import TAT_STAGES

USER_DB_ROOT = Path(__file__).resolve().parent.parent / "user_db"
USERS_DB_DIR = USER_DB_ROOT / "users"

# Keyed by normalized_user_key -> {"session_id": str, "last_seen": float}
ACTIVE_KEY_LEASES: dict[str, dict] = {}
BOT_PLAYING_UNTIL: dict[str, float] = {}
BOT_PLAYING_KEYS: set[str] = set()
_LEASE_LOCK = threading.Lock()

_LOG_LOCKS_GUARD = threading.Lock()
_LOG_LOCKS: dict[str, threading.Lock] = {}

_C_SCORING_LOCK = threading.Lock()
_C_SCORING_STATE: dict[str, dict] = {}


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def normalize_user_key(raw_key: Optional[str]) -> str:
    return (raw_key or "").strip().lower()


def user_dir(user_key: Optional[str]) -> Path:
    cleaned = normalize_user_key(user_key)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cleaned)
    return USERS_DB_DIR / (safe or "unknown")


def user_log_path(user_key: Optional[str], filename: str = "turns.jsonl") -> Path:
    norm_key = normalize_user_key(user_key)
    return user_dir(norm_key) / filename


def _get_user_log_lock(user_key: Optional[str]) -> threading.Lock:
    norm_key = normalize_user_key(user_key)
    with _LOG_LOCKS_GUARD:
        lock = _LOG_LOCKS.get(norm_key)
        if lock is None:
            lock = threading.Lock()
            _LOG_LOCKS[norm_key] = lock
        return lock


def _prune_expired_leases_locked(now: float) -> list[str]:
    expired = [
        k for k, info in ACTIVE_KEY_LEASES.items()
        if (now - float(info.get("last_seen", 0.0))) > KEY_LEASE_TTL_SEC
    ]
    for k in expired:
        ACTIVE_KEY_LEASES.pop(k, None)
        BOT_PLAYING_KEYS.discard(k)
        BOT_PLAYING_UNTIL.pop(k, None)
    return expired


def prune_expired_leases(now: Optional[float] = None) -> list[str]:
    ts = now if now is not None else time.monotonic()
    with _LEASE_LOCK:
        return _prune_expired_leases_locked(ts)


def get_active_lease_keys_snapshot(now: Optional[float] = None) -> list[str]:
    ts = now if now is not None else time.monotonic()
    with _LEASE_LOCK:
        _prune_expired_leases_locked(ts)
        return list(ACTIVE_KEY_LEASES.keys())


def is_user_online(user_key: str, now: Optional[float] = None) -> bool:
    key = normalize_user_key(user_key)
    if not key:
        return False
    ts = now if now is not None else time.monotonic()
    with _LEASE_LOCK:
        _prune_expired_leases_locked(ts)
        return key in ACTIVE_KEY_LEASES


def _is_eligible_active_online_key(user_key: str, now: Optional[float] = None) -> bool:
    key = normalize_user_key(user_key)
    if not key or not is_user_online(key, now=now):
        return False

    meta_path = user_dir(key) / "user.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and str(meta.get("status") or "").strip().lower() != "active":
                return False
        except (OSError, json.JSONDecodeError):
            return False

    q_path = user_dir(key) / "questionnaire.json"
    if not q_path.exists():
        return False
    try:
        q_data = json.loads(q_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(isinstance(q_data, dict) and q_data.get("completed") is True)


def count_active_online_users(
    exclude_key: Optional[str] = None,
    now: Optional[float] = None,
) -> int:
    ts = now if now is not None else time.monotonic()
    excluded = normalize_user_key(exclude_key)
    with _LEASE_LOCK:
        _prune_expired_leases_locked(ts)
        keys = list(ACTIVE_KEY_LEASES.keys())
    return sum(
        1 for k in keys
        if k != excluded and _is_eligible_active_online_key(k, now=ts)
    )


def start_conversation_lease(user_key: str, session_id: str, now: Optional[float] = None) -> None:
    key = normalize_user_key(user_key)
    sid = (session_id or "").strip()
    if not key or not sid:
        return
    ts = now if now is not None else time.monotonic()
    with _LEASE_LOCK:
        _prune_expired_leases_locked(ts)
        prev = ACTIVE_KEY_LEASES.get(key)
        need_reset_playing = isinstance(prev, dict) and prev.get("session_id") not in (None, sid)
        ACTIVE_KEY_LEASES[key] = {"session_id": sid, "last_seen": ts}
    if need_reset_playing:
        set_bot_playing_state(key, False)


def clear_conversation_lease(
    user_key: Optional[str],
    session_id: Optional[str] = None,
    force: bool = False,
) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    clean_sid = (session_id or "").strip()
    with _LEASE_LOCK:
        current = ACTIVE_KEY_LEASES.get(key)
        if isinstance(current, dict) and (
            force or (not clean_sid or current.get("session_id") == clean_sid)
        ):
            removed_sid = current.get("session_id")
            ACTIVE_KEY_LEASES.pop(key, None)
            print(f"[LEASE_CLEARED] key={key} sid={clean_sid or removed_sid} force={force}", flush=True)
    set_bot_playing_state(key, False)


def touch_key_lease(user_key: Optional[str], session_id: Optional[str] = None) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    now = time.monotonic()
    prune_expired_leases(now)
    with _LEASE_LOCK:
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
    now = time.monotonic()
    with _LEASE_LOCK:
        _prune_expired_leases_locked(now)
        current = ACTIVE_KEY_LEASES.get(key)
        return current is not None and current.get("session_id") == sid


def remaining_lease_sec(user_key: Optional[str], session_id: Optional[str]) -> int:
    key = normalize_user_key(user_key)
    sid = (session_id or "").strip()
    if not key or not sid:
        return 0
    now = time.monotonic()
    prune_expired_leases(now)
    with _LEASE_LOCK:
        current = ACTIVE_KEY_LEASES.get(key)
        if not current or current.get("session_id") != sid:
            return 0
        playing = is_bot_audio_playing(key, now)
        if playing:
            current["last_seen"] = now
        last_seen = float(current.get("last_seen", now))
    elapsed = now - last_seen
    raw_rem = KEY_LEASE_TTL_SEC - elapsed
    return max(0, int(raw_rem))


def set_user_status(user_key: str, status: str) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    meta_path = user_dir(key) / "user.json"
    with _get_user_log_lock(key):
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta: dict = {}
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, json.JSONDecodeError):
                meta = {}
        meta.setdefault("key", key)
        meta.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        meta["status"] = status
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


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


def _next_turn_id_locked(user_key: str) -> str:
    log_path = user_log_path(user_key, "turns.jsonl")
    count = 0
    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
    return f"turn_{count + 1:03d}"


def next_turn_id(user_key: str) -> str:
    with _get_user_log_lock(user_key):
        return _next_turn_id_locked(user_key)


def save_turn_features_npz(
    session_key: str,
    turn_id: str,
    u_a: Optional[object],
    u_l: Optional[object],
    session_id: str = "",
) -> Optional[str]:
    norm_key = normalize_user_key(session_key)
    if not norm_key or not turn_id or u_a is None or u_l is None:
        return None

    import numpy as np

    u_a_arr = np.asarray(u_a, dtype=np.float32)
    u_l_arr = np.asarray(u_l, dtype=np.float32)

    features_dir = user_log_path(session_key, "features")
    out_path = features_dir / f"{turn_id}.npz"

    with _get_user_log_lock(session_key):
        features_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            turn_id=np.asarray([turn_id]),
            session_id=np.asarray([session_id or ""]),
            u_a=u_a_arr,
            u_l=u_l_arr,
        )
    return f"features/{turn_id}.npz"


def clear_cumulative_scoring_state(user_key: Optional[str]) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    with _C_SCORING_LOCK:
        _C_SCORING_STATE.pop(key, None)


def _load_prior_c_state_sync(user_key: str) -> dict:
    norm_key = normalize_user_key(user_key)
    turns_path = user_log_path(norm_key, "turns.jsonl")
    features_dir = user_log_path(norm_key, "features")

    weight_sum = 0.0
    weighted_ua: Optional[np.ndarray] = None
    weighted_ul: Optional[np.ndarray] = None
    seen_turns: set[str] = set()

    if turns_path.exists():
        with turns_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("turn_type") != "user_turn":
                    continue
                tid = str(row.get("turn_id") or "").strip()
                if not tid or tid in seen_turns:
                    continue
                npz_path = features_dir / f"{tid}.npz"
                if not npz_path.exists():
                    continue
                try:
                    with np.load(npz_path) as data:
                        ua = np.asarray(data["u_a"], dtype=np.float32).reshape(-1)
                        ul = np.asarray(data["u_l"], dtype=np.float32).reshape(-1)
                except Exception:
                    continue
                dur = float(row.get("audio_duration_sec") or 0.0)
                w = max(dur, MIN_VALID_TURN_SEC) if dur > 0 else MIN_VALID_TURN_SEC
                weighted_ua = ua * w if weighted_ua is None else weighted_ua + ua * w
                weighted_ul = ul * w if weighted_ul is None else weighted_ul + ul * w
                weight_sum += w
                seen_turns.add(tid)

    return {
        "weight_sum": weight_sum,
        "weighted_ua": weighted_ua,
        "weighted_ul": weighted_ul,
        "seen_turns": seen_turns,
    }


def get_or_update_c_features(
    session_key: str,
    turn_id: str,
    u_a: np.ndarray,
    u_l: np.ndarray,
    duration_sec: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    norm_key = normalize_user_key(session_key)
    ua_arr = np.nan_to_num(
        np.asarray(u_a, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    ul_arr = np.nan_to_num(
        np.asarray(u_l, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    dur = float(duration_sec or 0.0)
    w = max(dur, MIN_VALID_TURN_SEC) if dur > 0 else MIN_VALID_TURN_SEC

    with _C_SCORING_LOCK:
        state = _C_SCORING_STATE.get(norm_key)
        if state is None:
            state = _load_prior_c_state_sync(norm_key)
            _C_SCORING_STATE[norm_key] = state

        if turn_id not in state["seen_turns"]:
            state["weighted_ua"] = ua_arr * w if state["weighted_ua"] is None else state["weighted_ua"] + ua_arr * w
            state["weighted_ul"] = ul_arr * w if state["weighted_ul"] is None else state["weighted_ul"] + ul_arr * w
            state["weight_sum"] += w
            state["seen_turns"].add(turn_id)

        denom = max(float(state["weight_sum"]), 1e-6)
        c_ua = state["weighted_ua"] / denom
        c_ul = state["weighted_ul"] / denom
        c_turns = len(state["seen_turns"])
        c_weight_sec = round(float(state["weight_sum"]), 3)
        return c_ua, c_ul, c_turns, c_weight_sec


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
    raw_turns: int = 0,
    stage_turns: int = 0,
    stage_audio_sec: float = 0.0,
    transition_reason: Optional[str] = None,
    stage_complete: bool = False,
) -> dict:
    norm_key = normalize_user_key(session_key)

    with _get_user_log_lock(session_key):
        resolved_turn_id = turn_id or _next_turn_id_locked(session_key)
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
            "raw_turns": raw_turns,
            "stage_turns": stage_turns,
            "stage_audio_sec": stage_audio_sec,
            "transition_reason": transition_reason,
            "stage_complete": stage_complete,
        }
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
            "raw_turns": raw_turns,
            "stage_turns": stage_turns,
            "stage_audio_sec": stage_audio_sec,
            "transition_reason": transition_reason,
            "stage_complete": stage_complete,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"

        target_dir = user_dir(norm_key)
        target_dir.mkdir(parents=True, exist_ok=True)
        with user_log_path(session_key, "turns.jsonl").open("a", encoding="utf-8") as f:
            f.write(line)
    return entry


def append_turn_scoring_log(
    session_key: str,
    session_id: str,
    turn_id: str,
    scoring_payload: dict,
) -> bool:
    norm_key = normalize_user_key(session_key)
    if not norm_key or not turn_id:
        return False

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "session_key": session_key,
        "session_id": session_id,
        "turn_id": turn_id,
        "scored": True,
        "scoring_mode": "cumulative",
        "predictions": scoring_payload.get("predictions", {}),
        "latencies_ms": scoring_payload.get("latencies_ms", {}),
        "t_feat_ms": scoring_payload.get("t_feat_ms"),
        "t_inf_ms": scoring_payload.get("t_inf_ms"),
        "t_total_ms": scoring_payload.get("t_total_ms"),
        "rtf": scoring_payload.get("rtf"),
        "audio_duration_sec": scoring_payload.get("audio_duration_sec"),
        "c_turns": scoring_payload.get("c_turns"),
        "c_weight_sec": scoring_payload.get("c_weight_sec"),
        "alpha_t": scoring_payload.get("alpha_t", {}),
        "feature_path": scoring_payload.get("feature_path"),
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"

    with _get_user_log_lock(session_key):
        target_dir = user_dir(norm_key)
        target_dir.mkdir(parents=True, exist_ok=True)
        scores_path = user_log_path(session_key, "scores.jsonl")
        if scores_path.exists():
            with scores_path.open("r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        item = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict) and item.get("turn_id") == turn_id:
                        return False
        with scores_path.open("a", encoding="utf-8") as f:
            f.write(line)
    return True


def save_turn_audio_wav(
    user_key: str,
    turn_id: str,
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC,
    trim_ratio: float = DEFAULT_TAIL_TRIM_RATIO,
) -> tuple[Optional[str], float, str]:
    return _save_turn_audio_wav(
        audio_dir=user_log_path(user_key, "audio"),
        turn_id=turn_id,
        pcm16_bytes=pcm16_bytes,
        sample_rate=sample_rate,
        save_enabled=SAVE_TURN_AUDIO,
        hold_sec=hold_sec,
        trim_ratio=trim_ratio,
        min_audio_sec=MIN_AUDIO_SEC,
        max_audio_sec=MAX_AUDIO_SEC,
    )


def derive_stage_state_from_turns(user_key: str) -> dict:
    key = normalize_user_key(user_key)
    default_state = {
        "stage": TAT_STAGES[0],
        "raw_turns": 0,
        "stage_turns": 0,
        "stage_audio_sec": 0.0,
        "total_audio_sec": 0.0,
        "stage_complete": False,
        "pending_next_stage": None,
        "pending_transition_reason": None,
        "session_finished": False,
    }
    if not key:
        return default_state
    log_path = user_log_path(key, "turns.jsonl")
    if not log_path.exists():
        return default_state

    records: list[dict] = []
    with log_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)

    if not records:
        return default_state

    last = records[-1]
    last_user_turn = next(
        (r for r in reversed(records) if r.get("turn_type") == "user_turn"),
        last,
    )
    stage = (
        last_user_turn.get("stage")
        if last_user_turn.get("stage") in TAT_STAGES
        else (last.get("stage") if last.get("stage") in TAT_STAGES else TAT_STAGES[0])
    )
    stage_idx = TAT_STAGES.index(stage)

    last_complete_idx = next(
        (i for i in range(len(records) - 1, -1, -1) if records[i].get("stage_complete")),
        None,
    )
    consumed_after_complete = False
    if last_complete_idx is not None:
        consumed_after_complete = any(
            item.get("turn_type") == "user_turn"
            for item in records[last_complete_idx + 1:]
        )

    stage_complete = bool(last_complete_idx is not None and not consumed_after_complete)
    pending_next_stage = None
    pending_transition_reason = None
    session_finished = False

    stage4_name = TAT_STAGES[-1]
    stage4_cfg = STAGE_TRANSITION_CONFIGS.get(stage4_name)
    start_idx = (last_complete_idx + 1) if last_complete_idx is not None else 0
    stage4_turns_recs = [
        r for r in records[start_idx:]
        if r.get("turn_type") == "user_turn" and r.get("stage") == stage4_name
    ]
    calc_turns = sum(
        1 for r in stage4_turns_recs
        if float(r.get("audio_duration_sec") or 0.0) >= MIN_VALID_TURN_SEC
    )
    calc_audio_sec = sum(
        float(r.get("audio_duration_sec") or 0.0) for r in stage4_turns_recs
    )
    stage4_met = bool(stage4_cfg) and (
        (calc_turns >= int(stage4_cfg["min_turns"]) and calc_audio_sec >= float(stage4_cfg["target_audio_sec"]))
        or (calc_turns >= int(stage4_cfg["max_turns"]) and calc_audio_sec >= float(stage4_cfg["min_audio_sec"]))
    )


    if stage_complete and last_complete_idx is not None:
        complete_rec = records[last_complete_idx]
        pending_transition_reason = complete_rec.get("transition_reason")
        if stage_idx + 1 < len(TAT_STAGES):
            pending_next_stage = TAT_STAGES[stage_idx + 1]
        elif stage4_met:
            session_finished = True
    elif stage_idx == len(TAT_STAGES) - 1 and consumed_after_complete and stage4_met:
        session_finished = True

    raw_turns = max(0, int(last_user_turn.get("raw_turns") or 0))
    stage_turns = max(0, int(last_user_turn.get("stage_turns") or 0))
    stage_audio_sec = max(0.0, float(last_user_turn.get("stage_audio_sec") or 0.0))
    total_audio_sec = sum(
        max(0.0, float(r.get("audio_duration_sec") or 0.0))
        for r in records
        if r.get("turn_type") == "user_turn"
    )

    return {
        "stage": stage,
        "raw_turns": raw_turns,
        "stage_turns": stage_turns,
        "stage_audio_sec": stage_audio_sec,
        "total_audio_sec": round(total_audio_sec, 3),
        "stage_complete": stage_complete,
        "pending_next_stage": pending_next_stage,
        "pending_transition_reason": pending_transition_reason,
        "session_finished": session_finished,
    }


def load_history_from_disk(user_key: str) -> list[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return []
    log_path = user_log_path(key, "turns.jsonl")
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
                        "turn_id": item.get("turn_id") or "",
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
    return load_history_from_disk(key)


def format_messages(key: str, history: list[dict]) -> list[dict]:
    messages: list[dict] = []
    for turn in history:
        u_t = (turn.get("user_text") or "").strip()
        b_t = (turn.get("bot_text") or "").strip()
        messages.append({"role": "user", "content": f"[{key}] {u_t or '[no transcript]'}"})
        messages.append({"role": "assistant", "content": b_t or "[no response text]"})
    return messages


def clear_user_session_state(user_key: str, delete_turns_file: bool = True) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return

    clear_conversation_lease(key, force=True)
    clear_cumulative_scoring_state(key)

    if delete_turns_file:
        for fname in ("turns.jsonl", "scores.jsonl"):
            path = user_log_path(key, fname)
            if path.exists():
                try:
                    path.unlink()
                except OSError as exc:
                    print(f"[SESSION_MGR] failed to remove {path}: {exc}", flush=True)
        for subdir in ("audio", "features"):
            sub_dir = user_log_path(key, subdir)
            if sub_dir.exists():
                def _on_rm_error(func, target, exc_info):
                    print(f"[SESSION_MGR] failed to remove {target}: {exc_info[1]}", flush=True)
                shutil.rmtree(sub_dir, onerror=_on_rm_error)

        meta_path = user_dir(key) / "user.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    meta = {}
            except (OSError, json.JSONDecodeError):
                meta = {}
            meta.setdefault("key", key)
            meta["status"] = "active"
            meta["updated_at"] = datetime.now(timezone.utc).isoformat()
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def get_stage_progress_snapshot(user_key: Optional[str]) -> dict:
    key = normalize_user_key(user_key)
    default_snap = {
        "stage": TAT_STAGES[0],
        "stage_turns": 0,
        "stage_audio_sec": 0.0,
        "total_audio_sec": 0.0,
        "rem_min_turns": None,
        "rem_target_audio_sec": None,
        "session_finished": False,
    }
    if not key:
        return default_snap

    state = derive_stage_state_from_turns(key)
    stage = state["stage"] if state["stage"] in TAT_STAGES else TAT_STAGES[0]
    stage_turns = max(0, int(state.get("stage_turns") or 0))
    stage_audio_sec = max(0.0, float(state.get("stage_audio_sec") or 0.0))
    total_audio_sec = max(0.0, float(state.get("total_audio_sec") or 0.0))
    session_finished = bool(state.get("session_finished"))

    cfg = STAGE_TRANSITION_CONFIGS.get(stage) or {}
    min_turns = int(cfg.get("min_turns") or 0)
    max_turns = int(cfg.get("max_turns") or 0)
    target_audio_sec = float(cfg.get("target_audio_sec") or 0.0)
    min_audio_sec = float(cfg.get("min_audio_sec") or 0.0)

    rem_turns = 0 if session_finished else max(0, min_turns - stage_turns)
    rem_max_turn = 0 if session_finished else max(0, max_turns - stage_turns)
    rem_audio = 0.0 if session_finished else max(0.0, target_audio_sec - stage_audio_sec)
    rem_min_audio_sec = 0.0 if session_finished else max(0.0, min_audio_sec - stage_audio_sec)

    return {
        "stage": stage,
        "stage_turns": stage_turns,
        "stage_audio_sec": round(stage_audio_sec, 3),
        "total_audio_sec": round(total_audio_sec, 3),
        "rem_min_turns": rem_turns,
        "rem_max_turn": rem_max_turn,
        "rem_target_audio_sec": round(rem_audio, 1),
        "rem_min_audio_sec": round(rem_min_audio_sec, 1),
        "session_finished": session_finished,
    }
