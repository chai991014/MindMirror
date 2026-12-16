from collections import defaultdict
from datetime import datetime, timezone
import json
import shutil
from pathlib import Path
import time
from typing import Optional
import uuid

from prompt import TAT_STAGES

USER_DB_ROOT = Path(__file__).resolve().parent / "user_db"
USERS_DB_DIR = USER_DB_ROOT / "users"

KEY_LEASE_TTL_SEC = 60.0
SILENCE_NUDGE_SEC = 15.0
MAX_SILENCE_NUDGES = 3

# Keyed by (normalized_user_key, session_id)
SESSION_HISTORIES: dict[tuple[str, str], list[dict]] = defaultdict(list)

# Keyed by normalized_user_key -> dict(language, answers, completed, updated_at)
QUESTIONNAIRE_STATES: dict[str, dict] = {}

# Keyed by normalized_user_key -> {"session_id": str, "last_seen": float}
ACTIVE_KEY_LEASES: dict[str, dict] = {}
BOT_PLAYING_UNTIL: dict[str, float] = {}
BOT_PLAYING_KEYS: set[str] = set()


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def normalize_user_key(raw_key: Optional[str]) -> str:
    return (raw_key or "").strip().lower()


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


def safe_log_filename_key(raw_key: Optional[str]) -> str:
    cleaned = normalize_user_key(raw_key)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cleaned)
    return safe or "unknown"


def _user_dir(user_key: str) -> Path:
    return USERS_DB_DIR / safe_log_filename_key(user_key)


def _questionnaire_file_path(user_key: str) -> Path:
    return _user_dir(user_key) / "questionnaire.json"


def _turns_file_path(user_key: str) -> Path:
    return _user_dir(user_key) / "turns.jsonl"


def _normalize_rating(val) -> Optional[int]:
    if val is None or val == "":
        return None
    if isinstance(val, int) and 1 <= val <= 5:
        return val
    text = str(val).strip()
    if text and text[0].isdigit():
        num = int(text[0])
        if 1 <= num <= 5:
            return num
    return None


def load_questionnaire_state(user_key: str) -> Optional[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return None
    if key in QUESTIONNAIRE_STATES:
        return QUESTIONNAIRE_STATES[key]

    path = _questionnaire_file_path(key)
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(raw, dict):
        return None

    answers = raw.get("answers")
    if not isinstance(answers, list):
        answers = []
    state = {
        "key": key,
        "language": "zh" if str(raw.get("language") or "").strip().lower().startswith("zh") else "en",
        "answers": [_normalize_rating(a) for a in answers],
        "completed": bool(raw.get("completed", False)),
        "updated_at": str(raw.get("updated_at") or ""),
    }
    QUESTIONNAIRE_STATES[key] = state
    return state


def save_questionnaire_state(
    user_key: str,
    language: str,
    answers: list,
    completed: bool,
) -> dict:
    key = normalize_user_key(user_key)
    norm_lang = "zh" if str(language or "").strip().lower().startswith("zh") else "en"
    clean_answers = [_normalize_rating(a) for a in answers]
    state = {
        "key": key,
        "language": norm_lang,
        "answers": clean_answers,
        "completed": bool(completed),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    QUESTIONNAIRE_STATES[key] = state

    user_dir = _user_dir(key)
    user_dir.mkdir(parents=True, exist_ok=True)
    _questionnaire_file_path(key).write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return state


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
) -> dict:
    entry = {
        "stage": stage,
        "session_id": session_id,
        "user_text": user_text,
        "bot_text": bot_text,
    }
    norm_key = normalize_user_key(session_key)
    SESSION_HISTORIES[(norm_key, session_id)].append(entry)

    user_dir = _user_dir(session_key)
    user_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "session_key": session_key,
        "session_id": session_id,
        "stage": stage,
        "language": language,
        "user_text": user_text,
        "bot_text": bot_text,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _turns_file_path(session_key).open("a", encoding="utf-8") as f:
        f.write(line)
    return entry


def load_history_from_disk(user_key: str) -> list[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return []
    log_path = _turns_file_path(key)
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


def list_all_user_keys() -> list[str]:
    keys: set[str] = set()

    for k in QUESTIONNAIRE_STATES.keys():
        norm = normalize_user_key(k)
        if norm and norm != "admin":
            keys.add(norm)

    for (k, _sid) in SESSION_HISTORIES.keys():
        norm = normalize_user_key(k)
        if norm and norm != "admin":
            keys.add(norm)

    for k in ACTIVE_KEY_LEASES.keys():
        norm = normalize_user_key(k)
        if norm and norm != "admin":
            keys.add(norm)

    if USERS_DB_DIR.exists():
        for entry in USERS_DB_DIR.iterdir():
            if not entry.is_dir():
                continue
            q_file = entry / "questionnaire.json"
            k = ""
            if q_file.exists():
                try:
                    data = json.loads(q_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        k = normalize_user_key(data.get("key"))
                except (OSError, json.JSONDecodeError):
                    k = ""
            if not k:
                k = normalize_user_key(entry.name)
            if k and k != "admin":
                keys.add(k)

    return sorted(keys)


def get_key_language(user_key: str, default: str = "en") -> str:
    key = normalize_user_key(user_key)
    if not key:
        return default

    q_state = load_questionnaire_state(key)
    if q_state and q_state.get("language") in ("en", "zh"):
        return str(q_state["language"])

    log_path = _turns_file_path(key)
    if log_path.exists():
        last_lang: Optional[str] = None
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    lang = str(item.get("language") or "").strip().lower()
                    if lang in ("en", "zh"):
                        last_lang = lang
        if last_lang:
            return last_lang

    return default


def reset_user_key_data(user_key: str) -> None:
    key = normalize_user_key(user_key)
    if not key or key == "admin":
        return

    ACTIVE_KEY_LEASES.pop(key, None)
    set_bot_playing_state(key, False)

    matching_hist_keys = [k_pair for k_pair in SESSION_HISTORIES.keys() if k_pair[0] == key]
    for k_pair in matching_hist_keys:
        SESSION_HISTORIES.pop(k_pair, None)
    QUESTIONNAIRE_STATES.pop(key, None)

    q_path = _questionnaire_file_path(key)
    if q_path.exists():
        q_path.unlink(missing_ok=True)

    turns_path = _turns_file_path(key)
    if turns_path.exists():
        turns_path.unlink(missing_ok=True)

    user_dir = _user_dir(key)
    user_dir.mkdir(parents=True, exist_ok=True)
    meta_path = _user_meta_file_path(key)
    if not meta_path.exists():
        meta = {
            "key": key,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _user_meta_file_path(user_key: str) -> Path:
    return _user_dir(user_key) / "user.json"


def is_user_key_registered(raw_key: Optional[str]) -> bool:
    key = normalize_user_key(raw_key)
    if not key or key == "admin":
        return False
    if key in QUESTIONNAIRE_STATES or key in ACTIVE_KEY_LEASES:
        return True
    if any(k == key for (k, _sid) in SESSION_HISTORIES.keys()):
        return True
    return _user_dir(key).is_dir()


def register_user_key(raw_key: Optional[str]) -> tuple[bool, str, str]:
    """Registers a new participant key in user_db. Returns (ok, normalized_key, message)."""
    key = normalize_user_key(raw_key)
    if not key:
        return False, "", "Error: Please enter a valid user key."
    if key == "admin":
        return False, key, "Error: 'admin' is reserved and cannot be added as a participant key."
    if is_user_key_registered(key):
        return False, key, f"Error: Key '{key}' already exists in user_db."

    user_dir = _user_dir(key)
    user_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "key": key,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _user_meta_file_path(key).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True, key, f"Added user key '{key}' to user_db."


def delete_user_key(user_key: Optional[str]) -> tuple[bool, str, str]:
    """Permanently removes a participant key and all of its data from user_db."""
    key = normalize_user_key(user_key)
    if not key:
        return False, "", "Error: Please select a participant key to delete."
    if key == "admin":
        return False, key, "Error: 'admin' cannot be deleted."
    if not is_user_key_registered(key):
        return False, key, f"Error: Key '{key}' is not registered in user_db."

    ACTIVE_KEY_LEASES.pop(key, None)
    set_bot_playing_state(key, False)

    matching_hist_keys = [k_pair for k_pair in SESSION_HISTORIES.keys() if k_pair[0] == key]
    for k_pair in matching_hist_keys:
        SESSION_HISTORIES.pop(k_pair, None)
    QUESTIONNAIRE_STATES.pop(key, None)

    user_dir = _user_dir(key)
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)

    return True, key, f"Deleted user key **`{key}`** and removed its folder from `user_db`."
