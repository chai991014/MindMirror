from datetime import datetime, timezone
import time
import json
import os
from pathlib import Path
from dotenv import load_dotenv
import shutil
from typing import Optional

import gradio as gr

from phase1.utils import OCEAN_COLS
from phase2.core.prompt import TAT_STAGES
from phase2.services.questionnaire_store import (
    NUM_QUESTIONS,
    QUESTIONNAIRE_STATES,
    choices_for_lang,
    clear_questionnaire_state,
    get_ocean_display_map,
    load_questionnaire_state,
    pad_ratings,
    questions_for_lang,
)
from phase2.services.session_manager import (
    USERS_DB_DIR,
    clear_user_session_state,
    get_active_lease_keys_snapshot,
    get_or_load_key_history,
    get_stage_progress_snapshot,
    is_user_online,
    normalize_user_key,
    user_dir,
    user_log_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")

DEFAULT_PROFILE_VALUE = "prefer_not_to_say"
VOICE_GENDER_CHOICES: tuple[str, str] = ("male", "female")
VOICE_GENDER_TO_NAME: dict[str, str] = {
    "male": "Puck",
    "female": "Aoede",
}


def get_admin_key() -> str:
    raw = os.environ.get("ADMIN_KEY", "")
    return normalize_user_key(raw)


def is_admin_key(raw_key: Optional[str]) -> bool:
    key = normalize_user_key(raw_key)
    return bool(key) and key == get_admin_key()


def _user_meta_file_path(user_key: str) -> Path:
    return user_dir(user_key) / "user.json"


def _normalize_profile_field(val: Optional[str]) -> str:
    cleaned = (val or "").strip()
    return cleaned or DEFAULT_PROFILE_VALUE


def _write_user_meta(key: str, profile: Optional[dict] = None) -> None:
    target_dir = user_dir(key)
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path = _user_meta_file_path(key)
    now_iso = datetime.now(timezone.utc).isoformat()
    norm_profile = {
        "age": _normalize_profile_field((profile or {}).get("age")),
        "race": _normalize_profile_field((profile or {}).get("race")),
        "education_level": _normalize_profile_field((profile or {}).get("education_level")),
        "occupation": _normalize_profile_field((profile or {}).get("occupation")),
    }
    if not meta_path.exists():
        meta = {
            "key": key,
            "created_at": now_iso,
            "updated_at": now_iso,
            "status": "active",
            "profile": norm_profile,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            meta = {}
    except (OSError, json.JSONDecodeError):
        meta = {}
    meta.setdefault("key", key)
    meta.setdefault("created_at", now_iso)
    meta.setdefault("status", "active")
    if profile is not None:
        meta["profile"] = norm_profile
    else:
        meta.setdefault("profile", norm_profile)
    meta["updated_at"] = now_iso
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def get_user_status(user_key: str) -> str:
    key = normalize_user_key(user_key)
    if not key:
        return "active"
    meta_path = _user_meta_file_path(key)
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                status = str(meta.get("status") or "").strip().lower()
                if status in ("active", "completed"):
                    return status
        except (OSError, json.JSONDecodeError):
            pass
    return "active"


def is_user_key_registered(raw_key: Optional[str]) -> bool:
    key = normalize_user_key(raw_key)
    if not key or is_admin_key(key):
        return False
    if key in QUESTIONNAIRE_STATES or key in get_active_lease_keys_snapshot():
        return True
    return user_dir(key).is_dir()


def list_all_user_keys() -> list[str]:
    keys: set[str] = set()

    for k in QUESTIONNAIRE_STATES.keys():
        norm = normalize_user_key(k)
        if norm and not is_admin_key(norm):
            keys.add(norm)

    for k in get_active_lease_keys_snapshot():
        norm = normalize_user_key(k)
        if norm and not is_admin_key(norm):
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
            if k and not is_admin_key(k):
                keys.add(k)

    return sorted(keys)


def get_key_language(user_key: str, default: str = "en") -> str:
    key = normalize_user_key(user_key)
    if not key:
        return default

    q_state = load_questionnaire_state(key)
    if q_state and q_state.get("language") in ("en", "zh"):
        return str(q_state["language"])

    log_path = user_log_path(key, "turns.jsonl")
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


def get_key_consent(user_key: str) -> Optional[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return None
    meta_path = _user_meta_file_path(key)
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta, dict) and isinstance(meta.get("consent"), dict):
            return meta["consent"]
    except (OSError, json.JSONDecodeError):
        pass
    return None


def record_key_consent(user_key: str, language: str, version: str = "v1.0") -> dict:
    key = normalize_user_key(user_key)
    lang = "zh" if str(language or "").strip().lower().startswith("zh") else "en"
    now_iso = datetime.now(timezone.utc).isoformat()
    consent_obj = {
        "accepted": True,
        "version": version,
        "language": lang,
        "accepted_at": now_iso,
    }
    if not key:
        return consent_obj

    meta_path = _user_meta_file_path(key)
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
    meta.setdefault("created_at", now_iso)
    meta.setdefault("status", "active")
    meta["consent"] = consent_obj
    meta["updated_at"] = now_iso
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return consent_obj


def normalize_voice_gender(raw_voice: Optional[str], default: str = "male") -> str:
    val = (raw_voice or "").strip().lower()
    if val in ("male", "m", "man", "男"):
        return "male"
    if val in ("female", "f", "woman", "女"):
        return "female"
    return default if default in VOICE_GENDER_TO_NAME else "male"


def voice_gender_to_live_name(raw_voice: Optional[str]) -> str:
    return VOICE_GENDER_TO_NAME[normalize_voice_gender(raw_voice)]


def get_key_voice_gender(user_key: str, default: str = "male") -> str:
    key = normalize_user_key(user_key)
    if not key:
        return default
    meta_path = _user_meta_file_path(key)
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("voice_gender"):
                return normalize_voice_gender(str(meta["voice_gender"]), default=default)
        except (OSError, json.JSONDecodeError):
            pass
    return default


def set_key_voice_gender(user_key: str, raw_voice: Optional[str]) -> str:
    key = normalize_user_key(user_key)
    gender = normalize_voice_gender(raw_voice)
    if not key:
        return gender
    meta_path = _user_meta_file_path(key)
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
    meta["voice_gender"] = gender
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return gender


def register_user_key(
    raw_key: Optional[str],
    profile: Optional[dict] = None,
) -> tuple[bool, str, str]:
    key = normalize_user_key(raw_key)
    if not key:
        return False, "", "Error: Please enter a valid user key."
    if is_admin_key(key):
        return False, key, "Error: 'admin' is reserved and cannot be added as a participant key."
    if is_user_key_registered(key):
        return False, key, f"Error: Key '{key}' already exists in user_db."

    _write_user_meta(key, profile=profile)
    return True, key, f"Added user key **`{key}`** to `user_db`."


def reset_user_key_data(user_key: str) -> None:
    key = normalize_user_key(user_key)
    if not key or is_admin_key(key):
        return

    clear_user_session_state(key, delete_turns_file=True)


def delete_user_key(user_key: Optional[str]) -> tuple[bool, str, str]:
    key = normalize_user_key(user_key)
    if not key:
        return False, "", "Error: Please select a participant key to delete."
    if is_admin_key(key):
        return False, key, "Error: 'admin' cannot be deleted."
    if not is_user_key_registered(key):
        return False, key, f"Error: Key '{key}' is not registered in user_db."

    clear_user_session_state(key, delete_turns_file=False)
    clear_questionnaire_state(key, delete_file=False)

    target_dir = user_dir(key)
    if target_dir.exists():
        def _on_rm_error(func, target, exc_info):
            print(f"[ADMIN_MGR] failed to remove {target}: {exc_info[1]}", flush=True)

        shutil.rmtree(target_dir, onerror=_on_rm_error)

    return True, key, f"Deleted user key **`{key}`** and removed its folder from `user_db`."


def admin_prompt_reset_key(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        return (
            gr.update(visible=False),
            "Select a participant key to reset.",
            "",
            "",
        )
    msg = f"⚠️ Confirm **Reset** for key **`{key}`** (clears turns, scores, audio, features, and active lease)?"
    return (
        gr.update(visible=True),
        msg,
        "reset",
        key,
    )


def admin_prompt_delete_user(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        return (
            gr.update(visible=False),
            "Select a participant key to delete.",
            "",
            "",
        )
    msg = f"⚠️ Confirm **Delete** for key **`{key}`** (permanently removes its `user_db` folder)?"
    return (
        gr.update(visible=True),
        msg,
        "delete",
        key,
    )


def admin_cancel_confirm():
    return (
        gr.update(visible=False),
        "",
        "",
        "",
    )


def admin_execute_confirmed_action(action: Optional[str], target_key: Optional[str]):
    act = (action or "").strip().lower()
    key = normalize_user_key(target_key)
    if act == "reset":
        stats_md, rows, dd_upd, status_msg, p_md, q_md, h_md = admin_reset_key(key)
    elif act == "delete":
        stats_md, rows, dd_upd, status_msg, p_md, q_md, h_md = admin_delete_user(key)
    else:
        stats_md, rows, dd_upd, status_msg, p_md, q_md, h_md = admin_refresh_console(key)
    return (
        stats_md,
        rows,
        dd_upd,
        status_msg,
        p_md,
        q_md,
        h_md,
        gr.update(visible=False),
        "",
        "",
        "",
    )


def build_admin_user_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    now_ts = time.monotonic()
    for k in list_all_user_keys():
        u_status = get_user_status(k)
        q_state = load_questionnaire_state(k)
        lang = get_key_language(k, default="en")
        q_status = (
            "Completed"
            if (q_state and q_state.get("completed"))
            else ("In Progress" if q_state else "Not Started")
        )
        turns_count = len(get_or_load_key_history(k))
        dot = "🟢" if is_user_online(k, now=now_ts) else "⚪"
        rows.append([
            f"{dot} {k}",
            lang,
            q_status,
            str(turns_count),
            u_status,
        ])
    return rows


def build_admin_completion_stats_markdown() -> str:
    completed_total = 0
    completed_en = 0
    completed_zh = 0
    for k in list_all_user_keys():
        if get_user_status(k) != "completed":
            continue
        completed_total += 1
        lang = (get_key_language(k, default="en") or "en").strip().lower()
        if lang.startswith("zh") or "中文" in lang:
            completed_zh += 1
        else:
            completed_en += 1
    return f"### **Completed Users:** `{completed_total}` (`en`: `{completed_en}`, `zh`: `{completed_zh}`)"


def admin_refresh_updates(preferred_key: Optional[str] = None):
    keys = list_all_user_keys()
    rows = build_admin_user_rows()
    selected = preferred_key if (preferred_key in keys) else (keys[0] if keys else None)
    return (
        rows,
        gr.update(choices=keys, value=selected, interactive=bool(keys)),
    )


def _load_latest_predicted_ocean(user_key: str) -> dict[str, dict[str, float]]:
    key = normalize_user_key(user_key)
    if not key:
        return {}
    scores_path = user_log_path(key, "scores.jsonl")
    if not scores_path.exists():
        return {}
    latest_preds: dict[str, dict[str, float]] = {}
    with scores_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            preds = item.get("predictions") if isinstance(item, dict) else None
            if isinstance(preds, dict) and preds:
                latest_preds = preds
    return latest_preds


def _format_ocean_inline(scores: Optional[dict]) -> str:
    if not isinstance(scores, dict) or not scores:
        return "-"
    return ", ".join(
        f"`{trait[0].upper()}={float(scores[trait]):.2f}`"
        for trait in OCEAN_COLS
        if trait in scores and scores[trait] is not None
    ) or "-"


def admin_view_profile(target_key: Optional[str]) -> str:
    key = normalize_user_key(target_key)
    if not key:
        return "Select a participant key to view its profile."

    u_status = get_user_status(key)
    q_state = load_questionnaire_state(key)
    lang = get_key_language(k := key, default="en")
    voice_gender = get_key_voice_gender(key, default="male")
    completed = bool(q_state and q_state.get("completed"))
    q_status = "Completed" if completed else ("In Progress" if q_state else "Not Started")
    turns_count = len(get_or_load_key_history(key))
    ocean = get_ocean_display_map(q_state)

    meta_path = _user_meta_file_path(key)
    created_at = "-"
    meta: dict = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
                if meta.get("created_at"):
                    created_at = str(meta["created_at"])
        except (OSError, json.JSONDecodeError):
            meta = {}

    profile = meta.get("profile") if isinstance(meta, dict) and isinstance(meta.get("profile"), dict) else {}
    age_val = profile.get("age") or "prefer_not_to_say"
    race_val = profile.get("race") or "prefer_not_to_say"
    edu_val = profile.get("education_level") or "prefer_not_to_say"
    occ_val = profile.get("occupation") or "prefer_not_to_say"
    consent = meta.get("consent") if isinstance(meta, dict) and isinstance(meta.get("consent"), dict) else {}
    consent_line = (
        f"`{consent.get('version', 'v1.0')}` ({consent.get('language', '-')}, `{consent.get('accepted_at', '-')}`)"
        if consent.get("accepted")
        else "`not accepted`"
    )

    latest_preds = _load_latest_predicted_ocean(key)
    mirror_line = _format_ocean_inline(latest_preds.get("mirrornet"))
    lgbm_line = _format_ocean_inline(latest_preds.get("unimodal_acoustic_lgbm"))

    lines = [
        f"### Profile — `{key}`",
        f"- **User Status:** `{u_status}`",
        f"- **Created At:** `{created_at}`",
        f"- **Demographics:** age=`{age_val}`, race=`{race_val}`, edu=`{edu_val}`, occupation=`{occ_val}`",
        f"- **Language:** `{lang}`",
        f"- **Consent:** {consent_line}",
        f"- **BFI-44 Status:** `{q_status}`",
        f"- **OCEAN (0–1):** " + ", ".join(f"`{trait[0].upper()}={ocean[trait]}`" for trait in OCEAN_COLS),
        f"- **Voice:** `{voice_gender}` (`{voice_gender_to_live_name(voice_gender)}`)",
        f"- **Conversation Turns:** `{turns_count}`",
        f"- **Latest Pred OCEAN (MirrorNet):** {mirror_line}",
        f"- **Latest Pred OCEAN (Acoustic LGBM):** {lgbm_line}",
    ]
    return "\n".join(lines)


def admin_view_questionnaire(target_key: Optional[str]) -> str:
    key = normalize_user_key(target_key)
    if not key:
        return "Select a participant key to view its questionnaire answers."

    q_state = load_questionnaire_state(key)
    if not q_state:
        return f"### Questionnaire — `{key}`\nNo questionnaire record found for this key."

    lang = q_state.get("language") or "en"
    ratings = pad_ratings(q_state.get("answers"))
    qs = questions_for_lang(lang)
    choices = choices_for_lang(lang)

    lines = []

    for i in range(NUM_QUESTIONS):
        val = ratings[i]
        label_str = choices[val - 1] if isinstance(val, int) and 1 <= val <= 5 else "Unanswered"
        lines.append(f"**{qs[i]}**  \nAnswer: `{label_str}`")
    return "\n\n".join(lines)


def admin_view_history(target_key: Optional[str]) -> str:
    key = normalize_user_key(target_key)
    if not key:
        return "Select a participant key to view its conversation history."

    turns = get_or_load_key_history(key)
    if not turns:
        return f"### Conversation History — `{key}`\nNo conversation history found for this key."

    snap = get_stage_progress_snapshot(key)
    stage_label = str(snap.get("stage") or "")
    total_audio_sec = snap.get("total_audio_sec")
    rem_min_turns = snap.get("rem_min_turns")
    rem_target_audio = snap.get("rem_target_audio_sec")
    rem_max_turns = snap.get("rem_max_turn")
    rem_min_audio = snap.get("rem_min_audio_sec")
    min_turns_str = "-" if rem_min_turns is None else str(max(0, int(rem_min_turns)))
    target_audio_str = "-" if rem_target_audio is None else f"{max(0.0, float(rem_target_audio)):.1f}"
    max_turns_str = "-" if rem_max_turns is None else str(max(0, int(rem_max_turns)))
    min_audio_str = "-" if rem_min_audio is None else f"{max(0.0, float(rem_min_audio)):.1f}"
    lines = [
        f"### Conversation History `{key}` — (`{len(turns)}` / `{total_audio_sec} s`)",
        (
            f"> - **Current Test Stage:** `{stage_label}`\n"      
            f"> - **Min Turns / Max Audio:** `{min_turns_str}` / `{target_audio_str} s`\n"
            f"> - **Max Turns / Min Audio:** `{max_turns_str}` / `{min_audio_str} s`"
        ),
        "---",
    ]

    for idx, turn in enumerate(turns, start=1):
        u_t = (turn.get("user_text") or "").strip() or "[no transcript]"
        b_t = (turn.get("bot_text") or "").strip() or "[no response text]"
        stage = turn.get("stage") or ""
        lines.append(f"**Turn {idx}** ({stage})  \n- **User:** {u_t}  \n- **Assistant:** {b_t}")
    return "\n\n".join(lines)


def admin_load_key_details(target_key: Optional[str]) -> tuple[str, str, str]:
    return (
        admin_view_profile(target_key),
        admin_view_questionnaire(target_key),
        admin_view_history(target_key),
    )


def admin_refresh_console(current_target_key: Optional[str]):
    preferred = normalize_user_key(current_target_key) or None
    rows, dd_upd = admin_refresh_updates(preferred_key=preferred)
    stats_md = build_admin_completion_stats_markdown()
    selected_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    profile_md, q_md, hist_md = admin_load_key_details(selected_key)
    status_msg = "Refreshed registered keys, profiles, BFI-44 responses, and conversation history."
    return (
        stats_md,
        rows,
        dd_upd,
        status_msg,
        profile_md,
        q_md,
        hist_md,
    )


def admin_add_user_key(new_raw_key: Optional[str], current_target_key: Optional[str]):
    ok, key, msg = register_user_key(new_raw_key)
    preferred = key if ok else normalize_user_key(current_target_key) or None
    rows, dd_upd = admin_refresh_updates(preferred_key=preferred)
    stats_md = build_admin_completion_stats_markdown()
    selected_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    profile_md, q_md, hist_md = admin_load_key_details(selected_key)
    next_box_val = "" if ok else (new_raw_key or "")
    return (
        stats_md,
        rows,
        dd_upd,
        msg,
        profile_md,
        q_md,
        hist_md,
        next_box_val,
    )


def admin_reset_key(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        rows, dd_upd = admin_refresh_updates()
        return (
            build_admin_completion_stats_markdown(),
            rows,
            dd_upd,
            "Select a participant key to reset.",
            "No key selected.",
            "No key selected.",
            "No key selected.",
        )

    reset_user_key_data(key)
    rows, dd_upd = admin_refresh_updates(preferred_key=key)
    stats_md = build_admin_completion_stats_markdown()
    next_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    profile_md, q_md, hist_md = admin_load_key_details(next_key)
    return (
        stats_md,
        rows,
        dd_upd,
        f"Conversation history, and active lease for key **`{key}`** have been reset.",
        profile_md,
        q_md,
        hist_md,
    )


def admin_delete_user(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        rows, dd_upd = admin_refresh_updates()
        return (
            build_admin_completion_stats_markdown(),
            rows,
            dd_upd,
            "Select a participant key to delete.",
            "No key selected.",
            "No key selected.",
            "No key selected.",
        )

    _ok, _norm_key, msg = delete_user_key(key)
    rows, dd_upd = admin_refresh_updates()
    stats_md = build_admin_completion_stats_markdown()
    next_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    profile_md, q_md, hist_md = admin_load_key_details(next_key)
    return (
        stats_md,
        rows,
        dd_upd,
        msg,
        profile_md,
        q_md,
        hist_md,
    )
