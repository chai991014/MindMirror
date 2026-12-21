import json
import time
from typing import Optional

import gradio as gr
from fastrtc import WebRTC

from phase1.utils import OCEAN_COLS
from phase2.core.stream_handler import (
    LiveGeminiStreamHandler,
    get_active_draft_transcript,
    get_active_user_voice_state,
)
from phase2.services.admin_manager import get_user_status
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    KEY_LEASE_TTL_SEC,
    format_messages,
    get_or_load_key_history,
    is_bot_audio_playing,
    is_lease_valid,
    new_session_id,
    normalize_user_key,
    remaining_lease_sec,
    start_conversation_lease,
    user_log_path,
)
from phase2.services.questionnaire_store import get_ocean_display_map, load_questionnaire_state


def _format_ocean_compact(scores: Optional[dict]) -> str:
    if not isinstance(scores, dict) or not scores:
        return "`O=-`, `C=-`, `E=-`, `A=-`, `N=-`"
    parts: list[str] = []
    for trait in OCEAN_COLS:
        val = scores.get(trait)
        if val is None:
            parts.append(f"`{trait[0].upper()}=-`")
        else:
            try:
                parts.append(f"`{trait[0].upper()}={float(val):.2f}`")
            except (TypeError, ValueError):
                parts.append(f"`{trait[0].upper()}=-`")
    return ", ".join(parts)


def _scores_file_signature(user_key: Optional[str]) -> tuple[int, int]:
    key = normalize_user_key(user_key)
    if not key:
        return (0, 0)
    scores_path = user_log_path(key, "scores.jsonl")
    if not scores_path.exists():
        return (0, 0)
    try:
        st = scores_path.stat()
        return (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return (0, 0)


def _load_latest_pred_ocean(user_key: str) -> tuple[Optional[dict], Optional[dict]]:
    key = normalize_user_key(user_key)
    if not key:
        return None, None
    scores_path = user_log_path(key, "scores.jsonl")
    if not scores_path.exists():
        return None, None

    latest_mirror: Optional[dict] = None
    latest_lgbm: Optional[dict] = None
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
            if not isinstance(preds, dict):
                continue
            if isinstance(preds.get("mirrornet"), dict) and preds["mirrornet"]:
                latest_mirror = preds["mirrornet"]
            if isinstance(preds.get("unimodal_acoustic_lgbm"), dict) and preds["unimodal_acoustic_lgbm"]:
                latest_lgbm = preds["unimodal_acoustic_lgbm"]
    return latest_mirror, latest_lgbm


def build_ocean_scores_markdown(user_key: Optional[str], lang_val: str = "en") -> str:
    key = normalize_user_key(user_key)
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
    q_state = load_questionnaire_state(key) if key else None
    bfi_map = get_ocean_display_map(q_state)
    bfi_str = _format_ocean_compact(bfi_map)

    mirror_pred, lgbm_pred = _load_latest_pred_ocean(key)
    mirror_str = _format_ocean_compact(mirror_pred)
    lgbm_str = _format_ocean_compact(lgbm_pred)

    if is_zh:
        return (
            f"**BFI-44 OCEAN score:** {bfi_str}  \n"
            f"**模型预测 (MirrorNet):** {mirror_str}  \n"
            f"**模型预测 (Acoustic LGBM):** {lgbm_str}"
        )
    return (
        f"**BFI-44 OCEAN score:** {bfi_str}  \n"
        f"**Model Pred (MirrorNet):** {mirror_str}  \n"
        f"**Model Pred (Acoustic LGBM):** {lgbm_str}"
    )

def sync_ocean_scores(
    locked_key: Optional[str],
    lang_val: Optional[str],
    main_ui_visible: bool,
    last_ocean_text: Optional[str] = None,
):
    if not main_ui_visible:
        return gr.skip(), gr.skip()

    key = normalize_user_key(locked_key)
    if not key:
        return gr.skip(), gr.skip()

    next_md = build_ocean_scores_markdown(key, lang_val or "en")
    if next_md == (last_ocean_text or ""):
        return gr.skip(), gr.skip()

    return next_md, next_md


def enter_conversation_updates(
    selected_key: str,
    selected_lang: str,
    selected_voice: str = "male",
):
    norm_lang = "zh" if str(selected_lang or "").strip().lower().startswith("zh") else "en"
    sid = new_session_id()
    start_conversation_lease(selected_key, sid)
    history = get_or_load_key_history(selected_key)
    messages = format_messages(selected_key, history)
    ocean_md = build_ocean_scores_markdown(selected_key, norm_lang)
    scores_sig = _scores_file_signature(selected_key)

    return (
        gr.update(value=norm_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # voice_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=True),  # main_ui
        gr.update(visible=False),  # expired_panel
        messages,
        ocean_md,
        scores_sig,
        0,
        sid,
        f"Initialized as '{selected_key}' ({norm_lang}) · Session {sid} · Prior turns: {len(history)}.",
        gr.update(value="", visible=False),
        f"{int(KEY_LEASE_TTL_SEC)}s",
        selected_voice,
    )


def voice_panel_texts(lang_val: str) -> dict:
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
    if is_zh:
        return {
            "header": "### 请选择语音音色",
            "label": "音色",
            "choices": [("男声", "male"), ("女声", "female")],
            "back": "返回",
            "continue": "继续",
        }
    return {
        "header": "### Select Mentor Voice",
        "label": "Voice",
        "choices": [("Male", "male"), ("Female", "female")],
        "back": "Back",
        "continue": "Continue",
    }


def build_voice_panel():
    t = voice_panel_texts("en")
    with gr.Column(visible=False) as voice_panel:
        voice_header_md = gr.Markdown(t["header"])
        voice_radio = gr.Radio(
            choices=t["choices"],
            value="male",
            label=t["label"],
            interactive=True,
        )
        with gr.Row():
            voice_back_btn = gr.Button(t["back"], variant="secondary", visible=False)
            voice_continue_btn = gr.Button(t["continue"], variant="primary")

    return {
        "voice_panel": voice_panel,
        "voice_header_md": voice_header_md,
        "voice_radio": voice_radio,
        "voice_back_btn": voice_back_btn,
        "voice_continue_btn": voice_continue_btn,
    }


def _render_speaking_wave_html(is_speaking: bool, rms_level: float) -> str:
    bar_count = 21
    if not is_speaking:
        level = 0
    else:
        level = max(1, min(4, int(rms_level * 4) + 1))

    active_cls = f"is-speaking level-{level}" if is_speaking else "is-idle level-0"
    mid = (bar_count - 1) / 2.0
    bar_items: list[str] = []
    for idx in range(bar_count):
        # Smoothly stagger phase from center outward so it reads like a wave
        dist = abs(idx - mid) / max(mid, 1.0)
        delay_sec = round(dist * 0.28, 3)
        bar_items.append(
            f'<span class="mm-wave-bar bar-{idx + 1}" style="animation-delay: {delay_sec}s;"></span>'
        )

    bars = "".join(bar_items)
    label = f"Speaking · RMS {int(round(rms_level * 100))}%" if is_speaking else "Ready"
    label_html = f'<span class="mm-wave-label">{label}</span>' if label else ""
    return (
        f'<div class="mm-wave-wrap {active_cls}" data-level="{level}">'
        f'<div class="mm-wave-bars">{bars}</div>'
        f"{label_html}"
        f"</div>"
    )


def sync_transcript(
    last_count: Optional[int],
    locked_key: Optional[str],
    session_id: Optional[str],
    current_messages: Optional[list[dict]],
    main_ui_visible: bool,
    current_wave_html: Optional[str] = None,
):
    idle_wave_html = _render_speaking_wave_html(False, 0.0)

    if not main_ui_visible:
        return (
            gr.skip(),
            (last_count if isinstance(last_count, int) else 0),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    prev_count = last_count if isinstance(last_count, int) else 0
    raw_sid = session_id() if callable(session_id) else session_id
    sid = str(raw_sid or "").strip()
    if not sid:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    key = normalize_user_key(locked_key)

    status_now = get_user_status(key) if key else ""
    lease_now = ACTIVE_KEY_LEASES.get(key)
    if status_now == "completed" or (isinstance(lease_now, dict) and lease_now.get("session_id") != sid):
        print(
            f"[SYNC_DBG] key={key} sid={sid} main_ui_visible={main_ui_visible} "
            f"status={status_now!r} lease={lease_now} prev_count={prev_count}",
            flush=True,
        )

    if key and get_user_status(key) == "completed":
        print(
            f"[COMPLETED_RETURN] key={key} sid={sid} main_ui_visible={main_ui_visible} lease_before={lease_now}",
            flush=True,
        )
        ACTIVE_KEY_LEASES.pop(key, None)
        reason_text = f"Session `{sid}` for key **`{key}`** has been completed."
        print(
            f"[COMPLETED_TRIGGER] key={key} sid={sid}",
            flush=True,
        )
        return (
            gr.skip(),
            prev_count,
            f"Session {sid} for key '{key}' is no longer active.",
            gr.update(visible=False),
            gr.update(visible=True),
            reason_text,
            "0s (Completed)",
            idle_wave_html,
        )

    lease_info = ACTIVE_KEY_LEASES.get(key)
    if not isinstance(lease_info, dict) or lease_info.get("session_id") != sid:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    rem = remaining_lease_sec(key, sid)
    valid = is_lease_valid(key, sid)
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
            f"[EXPIRY_TRIGGER] key={key} sid={sid} taken_over={taken_over}",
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
            idle_wave_html,
        )

    now_ts = time.monotonic()
    playing_now = is_bot_audio_playing(key, now_ts)
    countdown_text = f"{rem}s (Playing)" if playing_now else f"{rem}s"

    is_speaking, rms_level = get_active_user_voice_state(key, sid)
    wave_html = _render_speaking_wave_html(is_speaking, rms_level)
    wave_out = gr.skip() if current_wave_html == wave_html else wave_html

    history = get_or_load_key_history(key)
    raw_draft_user, raw_draft_bot, awaiting_greeting = get_active_draft_transcript(key, sid)
    draft_user = raw_draft_user.lstrip()
    draft_bot = raw_draft_bot.lstrip()

    messages = format_messages(key, history)
    if draft_user.strip():
        messages.append({"role": "user", "content": f"[{key}] {draft_user} …"})
    elif awaiting_greeting and draft_bot.strip():
        messages.append({"role": "user", "content": f"[{key}] [Greeting]"})
    if draft_bot.strip():
        messages.append({"role": "assistant", "content": f"{draft_bot} …"})

    if current_messages == messages and len(history) == prev_count:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), countdown_text, wave_out

    has_draft = bool(draft_user.strip() or draft_bot.strip())
    status_text = (
        f"User '{key}' · Session {sid} · Completed turns: {len(history)} · Streaming..."
        if has_draft
        else f"User '{key}' · Session {sid} · Completed turns: {len(history)}"
    )

    return (
        messages,
        len(history),
        status_text,
        gr.update(visible=True),
        gr.update(visible=False),
        gr.skip(),
        countdown_text,
        wave_out,
    )


def build_conversation_panel(handler: LiveGeminiStreamHandler):
    with gr.Column(visible=False) as main_ui:
        with gr.Row(visible=False):
            lang_dd = gr.Dropdown(
                choices=["en", "zh"],
                value="en",
                label="Language",
                allow_custom_value=True,
                interactive=False,
            )
            locked_key_box = gr.Textbox(
                label="Key",
                value="",
                interactive=False,
            )
            expiry_countdown_box = gr.Textbox(
                label="Session Expiry Countdown",
                value="--",
                interactive=False,
            )

        with gr.Row(visible=False):
            status_box = gr.Textbox(
                label="Status",
                value="Waiting for initialization...",
                interactive=False,
            )

        ocean_scores_md = gr.Markdown(
            value=build_ocean_scores_markdown("", "en"),
            elem_id="ocean-scores-bar",
        )

        chatbot = gr.Chatbot(
            label="Conversation History",
            height=300,
            type="messages",
            allow_tags=False,
            autoscroll=True,
            elem_id="chat-history",
        )

        gr.Markdown("<div style='text-align: center;'><strong>Input Mic Audio Wave</strong></div>")

        speaking_wave = gr.HTML(
            value=_render_speaking_wave_html(False, 0.0),
            elem_id="speaking-wave",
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

    return {
        "main_ui": main_ui,
        "lang_dd": lang_dd,
        "locked_key_box": locked_key_box,
        "expiry_countdown_box": expiry_countdown_box,
        "status_box": status_box,
        "ocean_scores_md": ocean_scores_md,
        "webrtc": webrtc,
        "speaking_wave": speaking_wave,
        "chatbot": chatbot,
        "handler": handler,
    }
