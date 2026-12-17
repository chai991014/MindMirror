import time
from typing import Optional

import gradio as gr
from fastrtc import WebRTC

from phase2.core.stream_handler import (
    LiveGeminiStreamHandler,
    get_active_draft_transcript,
)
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
)


def enter_conversation_updates(selected_key: str, selected_lang: str):
    norm_lang = "zh" if str(selected_lang or "").strip().lower().startswith("zh") else "en"
    sid = new_session_id()
    start_conversation_lease(selected_key, sid)
    history = get_or_load_key_history(selected_key)
    messages = format_messages(selected_key, history)

    return (
        gr.update(value=norm_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=True),   # main_ui
        gr.update(visible=False),  # expired_panel
        messages,
        0,
        sid,
        f"Initialized as '{selected_key}' ({norm_lang}) · Session {sid} · Prior turns: {len(history)}.",
        gr.update(value="", visible=False),
        f"{int(KEY_LEASE_TTL_SEC)}s",
    )


def sync_transcript(
    last_count: Optional[int],
    locked_key: Optional[str],
    session_id: Optional[str],
    current_messages: Optional[list[dict]],
    main_ui_visible: bool,
):
    if not main_ui_visible:
        return (
            gr.skip(),
            (last_count if isinstance(last_count, int) else 0),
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
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    key = normalize_user_key(locked_key)
    lease_info = ACTIVE_KEY_LEASES.get(key)
    if not isinstance(lease_info, dict) or lease_info.get("session_id") != sid:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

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
        )

    now_ts = time.monotonic()
    playing_now = is_bot_audio_playing(key, now_ts)
    countdown_text = f"{rem}s (Playing)" if playing_now else f"{rem}s"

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
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), countdown_text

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

        chatbot = gr.Chatbot(
            label="Conversation History",
            height=300,
            type="messages",
            allow_tags=False,
            autoscroll=False,
            elem_id="chat-history",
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
        "webrtc": webrtc,
        "chatbot": chatbot,
        "handler": handler,
    }
