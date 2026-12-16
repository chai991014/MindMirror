import time
from typing import Optional

import gradio as gr
from fastrtc import WebRTC

from dialogue_engine import LiveAudioEngine
from session_manager import (
    ACTIVE_KEY_LEASES,
    KEY_LEASE_TTL_SEC,
    format_messages,
    get_last_history_language,
    get_or_load_key_history,
    is_bot_audio_playing,
    is_lease_valid,
    new_session_id,
    normalize_user_key,
    prune_expired_leases,
    remaining_lease_sec,
    set_bot_playing_state,
)
from stream_handler import LiveGeminiStreamHandler, MAX_CONCURRENT_SESSIONS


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
    ui_empty = not current_messages
    if len(history) == prev_count and not ui_empty:
        return gr.skip(), prev_count, gr.skip(), gr.skip(), gr.skip(), gr.skip(), countdown_text

    messages = format_messages(key, history)
    return (
        messages,
        len(history),
        f"User '{key}' · Session {sid} · Completed turns: {len(history)}",
        gr.update(visible=True),
        gr.update(visible=False),
        gr.skip(),
        countdown_text,
    )


def _start_session_with_key_and_lang(selected_key: str, selected_lang: str, history: list[dict]):
    norm_lang = "zh" if str(selected_lang or "").strip().lower().startswith("zh") else "en"
    now = time.monotonic()
    sid = new_session_id()
    ACTIVE_KEY_LEASES[selected_key] = {"session_id": sid, "last_seen": now}
    messages = format_messages(selected_key, history)

    return (
        gr.update(value=norm_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=True),   # main_ui
        gr.update(visible=False),  # expired_panel
        messages,
        0,
        sid,
        f"Initialized as '{selected_key}' ({norm_lang}) · Session {sid} · Prior turns: {len(history)}.",
        gr.update(value="", visible=False),
        f"{int(KEY_LEASE_TTL_SEC)}s",
    )


def continue_with_key(raw_user_key: str):
    selected_key = normalize_user_key(raw_user_key)

    if not selected_key:
        err_msg = "Error: Please enter a key code before continuing."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            gr.update(value=err_msg, visible=True),
            gr.skip(),
        )

    now = time.monotonic()
    prune_expired_leases(now)
    existing = ACTIVE_KEY_LEASES.get(selected_key)
    if existing:
        existing_sid = existing.get("session_id", "active")
        err_msg = f"Error: Key '{selected_key}' is currently active on another device (Session {existing_sid})."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            gr.update(value=err_msg, visible=True),
            gr.skip(),
        )

    history = get_or_load_key_history(selected_key)
    if history:
        prior_lang = get_last_history_language(selected_key, default="en")
        return _start_session_with_key_and_lang(selected_key, prior_lang, history)

    return (
        gr.skip(),
        gr.skip(),
        gr.update(visible=False),  # init_panel
        gr.update(visible=True),   # lang_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.update(value="", visible=False),
        gr.skip(),
    )


def initialize_new_user_session(choice: Optional[str], raw_user_key: str):
    raw_choice = str(choice or "").strip().lower()
    selected_lang = "zh" if ("zh" in raw_choice or "中文" in raw_choice) else "en"
    selected_key = normalize_user_key(raw_user_key)

    if not selected_key:
        err_msg = "Error: Please enter a key code before starting a session."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            gr.update(value=err_msg, visible=True),
            gr.skip(),
        )

    now = time.monotonic()
    prune_expired_leases(now)
    existing = ACTIVE_KEY_LEASES.get(selected_key)
    if existing:
        existing_sid = existing.get("session_id", "active")
        err_msg = f"Error: Key '{selected_key}' is currently active on another device (Session {existing_sid})."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            gr.update(value=err_msg, visible=True),
            gr.skip(),
        )

    history = get_or_load_key_history(selected_key)
    if history:
        prior_lang = get_last_history_language(selected_key, default=selected_lang)
        return _start_session_with_key_and_lang(selected_key, prior_lang, history)

    return _start_session_with_key_and_lang(selected_key, selected_lang, history)


def back_to_key_entry():
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(value="", visible=False),
    )


def return_to_start(locked_key: Optional[str], sid: Optional[str]):
    key = normalize_user_key(locked_key)
    if not key:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )
    clean_sid = str(sid or "").strip()
    current = ACTIVE_KEY_LEASES.get(key)
    if isinstance(current, dict) and (not clean_sid or current.get("session_id") == clean_sid):
        ACTIVE_KEY_LEASES.pop(key, None)
    set_bot_playing_state(key, False)
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.update(value="", visible=False),
        "",
        "",
        0,
        "--",
    )


def build_ui(
    custom_css: str = "",
    engine: Optional[LiveAudioEngine] = None,
) -> gr.Blocks:
    handler = LiveGeminiStreamHandler(engine=engine)
    blocks_kwargs = {"title": "MindMirror"}
    if custom_css:
        blocks_kwargs["css"] = custom_css

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# MindMirror")
        gr.Markdown("---")

        rendered_count_state = gr.State(0)
        session_id_state = gr.State(new_session_id())

        with gr.Column(visible=True) as init_panel:
            gr.Markdown(
                "## Welcome to MindMirror\n"
                "Enter your participant key code to continue."
            )

            user_key_box = gr.Textbox(
                label="Participant Key",
                placeholder="key",
                lines=1,
                interactive=True,
            )

            continue_btn = gr.Button(
                "Continue",
                variant="primary",
            )

            init_error_box = gr.Textbox(
                label="Session Notice",
                value="",
                lines=1,
                interactive=False,
                visible=False,
            )

        with gr.Column(visible=False) as lang_panel:
            gr.Markdown(
                "## Select Spoken Language\n"
            )

            lang_select_dd = gr.Dropdown(
                choices=["English (en)", "中文 (zh)"],
                value="English (en)",
                label="Spoken Language",
                interactive=True,
            )

            with gr.Row(equal_height=True):
                start_lang_btn = gr.Button(
                    "Continue",
                    variant="primary",
                    scale=1,
                )
                back_btn = gr.Button(
                    "Back",
                    variant="secondary",
                    scale=1,
                )

        with gr.Column(visible=False) as expired_panel:
            gr.Markdown("## Session Expired")
            expired_msg_box = gr.Markdown(
                "Your session expired due to inactivity or was taken over on another device."
            )
            rejoin_btn = gr.Button("Return to Start Screen", variant="primary")

        with gr.Column(visible=False) as main_ui:
            with gr.Row(visible=True):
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

            with gr.Row(visible=True):
                status_box = gr.Textbox(
                    label="Status",
                    value="Waiting for initialization...",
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
            lang_panel,
            main_ui,
            expired_panel,
            chatbot,
            rendered_count_state,
            session_id_state,
            status_box,
            init_error_box,
            expiry_countdown_box,
        ]

        continue_btn.click(
            fn=continue_with_key,
            inputs=[user_key_box],
            outputs=init_outputs,
            queue=False,
        )

        start_lang_btn.click(
            fn=initialize_new_user_session,
            inputs=[lang_select_dd, user_key_box],
            outputs=init_outputs,
            queue=False,
        )

        back_btn.click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[init_panel, lang_panel, init_error_box],
            queue=False,
        )

        rejoin_btn.click(
            fn=return_to_start,
            inputs=[locked_key_box, session_id_state],
            outputs=[
                init_panel,
                lang_panel,
                main_ui,
                expired_panel,
                init_error_box,
                user_key_box,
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
