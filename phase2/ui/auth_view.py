from typing import Optional

import gradio as gr

from phase2.services.admin_manager import is_admin_key
from phase2.services.session_manager import clear_conversation_lease, normalize_user_key


def build_auth_panels():
    with gr.Column(visible=True) as init_panel:
        gr.Markdown(
            "## Welcome to MindMirror\n"
            "Enter your participant key code to continue."
        )

        init_error_box = gr.Textbox(
            label="Session Notice",
            value="",
            lines=1,
            interactive=False,
            visible=False,
        )

        user_key_box = gr.Textbox(
            label="Participant Key",
            placeholder="key",
            lines=1,
            interactive=True,
        )

        with gr.Row(equal_height=True):
            register_btn = gr.Button(
                "Register / 注册",
                variant="secondary",
                scale=1,
            )
            continue_btn = gr.Button(
                "Continue / 继续",
                variant="primary",
                scale=1,
            )

    with gr.Column(visible=False) as lang_panel:
        gr.Markdown(
            "## Select Spoken Language\n"
            "Choose a language to begin the pre-conversation questionnaire."
        )

        lang_select_dd = gr.Dropdown(
            choices=["English (en)", "中文 (zh)"],
            value="English (en)",
            label="Spoken Language",
            interactive=True,
        )

        with gr.Row(equal_height=True):
            back_from_lang_btn = gr.Button(
                "Back",
                variant="secondary",
                scale=1,
            )
            start_lang_btn = gr.Button(
                "Continue",
                variant="primary",
                scale=1,
            )

    with gr.Column(visible=False) as expired_panel:
        gr.Markdown("## Session Expired")
        expired_msg_box = gr.Markdown(
            "Your session expired due to inactivity or was taken over on another device."
        )
        rejoin_btn = gr.Button("Return to Start Screen", variant="primary")

    return {
        "init_panel": init_panel,
        "user_key_box": user_key_box,
        "register_btn": register_btn,
        "continue_btn": continue_btn,
        "init_error_box": init_error_box,
        "lang_panel": lang_panel,
        "lang_select_dd": lang_select_dd,
        "back_from_lang_btn": back_from_lang_btn,
        "start_lang_btn": start_lang_btn,
        "expired_panel": expired_panel,
        "expired_msg_box": expired_msg_box,
        "rejoin_btn": rejoin_btn,
    }


def back_to_key_entry():
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # consent_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # voice_panel
        gr.update(visible=False),  # register_panel
        gr.update(visible=False),  # admin_panel
        gr.update(value="", visible=False),
    )


def return_to_start(locked_key: Optional[str], sid: Optional[str]):
    key = normalize_user_key(locked_key)
    if key and not is_admin_key(key):
        clear_conversation_lease(key, sid)
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # consent_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # voice_panel
        gr.update(visible=False),  # register_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.update(value="", visible=False),
        "",
        "",
        0,
        "--",
        False,
    )
