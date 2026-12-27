import base64
from pathlib import Path
import time
from typing import Optional

import gradio as gr

from phase2.core.config import WEBRTC_STREAM_CONCURRENCY_LIMIT
from phase2.core.dialogue_engine import LiveAudioEngine
from phase2.core.stream_handler import LiveGeminiStreamHandler
from phase2.services.admin_manager import (
    admin_add_user_key,
    admin_delete_user,
    admin_load_key_details,
    admin_refresh_console,
    admin_reset_key,
)
from phase2.services.session_manager import new_session_id
from phase2.ui.admin_view import build_admin_panel
from phase2.ui.auth_view import back_to_key_entry, build_auth_panels, return_to_start
from phase2.ui.controller import (
    accept_consent_and_open_questionnaire,
    complete_questionnaire_and_continue,
    confirm_voice_and_enter_chat,
    continue_with_key,
    open_registration_from_start,
    select_language_for_consent,
    submit_user_registration,
)
from phase2.ui.consent_view import build_consent_panel
from phase2.ui.conversation_view import (
    build_conversation_panel,
    refresh_ocean_on_enter,
    sync_transcript,
)
from phase2.ui.profile_view import build_profile_panel
from phase2.ui.questionnaire_view import (
    build_questionnaire_panel,
    save_questionnaire_progress,
)
from phase2.ui.register_view import build_register_panel

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"


def _favicon_data_uri() -> str:
    if not FAVICON_PATH.exists():
        return ""
    mime = "image/x-icon" if FAVICON_PATH.suffix.lower() == ".ico" else "image/png"
    b64 = base64.b64encode(FAVICON_PATH.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


BUILD_ID = str(int(time.time()))


def _build_init_client_js() -> str:
    icon_uri = _favicon_data_uri()
    favicon_branch = (
        f"""
  const href = document.querySelector('#mm-header-icon-img')?.getAttribute('src') || {icon_uri!r};
  if (href) {{
    let link = document.querySelector('link[rel="icon"]');
    if (!link) {{
      link = document.createElement('link');
      link.rel = 'icon';
      document.head.appendChild(link);
    }}
    link.href = href;
  }}"""
        if icon_uri
        else ""
    )
    return f"""
() => {{
  const buildId = {BUILD_ID!r};
  try {{
    const key = "mm_client_build_id";
    const guard = "mm_client_reloaded_for";
    const prev = sessionStorage.getItem(key);
    if (prev && prev !== buildId && sessionStorage.getItem(guard) !== buildId) {{
      sessionStorage.setItem(guard, buildId);
      sessionStorage.setItem(key, buildId);
      location.replace(location.href);
      return;
    }}
    sessionStorage.setItem(key, buildId);
  }} catch (_) {{}}
{favicon_branch}
}}
"""


def build_ui(
    custom_css: str = "",
    engine: Optional[LiveAudioEngine] = None,
) -> gr.Blocks:
    handler = LiveGeminiStreamHandler(engine=engine)
    blocks_kwargs = {
        "title": "MindMirror 心灵之镜",
        "theme":gr.themes.Glass(),
    }
    if custom_css:
        blocks_kwargs["css"] = custom_css

    icon_uri = _favicon_data_uri()
    icon_html = (
        f'<img id="mm-header-icon-img" src="{icon_uri}" alt="MindMirror icon" class="mm-title-icon" />'
        if icon_uri
        else '<span class="mm-title-emoji">🪞</span>'
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f'<div class="mm-title-row">{icon_html}<h1 class="mm-title-text">MindMirror 心灵之镜</h1></div>'
        )
        demo.load(fn=None, inputs=None, outputs=None, js=_build_init_client_js())
        gr.Markdown("---")

        rendered_count_state = gr.State(0)
        session_id_state = gr.State(new_session_id())
        main_ui_visible_state = gr.State(False)
        voice_state = gr.State("male")

        auth = build_auth_panels()
        reg = build_register_panel()
        consent = build_consent_panel()
        consent_checks = consent["consent_checks"]
        admin = build_admin_panel()
        quest = build_questionnaire_panel()
        profile = build_profile_panel()
        conv = build_conversation_panel(handler)
        last_ocean_md_state = gr.State("")
        last_stage_md_state = gr.State("")

        q_boxes = quest["q_boxes"]

        admin["admin_add_key_btn"].click(
            fn=admin_add_user_key,
            inputs=[admin["admin_add_key_box"], admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
                admin["admin_add_key_box"],
            ],
            queue=False,
        )

        admin["admin_target_key_dd"].change(
            fn=admin_load_key_details,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
            ],
            queue=False,
        )

        admin["admin_refresh_btn"].click(
            fn=admin_refresh_console,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
            ],
            queue=False,
        )

        admin["admin_reset_key_btn"].click(
            fn=admin_reset_key,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
            ],
            queue=False,
        )

        admin["admin_delete_key_btn"].click(
            fn=admin_delete_user,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
            ],
            queue=False,
        )

        admin["admin_exit_btn"].click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                reg["register_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        auth["register_btn"].click(
            fn=open_registration_from_start,
            inputs=[auth["user_key_box"]],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                admin["admin_panel"],
                reg["register_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                reg["reg_key_box"],
                reg["reg_age_dd"],
                reg["reg_race_dd"],
                reg["reg_edu_dd"],
                reg["reg_occ_dd"],
                reg["reg_status_box"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        reg["reg_back_btn"].click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                reg["register_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        reg["reg_submit_btn"].click(
            fn=submit_user_registration,
            inputs=[
                reg["reg_key_box"],
                reg["reg_age_dd"],
                reg["reg_race_dd"],
                reg["reg_edu_dd"],
                reg["reg_occ_dd"],
            ],
            outputs=[
                reg["register_panel"],
                auth["lang_panel"],
                auth["init_panel"],
                reg["reg_status_box"],
                auth["user_key_box"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        auth["continue_btn"].click(
            fn=continue_with_key,
            inputs=[auth["user_key_box"]],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_header_md"],
                quest["q_status_md"],
                auth["init_error_box"],
                conv["status_box"],
                conv["chatbot"],
                rendered_count_state,
                session_id_state,
                main_ui_visible_state,
                *q_boxes,
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_profile_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
                profile["profile_summary_md"],
                profile["voice_panel"],
                profile["profile_back_start_btn"],
                profile["voice_header_md"],
                profile["voice_radio"],
                profile["voice_back_btn"],
                profile["voice_continue_btn"],
            ],
            queue=False,
        )

        auth["start_lang_btn"].click(
            fn=select_language_for_consent,
            inputs=[auth["lang_select_dd"], auth["user_key_box"]],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                auth["init_error_box"],
                consent["consent_md"],
                *consent_checks,
                consent["consent_error_box"],
            ],
            queue=False,
        )

        consent["consent_back_btn"].click(
            fn=lambda: (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(value="", visible=False),
            ),
            inputs=None,
            outputs=[
                consent["consent_panel"],
                auth["lang_panel"],
                consent["consent_error_box"],
            ],
            queue=False,
        )

        consent["consent_agree_btn"].click(
            fn=accept_consent_and_open_questionnaire,
            inputs=[
                auth["user_key_box"],
                auth["lang_select_dd"],
                *consent_checks,
            ],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_header_md"],
                quest["q_status_md"],
                profile["profile_panel"],
                consent["consent_error_box"],
                *q_boxes,
            ],
            queue=False,
        )

        auth["back_from_lang_btn"].click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                reg["register_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        for radio in q_boxes:
            radio.input(
                fn=save_questionnaire_progress,
                inputs=[auth["user_key_box"], auth["lang_select_dd"], *q_boxes],
                outputs=[quest["q_status_md"]],
                queue=False,
            )

        quest["submit_q_btn"].click(
            fn=complete_questionnaire_and_continue,
            inputs=[auth["user_key_box"], auth["lang_select_dd"], *q_boxes],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_status_md"],
                auth["init_error_box"],
                conv["status_box"],
                conv["chatbot"],
                rendered_count_state,
                session_id_state,
                main_ui_visible_state,
                profile["profile_summary_md"],
                profile["voice_panel"],
                profile["profile_back_start_btn"],
                profile["voice_header_md"],
                profile["voice_radio"],
                profile["voice_back_btn"],
                profile["voice_continue_btn"],
            ],
            queue=False,
        )

        profile["voice_back_btn"].click(
            fn=lambda: (
                gr.update(visible=False),
                gr.update(visible=True),
            ),
            inputs=None,
            outputs=[
                profile["profile_panel"],
                quest["questionnaire_panel"],
            ],
            queue=False,
        )

        profile["profile_back_start_btn"].click(
            fn = back_to_key_entry,
            inputs = None,
            outputs = [
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                reg["register_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue = False,
        )

        profile["voice_continue_btn"].click(
            fn=confirm_voice_and_enter_chat,
            inputs=[profile["voice_radio"], auth["user_key_box"], auth["lang_select_dd"]],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                conv["chatbot"],
                rendered_count_state,
                session_id_state,
                conv["status_box"],
                auth["init_error_box"],
                main_ui_visible_state,
                voice_state,
                auth["expired_msg_box"],
            ],
            queue=False,
        )

        main_ui_visible_state.change(
            fn=refresh_ocean_on_enter,
            inputs=[
                auth["user_key_box"],
                auth["lang_select_dd"],
                main_ui_visible_state,
            ],
            outputs=[
                conv["ocean_scores_md"],
                conv["notice_md"],
                conv["stage_progress_md"],
            ],
            queue=False,
        )

        auth["rejoin_btn"].click(
            fn=return_to_start,
            inputs=[auth["user_key_box"], session_id_state],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                consent["consent_panel"],
                quest["questionnaire_panel"],
                profile["profile_panel"],
                reg["register_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                auth["init_error_box"],
                auth["user_key_box"],
                session_id_state,
                rendered_count_state,
                main_ui_visible_state,
            ],
            queue=False,
        )

        timer = gr.Timer(1.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[
                rendered_count_state,
                auth["user_key_box"],
                session_id_state,
                conv["chatbot"],
                main_ui_visible_state,
                conv["speaking_wave"],
                auth["lang_select_dd"],
                last_ocean_md_state,
                last_stage_md_state,
            ],
            outputs=[
                conv["chatbot"],
                rendered_count_state,
                conv["status_box"],
                conv["main_ui"],
                auth["expired_panel"],
                auth["expired_msg_box"],
                conv["speaking_wave"],
                conv["ocean_scores_md"],
                last_ocean_md_state,
                conv["stage_progress_md"],
                last_stage_md_state,
            ],
            queue=False,
        )

        conv["webrtc"].stream(
            fn=handler,
            inputs=[
                conv["webrtc"],
                auth["lang_select_dd"],
                auth["user_key_box"],
                session_id_state,
                voice_state,
            ],
            outputs=[conv["webrtc"]],
            concurrency_limit=WEBRTC_STREAM_CONCURRENCY_LIMIT,
            send_input_on="change",
        )

    demo.queue()
    return demo
