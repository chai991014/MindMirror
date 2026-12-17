import time
from typing import Optional

import gradio as gr

from phase2.core.dialogue_engine import LiveAudioEngine
from phase2.core.stream_handler import LiveGeminiStreamHandler, MAX_CONCURRENT_SESSIONS
from phase2.services.admin_manager import (
    is_admin_key,
    get_admin_key,
    admin_add_user_key,
    admin_delete_user,
    admin_load_key_details,
    admin_refresh_console,
    admin_refresh_updates,
    admin_reset_key,
    is_user_key_registered,
)
from phase2.services.questionnaire_store import (
    NUM_QUESTIONS,
    has_any_answer,
    load_questionnaire_state,
    pad_ratings,
    save_questionnaire_state,
    unanswered_indices,
)
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    new_session_id,
    normalize_user_key,
    prune_expired_leases,
)
from phase2.ui.admin_view import build_admin_panel
from phase2.ui.auth_view import back_to_key_entry, build_auth_panels, return_to_start
from phase2.ui.conversation_view import (
    build_conversation_panel,
    enter_conversation_updates,
    sync_transcript,
)
from phase2.ui.questionnaire_view import (
    build_questionnaire_panel,
    build_questionnaire_status,
    open_questionnaire_updates,
    save_questionnaire_progress,
)


def continue_with_key(raw_user_key: str):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)
    no_q_skip = tuple(gr.skip() for _ in range(NUM_QUESTIONS))
    no_admin_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip())

    if not selected_key:
        err_msg = "Error: Please enter a key code before continuing."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
        )

    if is_admin_key(selected_key):
        rows, dd_upd = admin_refresh_updates()
        first_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
        q_md, hist_md = admin_load_key_details(first_key)
        return (
            gr.skip(),
            gr.update(value=get_admin_key(), interactive=False),
            gr.update(visible=False),  # init_panel
            gr.update(visible=False),  # lang_panel
            gr.update(visible=False),  # questionnaire_panel
            gr.update(visible=True),   # admin_panel
            gr.update(visible=False),  # main_ui
            gr.update(visible=False),  # expired_panel
            gr.skip(),
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            rows,
            dd_upd,
            q_md,
            hist_md,
        )

    if not is_user_key_registered(selected_key):
        err_msg = f"Error: Key '{selected_key}' is not registered in user_db."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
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
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
        )

    q_state = load_questionnaire_state(selected_key)
    saved_ratings = pad_ratings(q_state.get("answers") if q_state else [])

    if q_state is None or (not q_state.get("completed") and not has_any_answer(saved_ratings)):
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=False),  # init_panel
            gr.update(visible=True),   # lang_panel
            gr.update(visible=False),  # questionnaire_panel
            gr.update(visible=False),  # admin_panel
            gr.update(visible=False),  # main_ui
            gr.update(visible=False),  # expired_panel
            gr.skip(),
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
        )

    saved_lang = q_state.get("language") or "en"

    if q_state.get("completed") and not unanswered_indices(saved_ratings):
        conv = enter_conversation_updates(selected_key, saved_lang)
        return (
            conv[0],
            conv[1],
            conv[2],
            conv[3],
            conv[4],
            conv[5],
            conv[6],
            conv[7],
            gr.skip(),
            conv[12],
            conv[11],
            conv[8],
            conv[9],
            conv[10],
            conv[13],
            True,
            *no_q_skip,
            *no_admin_skip,
        )

    q_ui = open_questionnaire_updates(
        selected_key,
        saved_lang,
        saved_ratings,
        note="Previous incomplete ratings loaded." if saved_lang == "en" else "已载入你上次未完成的评分作答。",
    )
    return (
        q_ui[0],
        q_ui[1],
        q_ui[2],
        q_ui[3],
        q_ui[4],
        q_ui[5],
        q_ui[6],
        q_ui[7],
        q_ui[8],
        q_ui[9],
        *no_conv_skip,
        *q_ui[10:],
        *no_admin_skip,
    )


def select_language_for_questionnaire(choice: Optional[str], raw_user_key: str):
    raw_choice = str(choice or "").strip().lower()
    selected_lang = "zh" if ("zh" in raw_choice or "中文" in raw_choice) else "en"
    selected_key = normalize_user_key(raw_user_key)
    no_q_skip = tuple(gr.skip() for _ in range(NUM_QUESTIONS))

    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Please enter a registered participant key code before selecting a language."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_q_skip,
        )

    existing_state = load_questionnaire_state(selected_key)
    ratings = pad_ratings(existing_state.get("answers") if existing_state else [])
    save_questionnaire_state(selected_key, selected_lang, ratings, completed=False)

    q_ui = open_questionnaire_updates(selected_key, selected_lang, ratings)
    return (
        q_ui[0],
        q_ui[1],
        q_ui[2],
        q_ui[3],
        q_ui[4],
        q_ui[5],
        q_ui[6],
        q_ui[7],
        q_ui[8],
        q_ui[9],
        *q_ui[10:],
    )


def complete_questionnaire_and_continue(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)

    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Missing or unregistered participant key."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            err_msg,
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
        )

    ratings = pad_ratings(list(answers))
    missing = unanswered_indices(ratings)
    if missing:
        save_questionnaire_state(selected_key, lang_val, ratings, completed=False)
        status_md = build_questionnaire_status(lang_val, ratings)
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            status_md,
            gr.skip(),
            *no_conv_skip,
        )

    save_questionnaire_state(selected_key, lang_val, ratings, completed=True)
    conv = enter_conversation_updates(selected_key, lang_val)
    return (
        conv[0],
        conv[1],
        conv[2],
        conv[3],
        conv[4],
        conv[5],
        conv[6],
        conv[7],
        gr.skip(),
        conv[12],
        conv[11],
        conv[8],
        conv[9],
        conv[10],
        conv[13],
        True,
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
        main_ui_visible_state = gr.State(False)

        auth = build_auth_panels()
        admin = build_admin_panel()
        quest = build_questionnaire_panel()
        conv = build_conversation_panel(handler)

        q_boxes = quest["q_boxes"]

        admin["admin_add_key_btn"].click(
            fn=admin_add_user_key,
            inputs=[admin["admin_add_key_box"], admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
                admin["admin_add_key_box"],
            ],
            queue=False,
        )

        admin["admin_target_key_dd"].change(
            fn=admin_load_key_details,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[admin["admin_q_md"], admin["admin_hist_md"]],
            queue=False,
        )

        admin["admin_refresh_btn"].click(
            fn=admin_refresh_console,
            inputs=[admin["admin_target_key_dd"]],
            outputs=[
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_status_md"],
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
                quest["questionnaire_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        auth["continue_btn"].click(
            fn=continue_with_key,
            inputs=[auth["user_key_box"]],
            outputs=[
                conv["lang_dd"],
                conv["locked_key_box"],
                auth["init_panel"],
                auth["lang_panel"],
                quest["questionnaire_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_status_md"],
                auth["init_error_box"],
                conv["status_box"],
                conv["chatbot"],
                rendered_count_state,
                session_id_state,
                conv["expiry_countdown_box"],
                main_ui_visible_state,
                *q_boxes,
                admin["admin_users_table"],
                admin["admin_target_key_dd"],
                admin["admin_q_md"],
                admin["admin_hist_md"],
            ],
            queue=False,
        )

        auth["start_lang_btn"].click(
            fn=select_language_for_questionnaire,
            inputs=[auth["lang_select_dd"], auth["user_key_box"]],
            outputs=[
                conv["lang_dd"],
                conv["locked_key_box"],
                auth["init_panel"],
                auth["lang_panel"],
                quest["questionnaire_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_status_md"],
                auth["init_error_box"],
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
                quest["questionnaire_panel"],
                admin["admin_panel"],
                auth["init_error_box"],
            ],
            queue=False,
        )

        for radio in q_boxes:
            radio.input(
                fn=save_questionnaire_progress,
                inputs=[auth["user_key_box"], conv["lang_dd"], *q_boxes],
                outputs=[quest["q_status_md"]],
                queue=False,
            )

        quest["submit_q_btn"].click(
            fn=complete_questionnaire_and_continue,
            inputs=[auth["user_key_box"], conv["lang_dd"], *q_boxes],
            outputs=[
                conv["lang_dd"],
                conv["locked_key_box"],
                auth["init_panel"],
                auth["lang_panel"],
                quest["questionnaire_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                quest["q_status_md"],
                auth["init_error_box"],
                conv["status_box"],
                conv["chatbot"],
                rendered_count_state,
                session_id_state,
                conv["expiry_countdown_box"],
                main_ui_visible_state,
            ],
            queue=False,
        )

        auth["rejoin_btn"].click(
            fn=return_to_start,
            inputs=[conv["locked_key_box"], session_id_state],
            outputs=[
                auth["init_panel"],
                auth["lang_panel"],
                quest["questionnaire_panel"],
                admin["admin_panel"],
                conv["main_ui"],
                auth["expired_panel"],
                auth["init_error_box"],
                auth["user_key_box"],
                session_id_state,
                rendered_count_state,
                conv["expiry_countdown_box"],
                main_ui_visible_state,
            ],
            queue=False,
        )

        timer = gr.Timer(2.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[
                rendered_count_state,
                conv["locked_key_box"],
                session_id_state,
                conv["chatbot"],
                main_ui_visible_state,
            ],
            outputs=[
                conv["chatbot"],
                rendered_count_state,
                conv["status_box"],
                conv["main_ui"],
                auth["expired_panel"],
                auth["expired_msg_box"],
                conv["expiry_countdown_box"],
            ],
            queue=False,
        )

        conv["webrtc"].stream(
            fn=handler,
            inputs=[conv["webrtc"], conv["lang_dd"], conv["locked_key_box"], session_id_state],
            outputs=[conv["webrtc"]],
            concurrency_limit=MAX_CONCURRENT_SESSIONS,
            send_input_on="change",
        )

    demo.queue()
    return demo
