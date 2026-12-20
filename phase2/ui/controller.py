import time
from typing import Optional

import gradio as gr

from phase2.services.admin_manager import (
    admin_load_key_details,
    admin_refresh_updates,
    get_admin_key,
    get_key_voice_gender,
    get_user_status,
    is_admin_key,
    is_user_key_registered,
    set_key_voice_gender,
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
    normalize_user_key,
    prune_expired_leases,
)
from phase2.ui.conversation_view import (
    enter_conversation_updates,
    voice_panel_texts,
)
from phase2.ui.questionnaire_view import (
    build_questionnaire_status,
    open_questionnaire_updates,
)


def continue_with_key(raw_user_key: str):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)
    no_q_skip = tuple(gr.skip() for _ in range(NUM_QUESTIONS))
    no_admin_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    no_voice_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip())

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
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            *no_voice_skip,
        )

    if is_admin_key(selected_key):
        rows, dd_upd = admin_refresh_updates()
        first_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
        profile_md, q_md, hist_md = admin_load_key_details(first_key)
        return (
            gr.skip(),
            gr.update(value=get_admin_key(), interactive=False),
            gr.update(visible=False),  # init_panel
            gr.update(visible=False),  # lang_panel
            gr.update(visible=False),  # questionnaire_panel
            gr.update(visible=False),  # voice_panel
            gr.update(visible=True),   # admin_panel
            gr.update(visible=False),  # main_ui
            gr.update(visible=False),  # expired_panel
            gr.skip(),                 # q_header_md
            gr.skip(),                 # q_status_md
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            rows,
            dd_upd,
            profile_md,
            q_md,
            hist_md,
            *no_voice_skip,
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
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            *no_voice_skip,
        )

    user_status = (get_user_status(selected_key) or "").strip().lower()
    if user_status == "completed":
        err_msg = f"Error: Key '{selected_key}' has already completed the session and cannot log in again."
        return (
            gr.skip(),
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            *no_voice_skip,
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
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            *no_voice_skip,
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
            gr.update(visible=False),  # voice_panel
            gr.update(visible=False),  # admin_panel
            gr.update(visible=False),  # main_ui
            gr.update(visible=False),  # expired_panel
            gr.skip(),                 # q_header_md
            gr.skip(),                 # q_status_md
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            *no_voice_skip,
        )

    saved_lang = q_state.get("language") or "en"

    if q_state.get("completed") and not unanswered_indices(saved_ratings):
        v_upd = _voice_panel_updates(selected_key, saved_lang)
        return (
            v_upd[0],
            v_upd[1],
            v_upd[2],
            v_upd[3],
            v_upd[4],
            v_upd[5],
            v_upd[6],
            v_upd[7],
            v_upd[8],
            gr.skip(),
            gr.skip(),
            v_upd[13],
            *no_conv_skip,
            *no_q_skip,
            *no_admin_skip,
            v_upd[9],
            v_upd[10],
            v_upd[11],
            v_upd[12],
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
        gr.update(visible=False),  # voice_panel
        q_ui[5],
        q_ui[6],
        q_ui[7],
        q_ui[8],
        q_ui[9],
        q_ui[10],
        *no_conv_skip,
        *q_ui[11:],
        *no_admin_skip,
        *no_voice_skip,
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
        q_ui[10],
        *q_ui[11:],
    )


def _voice_panel_updates(selected_key: str, lang_val: str, err_visible: bool = False, err_msg: str = ""):
    t = voice_panel_texts(lang_val)
    saved_voice = get_key_voice_gender(selected_key, default="male")
    return (
        gr.update(value=lang_val, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=True),   # voice_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.update(value=t["header"]),
        gr.update(choices=t["choices"], label=t["label"], value=saved_voice),
        gr.update(value=t["back"]),
        gr.update(value=t["continue"]),
        gr.update(value=err_msg, visible=err_visible),
    )


def complete_questionnaire_and_continue(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)
    no_voice_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip())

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
            gr.update(visible=False),
            err_msg,
            gr.update(value=err_msg, visible=True),
            *no_conv_skip,
            *no_voice_skip,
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
            gr.update(visible=False),
            status_md,
            gr.skip(),
            *no_conv_skip,
            *no_voice_skip,
        )

    save_questionnaire_state(selected_key, lang_val, ratings, completed=True)
    v_upd = _voice_panel_updates(selected_key, lang_val)
    return (
        v_upd[0],
        v_upd[1],
        v_upd[2],
        v_upd[3],
        v_upd[4],
        v_upd[5],
        v_upd[6],
        v_upd[7],
        v_upd[8],
        gr.skip(),
        v_upd[13],
        *no_conv_skip,
        v_upd[9],
        v_upd[10],
        v_upd[11],
        v_upd[12],
    )


def confirm_voice_and_enter_chat(voice_choice: Optional[str], raw_user_key: str, lang_val: str):
    selected_key = normalize_user_key(raw_user_key)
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
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            err_msg,
            gr.update(value=err_msg, visible=True),
            gr.skip(),
            False,
            gr.skip(),
        )

    saved_voice = set_key_voice_gender(selected_key, voice_choice)
    conv = enter_conversation_updates(selected_key, lang_val, saved_voice)
    return (
        conv[0],
        conv[1],
        conv[2],
        conv[3],
        conv[4],
        conv[5],
        conv[6],
        conv[7],
        conv[8],
        conv[9],
        conv[10],
        conv[11],
        conv[12],
        conv[13],
        conv[14],
        True,
        conv[15],
    )
