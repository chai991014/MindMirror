from typing import Optional

import gradio as gr

from phase2.core.config import MAX_CONCURRENT_SESSIONS
from phase2.services.admin_manager import (
    admin_load_key_details,
    admin_refresh_updates,
    build_admin_completion_stats_markdown,
    get_key_consent,
    get_key_language,
    get_key_voice_gender,
    get_user_status,
    is_admin_key,
    is_user_key_registered,
    record_key_consent,
    register_user_key,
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
    count_active_online_users,
    is_user_online,
    normalize_user_key,
    prune_expired_leases,
)
from phase2.ui.consent_view import (
    CONSENT_VERSION,
    open_consent_updates,
)
from phase2.ui.conversation_view import enter_conversation_updates
from phase2.ui.profile_view import (
    build_profile_summary_markdown,
    voice_panel_texts,
)
from phase2.ui.questionnaire_view import (
    build_questionnaire_status,
    open_questionnaire_updates,
)
from phase2.ui.register_view import open_register_updates


def open_registration_from_start(raw_key: Optional[str] = None):
    return open_register_updates(raw_key)


def submit_user_registration(
    raw_key: Optional[str],
    age_val: Optional[str],
    race_val: Optional[str],
    edu_val: Optional[str],
    occ_val: Optional[str],
):
    profile = {
        "age": age_val,
        "race": race_val,
        "education_level": edu_val,
        "occupation": occ_val,
    }
    ok, key, msg = register_user_key(raw_key, profile=profile)
    if not ok:
        return (
            gr.update(visible=True),             # register_panel
            gr.update(visible=False),            # lang_panel
            gr.update(visible=False),            # init_panel
            gr.update(value=msg, visible=True),  # reg_status_box
            gr.skip(),                           # user_key_box
            gr.skip(),                           # init_error_box
        )

    return (
        gr.update(visible=False),                # register_panel
        gr.update(visible=True),                 # lang_panel
        gr.update(visible=False),                # init_panel
        gr.update(value="", visible=False),      # reg_status_box
        key,                                     # user_key_box
        gr.update(value="", visible=False),
    )


def continue_with_key(raw_user_key: str):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)
    no_q_skip = tuple(gr.skip() for _ in range(NUM_QUESTIONS))
    no_admin_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    no_voice_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())

    if not selected_key:
        err_msg = "Error: Please enter a key code before continuing."
        return (
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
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
            gr.skip(),
            *no_admin_skip,
            *no_voice_skip,
        )

    if is_admin_key(selected_key):
        rows, dd_upd = admin_refresh_updates()
        first_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
        profile_md, q_md, hist_md = admin_load_key_details(first_key)
        stats_md = build_admin_completion_stats_markdown()
        return (
            gr.skip(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            stats_md,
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
            gr.update(visible=True),
            gr.update(visible=False),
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
            gr.skip(),
            *no_admin_skip,
            *no_voice_skip,
        )

    user_status = (get_user_status(selected_key) or "").strip().lower()
    if user_status == "completed":
        q_state = load_questionnaire_state(selected_key)
        saved_lang = (q_state.get("language") if q_state else None) or get_key_language(selected_key, default="en")
        v_upd = _voice_panel_updates(selected_key, saved_lang, read_only=True)
        lang_choice = "中文 (zh)" if saved_lang == "zh" else "English (en)"
        return (
            lang_choice,
            v_upd[0],
            v_upd[1],
            gr.update(visible=False),
            v_upd[2],
            v_upd[3],
            v_upd[4],
            v_upd[5],
            v_upd[6],
            gr.skip(),
            gr.skip(),
            v_upd[11],
            *no_conv_skip,
            *no_q_skip,
            gr.skip(),
            *no_admin_skip,
            v_upd[12],
            v_upd[13],
            v_upd[14],
            v_upd[7],
            v_upd[8],
            v_upd[9],
            v_upd[10],
        )

    q_state = load_questionnaire_state(selected_key)
    saved_ratings = pad_ratings(q_state.get("answers") if q_state else [])

    if q_state is None or (not q_state.get("completed") and not has_any_answer(saved_ratings)):
        return (
            gr.skip(),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value="", visible=False),
            *no_conv_skip,
            *no_q_skip,
            gr.skip(),
            *no_admin_skip,
            *no_voice_skip,
        )

    saved_lang = q_state.get("language") or "en"

    if q_state.get("completed") and not unanswered_indices(saved_ratings):
        v_upd = _voice_panel_updates(selected_key, saved_lang)
        lang_choice = "中文 (zh)" if saved_lang == "zh" else "English (en)"
        return (
            lang_choice,
            v_upd[0],
            v_upd[1],
            gr.update(visible=False),
            v_upd[2],
            v_upd[3],
            v_upd[4],
            v_upd[5],
            v_upd[6],
            gr.skip(),
            gr.skip(),
            v_upd[11],
            *no_conv_skip,
            *no_q_skip,
            gr.skip(),
            *no_admin_skip,
            v_upd[12],
            v_upd[13],
            v_upd[14],
            v_upd[7],
            v_upd[8],
            v_upd[9],
            v_upd[10],
        )

    q_ui = open_questionnaire_updates(
        selected_key,
        saved_lang,
        saved_ratings,
        note="Previous incomplete ratings loaded." if saved_lang == "en" else "已载入你上次未完成的评分作答。",
    )
    return (
        q_ui[0],
        q_ui[2],
        q_ui[3],
        gr.update(visible=False),
        q_ui[4],
        gr.update(visible=False),
        q_ui[5],
        q_ui[6],
        q_ui[7],
        q_ui[8],
        q_ui[9],
        q_ui[10],
        *no_conv_skip,
        *q_ui[11:],
        gr.skip(),
        *no_admin_skip,
        *no_voice_skip,
    )


def select_language_for_consent(choice: Optional[str], raw_user_key: str):
    raw_choice = str(choice or "").strip().lower()
    selected_lang = "zh" if ("zh" in raw_choice or "中文" in raw_choice) else "en"
    selected_key = normalize_user_key(raw_user_key)
    no_chk_skip = tuple(gr.skip() for _ in range(5))

    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Please enter a registered participant key code before selecting a language."
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value=err_msg, visible=True),
            gr.skip(),
            *no_chk_skip,
            gr.skip(),
        )

    existing_state = load_questionnaire_state(selected_key)
    ratings = pad_ratings(existing_state.get("answers") if existing_state else [])
    completed = bool(existing_state and existing_state.get("completed"))
    save_questionnaire_state(selected_key, selected_lang, ratings, completed=completed)

    c_upd = open_consent_updates(selected_lang, existing_consent=get_key_consent(selected_key))
    return (
        c_upd[0],
        c_upd[1],
        c_upd[2],
        c_upd[3],
        c_upd[4],
        c_upd[5],
        c_upd[6],
        c_upd[7],
        gr.update(value="", visible=False),
        c_upd[8],
        *c_upd[9:14],
        c_upd[14],
    )


def accept_consent_and_open_questionnaire(
    raw_user_key: str,
    lang_val: str,
    *checked_flags,
):
    selected_key = normalize_user_key(raw_user_key)
    no_q_skip = tuple(gr.skip() for _ in range(NUM_QUESTIONS))

    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Missing or unregistered participant key."
        return (
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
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

    flags = list(checked_flags[:5])
    if len(flags) < 5 or not all(bool(x) for x in flags):
        msg = (
            "请先勾选全部 5 项知情同意声明后再继续。"
            if (str(lang_val or "").strip().lower().startswith("zh") or "中文" in str(lang_val or ""))
            else "Please tick all 5 consent checkboxes before continuing."
        )
        return (
            gr.skip(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.skip(),
            gr.skip(),
            gr.update(value=msg, visible=True),
            *no_q_skip,
        )

    record_key_consent(selected_key, lang_val, version=CONSENT_VERSION)

    existing_state = load_questionnaire_state(selected_key)
    ratings = pad_ratings(existing_state.get("answers") if existing_state else [])
    q_ui = open_questionnaire_updates(selected_key, lang_val, ratings)
    return (
        q_ui[0],
        q_ui[2],
        q_ui[3],
        gr.update(visible=False),
        q_ui[4],
        q_ui[5],
        q_ui[6],
        q_ui[7],
        q_ui[8],
        q_ui[9],
        q_ui[10],
        gr.update(value="", visible=False),
        *q_ui[11:],
    )


def _voice_panel_updates(
        selected_key: str,
        lang_val: str,
        err_visible: bool = False,
        err_msg: str = "",
        read_only: bool = False,
):
    t = voice_panel_texts(lang_val)
    saved_voice = get_key_voice_gender(selected_key, default="male")
    summary_md = build_profile_summary_markdown(selected_key, lang_val, include_model_pred=read_only)
    back_start_label = (
        "返回起始页"
        if (str(lang_val or "").strip().lower().startswith("zh") or "中文" in str(lang_val or ""))
        else "Back to Start Screen"
    )
    return (
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=True),   # profile_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.update(value=t["header"]),
        gr.update(choices=t["choices"], label=t["label"], value=saved_voice, interactive=not read_only),
        gr.update(value=t["back"]),
        gr.update(value=t["continue"], interactive=not read_only),
        gr.update(value=err_msg, visible=err_visible),
        gr.update(value=summary_md),
        gr.update(visible=not read_only),
        gr.update(value=back_start_label, visible=read_only),
    )


def complete_questionnaire_and_continue(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)
    no_voice_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())

    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Missing or unregistered participant key."
        return (
            gr.skip(),
            gr.update(visible=True),
            gr.update(visible=False),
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
            gr.update(visible=False),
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
    raw_lang = str(lang_val or "").strip().lower()
    is_zh = raw_lang.startswith("zh") or "中文" in raw_lang
    return (
        "中文 (zh)" if is_zh else "English (en)",
        v_upd[0],
        v_upd[1],
        gr.update(visible=False),
        v_upd[2],
        v_upd[3],
        v_upd[4],
        v_upd[5],
        v_upd[6],
        gr.skip(),
        v_upd[11],
        *no_conv_skip,
        v_upd[12],
        v_upd[13],
        v_upd[14],
        v_upd[7],
        v_upd[8],
        v_upd[9],
        v_upd[10],
    )


def confirm_voice_and_enter_chat(voice_choice: Optional[str], raw_user_key: str, lang_val: str):
    selected_key = normalize_user_key(raw_user_key)
    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        err_msg = "Error: Missing or unregistered participant key."
        return (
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
            False,
            gr.skip(),
            gr.skip(),
        )

    user_status = (get_user_status(selected_key) or "").strip().lower()
    q_state = load_questionnaire_state(selected_key)
    q_done = bool(q_state and q_state.get("completed"))
    if user_status == "active" and q_done and not is_user_online(selected_key):
        prune_expired_leases()
        active_cnt = count_active_online_users(exclude_key=selected_key)
        if active_cnt >= MAX_CONCURRENT_SESSIONS:
            err_msg = (
                "当前在线聊天人数已达上限，请稍后再试。\n\n"
                "Active user limit reached. Please try again later."
            )
            return (
                gr.update(visible=False),  # init_panel
                gr.update(visible=False),  # lang_panel
                gr.update(visible=False),  # questionnaire_panel
                gr.update(visible=False),  # profile_panel
                gr.update(visible=False),  # admin_panel
                gr.update(visible=False),  # main_ui
                gr.update(visible=True),   # expired_panel
                gr.skip(),
                gr.skip(),
                gr.skip(),
                f"Max concurrent hit ({active_cnt}/{MAX_CONCURRENT_SESSIONS})",
                gr.update(value="", visible=False),
                False,
                gr.skip(),
                gr.update(value=err_msg),
            )

    saved_voice = set_key_voice_gender(selected_key, voice_choice)
    conv = enter_conversation_updates(selected_key, lang_val, saved_voice)
    return (
        conv[0],   # init_panel
        conv[1],   # lang_panel
        conv[2],   # questionnaire_panel
        conv[3],   # profile_panel
        conv[4],   # admin_panel
        conv[5],   # main_ui
        conv[6],   # expired_panel
        conv[7],   # chatbot
        conv[8],   # rendered_count_state
        conv[9],   # session_id_state
        conv[10],  # status_box
        conv[11],  # init_error_box
        True,      # main_ui_visible_state
        conv[12],  # voice_state
        gr.skip(), # expired_msg_box
    )
