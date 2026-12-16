import time
from typing import Optional

import gradio as gr
from fastrtc import WebRTC

from dialogue_engine import LiveAudioEngine
from session_manager import (
    ACTIVE_KEY_LEASES,
    KEY_LEASE_TTL_SEC,
    clear_conversation_lease,
    delete_user_key,
    format_messages,
    get_key_language,
    get_or_load_key_history,
    is_bot_audio_playing,
    is_lease_valid,
    is_user_key_registered,
    list_all_user_keys,
    load_questionnaire_state,
    new_session_id,
    normalize_user_key,
    prune_expired_leases,
    register_user_key,
    remaining_lease_sec,
    reset_user_key_data,
    save_questionnaire_state,
    start_conversation_lease,
)

from stream_handler import LiveGeminiStreamHandler, MAX_CONCURRENT_SESSIONS

RATING_CHOICES_EN: list[str] = [
    "1 - Strongly Disagree",
    "2 - Disagree",
    "3 - Neutral",
    "4 - Agree",
    "5 - Strongly Agree",
]

RATING_CHOICES_ZH: list[str] = [
    "1 - 非常不同意",
    "2 - 不同意",
    "3 - 一般 / 中立",
    "4 - 同意",
    "5 - 非常同意",
]

QUESTIONS_EN: list[str] = [
    "1. I feel comfortable starting conversations with new people.",
    "2. I prefer to plan tasks step by step before taking action.",
    "3. I stay calm when unexpected changes disrupt my schedule.",
    "4. I address disagreements directly and constructively during teamwork.",
]

QUESTIONS_ZH: list[str] = [
    "1. 我在和陌生人开始交谈时感到轻松自然。",
    "2. 在采取行动前，我习惯先一步步做好规划。",
    "3. 当突发变化打乱原有安排时，我能保持冷静。",
    "4. 在团队协作中遇到分歧时，我会直接且建设性地沟通解决。",
]

NUM_QUESTIONS = len(QUESTIONS_EN)


def _questions_for_lang(lang: str) -> list[str]:
    return QUESTIONS_ZH if str(lang or "").strip().lower().startswith("zh") else QUESTIONS_EN


def _choices_for_lang(lang: str) -> list[str]:
    return RATING_CHOICES_ZH if str(lang or "").strip().lower().startswith("zh") else RATING_CHOICES_EN


def _rating_to_choice(rating: Optional[int], lang: str) -> Optional[str]:
    if not isinstance(rating, int) or not (1 <= rating <= 5):
        return None
    choices = _choices_for_lang(lang)
    return choices[rating - 1]


def _choice_to_rating(choice) -> Optional[int]:
    if choice is None or choice == "":
        return None
    if isinstance(choice, int) and 1 <= choice <= 5:
        return choice
    text = str(choice).strip()
    if text and text[0].isdigit():
        num = int(text[0])
        if 1 <= num <= 5:
            return num
    return None


def _pad_ratings(raw_answers: Optional[list]) -> list[Optional[int]]:
    items = list(raw_answers or [])
    return [_choice_to_rating(items[i]) if i < len(items) else None for i in range(NUM_QUESTIONS)]


def _unanswered_indices(ratings: list[Optional[int]]) -> list[int]:
    return [idx + 1 for idx, val in enumerate(ratings) if val is None]


def _has_any_answer(ratings: list[Optional[int]]) -> bool:
    return any(val is not None for val in ratings)


def _build_questionnaire_status(lang: str, ratings: list[Optional[int]], extra_note: str = "") -> str:
    missing = _unanswered_indices(ratings)
    is_zh = str(lang or "").strip().lower().startswith("zh")
    if not missing:
        base = (
            "所有题目均已选择评分，可以点击“完成并进入对话”。"
            if is_zh
            else "All items rated. Click 'Complete & Continue to Conversation' to proceed."
        )
    else:
        missing_str = ", ".join(f"#{n}" for n in missing)
        base = (
            f"尚有未作答题目：{missing_str}（共 {len(missing)} 题）。请全部选择后再进入对话。"
            if is_zh
            else f"Unanswered items remaining: {missing_str} ({len(missing)} left). Please select a rating for all items."
        )
    return f"{extra_note}\n{base}".strip() if extra_note else base


def _build_admin_user_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    for k in list_all_user_keys():
        q_state = load_questionnaire_state(k)
        lang = get_key_language(k, default="en")
        q_status = (
            "Completed"
            if (q_state and q_state.get("completed"))
            else ("In Progress" if q_state else "Not Started")
        )
        turns_count = len(get_or_load_key_history(k))
        rows.append([k, lang, q_status, str(turns_count)])
    return rows


def _admin_refresh_updates(preferred_key: Optional[str] = None):
    keys = list_all_user_keys()
    rows = _build_admin_user_rows()
    selected = preferred_key if (preferred_key in keys) else (keys[0] if keys else None)
    return (
        rows,
        gr.update(choices=keys, value=selected, interactive=bool(keys)),
    )


def admin_view_questionnaire(target_key: Optional[str]) -> str:
    key = normalize_user_key(target_key)
    if not key:
        return "Select a participant key to view its questionnaire answers."

    q_state = load_questionnaire_state(key)
    if not q_state:
        return f"### Questionnaire — `{key}`\nNo questionnaire record found for this key."

    lang = q_state.get("language") or "en"
    completed = bool(q_state.get("completed"))
    ratings = _pad_ratings(q_state.get("answers"))
    qs = _questions_for_lang(lang)
    choices = _choices_for_lang(lang)

    lines = [
        f"### Questionnaire — `{key}`",
        f"- **Language:** `{lang}`",
        f"- **Status:** `{'Completed' if completed else 'Incomplete'}`",
        "",
    ]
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

    lines = [f"### Conversation History — `{key}` ({len(turns)} turns)", ""]
    for idx, turn in enumerate(turns, start=1):
        u_t = (turn.get("user_text") or "").strip() or "[no transcript]"
        b_t = (turn.get("bot_text") or "").strip() or "[no response text]"
        stage = turn.get("stage") or ""
        lines.append(f"**Turn {idx}** ({stage})  \n- **User:** {u_t}  \n- **Assistant:** {b_t}")
    return "\n\n".join(lines)


def admin_load_key_details(target_key: Optional[str]) -> tuple[str, str]:
    return (
        admin_view_questionnaire(target_key),
        admin_view_history(target_key),
    )


def admin_add_user_key(new_raw_key: Optional[str], current_target_key: Optional[str]):
    ok, key, msg = register_user_key(new_raw_key)
    preferred = key if ok else normalize_user_key(current_target_key) or None
    rows, dd_upd = _admin_refresh_updates(preferred_key=preferred)
    selected_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    q_md, hist_md = admin_load_key_details(selected_key)
    next_box_val = "" if ok else (new_raw_key or "")
    return (
        rows,
        dd_upd,
        msg,
        q_md,
        hist_md,
        next_box_val,
    )


def admin_reset_key(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        rows, dd_upd = _admin_refresh_updates()
        return (
            rows,
            dd_upd,
            "Select a participant key to reset.",
            "No key selected.",
            "No key selected.",
        )

    reset_user_key_data(key)
    rows, dd_upd = _admin_refresh_updates(preferred_key=key)
    next_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    q_md, hist_md = admin_load_key_details(next_key)
    return (
        rows,
        dd_upd,
        f"Questionnaire, conversation history, and active lease for key **`{key}`** have been reset.",
        q_md,
        hist_md,
    )


def admin_delete_user(target_key: Optional[str]):
    key = normalize_user_key(target_key)
    if not key:
        rows, dd_upd = _admin_refresh_updates()
        return (
            rows,
            dd_upd,
            "Select a participant key to delete.",
            "No key selected.",
            "No key selected.",
        )

    _ok, _norm_key, msg = delete_user_key(key)
    rows, dd_upd = _admin_refresh_updates()
    next_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
    q_md, hist_md = admin_load_key_details(next_key)
    return (
        rows,
        dd_upd,
        msg,
        q_md,
        hist_md,
    )


def _enter_conversation_ui(selected_key: str, selected_lang: str):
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


def _open_questionnaire_ui(
    selected_key: str,
    selected_lang: str,
    ratings: list[Optional[int]],
    note: str = "",
):
    norm_lang = "zh" if str(selected_lang or "").strip().lower().startswith("zh") else "en"
    padded = _pad_ratings(ratings)
    qs = _questions_for_lang(norm_lang)
    choices = _choices_for_lang(norm_lang)
    status_md = _build_questionnaire_status(norm_lang, padded, extra_note=note)

    q_updates = [
        gr.update(
            label=qs[i],
            choices=choices,
            value=_rating_to_choice(padded[i], norm_lang),
            interactive=True,
        )
        for i in range(NUM_QUESTIONS)
    ]

    return (
        gr.update(value=norm_lang, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=True),   # questionnaire_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        status_md,
        gr.update(value="", visible=False),
        *q_updates,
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

    if selected_key == "admin":
        rows, dd_upd = _admin_refresh_updates()
        first_key = dd_upd.get("value") if isinstance(dd_upd, dict) else None
        q_md, hist_md = admin_load_key_details(first_key)
        return (
            gr.skip(),
            gr.update(value="admin", interactive=False),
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
    saved_ratings = _pad_ratings(q_state.get("answers") if q_state else [])

    if q_state is None or (not q_state.get("completed") and not _has_any_answer(saved_ratings)):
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

    if q_state.get("completed") and not _unanswered_indices(saved_ratings):
        conv = _enter_conversation_ui(selected_key, saved_lang)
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

    q_ui = _open_questionnaire_ui(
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

    if not selected_key or selected_key == "admin" or not is_user_key_registered(selected_key):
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
    ratings = _pad_ratings(existing_state.get("answers") if existing_state else [])
    save_questionnaire_state(selected_key, selected_lang, ratings, completed=False)

    q_ui = _open_questionnaire_ui(selected_key, selected_lang, ratings)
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


def save_questionnaire_progress(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    if not selected_key or selected_key == "admin" or not is_user_key_registered(selected_key):
        return "Error: Missing or unregistered participant key."
    ratings = _pad_ratings(list(answers))
    save_questionnaire_state(selected_key, lang_val, ratings, completed=False)
    note = "已自动保存当前选择。" if str(lang_val).startswith("zh") else "Selection saved automatically."
    return _build_questionnaire_status(lang_val, ratings, extra_note=note)


def complete_questionnaire_and_continue(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    no_conv_skip = (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False)

    if not selected_key or selected_key == "admin" or not is_user_key_registered(selected_key):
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

    ratings = _pad_ratings(list(answers))
    missing = _unanswered_indices(ratings)
    if missing:
        save_questionnaire_state(selected_key, lang_val, ratings, completed=False)
        status_md = _build_questionnaire_status(lang_val, ratings)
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
    conv = _enter_conversation_ui(selected_key, lang_val)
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


def back_to_key_entry():
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # admin_panel
        gr.update(value="", visible=False),
    )


def return_to_start(locked_key: Optional[str], sid: Optional[str]):
    key = normalize_user_key(locked_key)
    if key and key != "admin":
        clear_conversation_lease(key, sid)
    return (
        gr.update(visible=True),   # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # questionnaire_panel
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

        with gr.Column(visible=False) as admin_panel:
            with gr.Row():
                gr.Markdown("## Admin Console")
                admin_exit_btn = gr.Button(
                    "Back to Start Screen",
                    variant="secondary",
                )
            gr.Markdown(
                "Add participant keys to `user_db`, inspect language selections, "
                "questionnaires, and conversation history, or reset a key."
            )

            with gr.Row(equal_height=True):
                admin_add_key_box = gr.Textbox(
                    label="New User Key",
                    placeholder="key",
                    lines=1,
                    interactive=True,
                    scale=3,
                )
                admin_add_key_btn = gr.Button(
                    "Add User",
                    variant="primary",
                    scale=1,
                )

            admin_users_table = gr.Dataframe(
                headers=["Key", "Language", "Questionnaire", "History Turns"],
                datatype=["str", "str", "str", "str"],
                value=[],
                interactive=False,
                label="Registered Keys",
            )

            with gr.Row(equal_height=True):
                admin_target_key_dd = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="Select Key to Inspect or Reset",
                    scale=3,
                    interactive=True,
                )
                with gr.Column(scale=1):
                    admin_reset_key_btn = gr.Button(
                        "Reset Key",
                        variant="secondary",
                    )
                    admin_delete_key_btn = gr.Button(
                        "Delete User",
                        variant="stop",
                    )

            admin_status_md = gr.Markdown("")

            with gr.Tabs():
                with gr.Tab("Questionnaire"):
                    admin_q_md = gr.Markdown("")
                with gr.Tab("Conversation History"):
                    admin_hist_md = gr.Markdown("")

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

        with gr.Column(visible=False) as questionnaire_panel:
            gr.Markdown(
                "## Pre-Session Questionnaire\n"
                "Select a rating from **1** to **5** for each statement below."
            )

            q_status_md = gr.Markdown("")

            q_boxes: list[gr.Radio] = []
            for idx in range(NUM_QUESTIONS):
                radio = gr.Radio(
                    choices=RATING_CHOICES_EN,
                    value=None,
                    label=QUESTIONS_EN[idx],
                    interactive=True,
                )
                q_boxes.append(radio)

            submit_q_btn = gr.Button(
                "Complete & Continue to Conversation",
                variant="primary",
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

        admin_add_key_btn.click(
            fn=admin_add_user_key,
            inputs=[admin_add_key_box, admin_target_key_dd],
            outputs=[
                admin_users_table,
                admin_target_key_dd,
                admin_status_md,
                admin_q_md,
                admin_hist_md,
                admin_add_key_box,
            ],
            queue=False,
        )

        admin_target_key_dd.change(
            fn=admin_load_key_details,
            inputs=[admin_target_key_dd],
            outputs=[admin_q_md, admin_hist_md],
            queue=False,
        )

        admin_reset_key_btn.click(
            fn=admin_reset_key,
            inputs=[admin_target_key_dd],
            outputs=[
                admin_users_table,
                admin_target_key_dd,
                admin_status_md,
                admin_q_md,
                admin_hist_md,
            ],
            queue=False,
        )

        admin_delete_key_btn.click(
            fn=admin_delete_user,
            inputs=[admin_target_key_dd],
            outputs=[
                admin_users_table,
                admin_target_key_dd,
                admin_status_md,
                admin_q_md,
                admin_hist_md,
            ],
            queue=False,
        )

        admin_exit_btn.click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                init_error_box,
            ],
            queue=False,
        )

        continue_btn.click(
            fn=continue_with_key,
            inputs=[user_key_box],
            outputs=[
                lang_dd,
                locked_key_box,
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                main_ui,
                expired_panel,
                q_status_md,
                init_error_box,
                status_box,
                chatbot,
                rendered_count_state,
                session_id_state,
                expiry_countdown_box,
                main_ui_visible_state,
                *q_boxes,
                admin_users_table,
                admin_target_key_dd,
                admin_q_md,
                admin_hist_md,
            ],
            queue=False,
        )

        start_lang_btn.click(
            fn=select_language_for_questionnaire,
            inputs=[lang_select_dd, user_key_box],
            outputs=[
                lang_dd,
                locked_key_box,
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                main_ui,
                expired_panel,
                q_status_md,
                init_error_box,
                *q_boxes,
            ],
            queue=False,
        )

        back_from_lang_btn.click(
            fn=back_to_key_entry,
            inputs=None,
            outputs=[
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                init_error_box,
            ],
            queue=False,
        )

        for radio in q_boxes:
            radio.input(
                fn=save_questionnaire_progress,
                inputs=[user_key_box, lang_dd, *q_boxes],
                outputs=[q_status_md],
                queue=False,
            )

        submit_q_btn.click(
            fn=complete_questionnaire_and_continue,
            inputs=[user_key_box, lang_dd, *q_boxes],
            outputs=[
                lang_dd,
                locked_key_box,
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                main_ui,
                expired_panel,
                q_status_md,
                init_error_box,
                status_box,
                chatbot,
                rendered_count_state,
                session_id_state,
                expiry_countdown_box,
                main_ui_visible_state,
            ],
            queue=False,
        )

        rejoin_btn.click(
            fn=return_to_start,
            inputs=[locked_key_box, session_id_state],
            outputs=[
                init_panel,
                lang_panel,
                questionnaire_panel,
                admin_panel,
                main_ui,
                expired_panel,
                init_error_box,
                user_key_box,
                session_id_state,
                rendered_count_state,
                expiry_countdown_box,
                main_ui_visible_state,
            ],
            queue=False,
        )

        timer = gr.Timer(2.0)
        timer.tick(
            fn=sync_transcript,
            inputs=[
                rendered_count_state,
                locked_key_box,
                session_id_state,
                chatbot,
                main_ui_visible_state,
            ],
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
