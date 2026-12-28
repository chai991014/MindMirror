from typing import Optional

import gradio as gr

from phase2.services.admin_manager import is_admin_key, is_user_key_registered
from phase2.services.questionnaire_store import (
    NUM_QUESTIONS,
    QUESTIONS_EN,
    RATING_CHOICES_EN,
    choices_for_lang,
    pad_ratings,
    questions_for_lang,
    rating_to_choice,
    save_questionnaire_state,
    unanswered_indices,
)
from phase2.services.session_manager import normalize_user_key


def _build_q_header_md(lang: str) -> str:
    raw = str(lang or "").strip().lower()
    is_zh = raw.startswith("zh") or "中文" in raw
    if is_zh:
        return (
            "## 对话前问卷（BFI-44）\n"
            "请根据以下描述与你符合的程度，选择 **1** 到 **5** 的评分。 "
            "作答会自动保存；全部 44 题完成后再进入语音对话。"
        )
    return (
        "## Pre-Chat Self-Check (BFI-44)\n"
        "Select a rating from **1** to **5** for each statement below based on how well it describes you in general. "
        "Answers auto-save; finish all 44 items to unlock the voice session."
    )


def build_questionnaire_status(lang: str, ratings: list[Optional[int]], extra_note: str = "") -> str:
    missing = unanswered_indices(ratings)
    raw = str(lang or "").strip().lower()
    is_zh = raw.startswith("zh") or "中文" in raw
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


def open_questionnaire_updates(
    selected_key: str,
    selected_lang: str,
    ratings: list[Optional[int]],
    note: str = "",
):
    raw_lang = str(selected_lang or "").strip().lower()
    norm_lang = "zh" if (raw_lang.startswith("zh") or "中文" in raw_lang) else "en"
    padded = pad_ratings(ratings)
    qs = questions_for_lang(norm_lang)
    choices = choices_for_lang(norm_lang)
    status_md = build_questionnaire_status(norm_lang, padded, extra_note=note)

    q_updates = [
        gr.update(
            label=qs[i],
            choices=choices,
            value=rating_to_choice(padded[i], norm_lang),
            interactive=True,
        )
        for i in range(NUM_QUESTIONS)
    ]

    header_update = gr.update(value=_build_q_header_md(norm_lang), visible=True)
    lang_choice = "中文 (zh)" if norm_lang == "zh" else "English (en)"
    return (
        gr.update(value=lang_choice, interactive=False),
        gr.update(value=selected_key, interactive=False),
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=True),   # questionnaire_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        header_update,
        status_md,
        gr.update(value="", visible=False),
        *q_updates,
    )


def save_questionnaire_progress(raw_user_key: str, lang_val: str, *answers):
    selected_key = normalize_user_key(raw_user_key)
    if not selected_key or is_admin_key(selected_key) or not is_user_key_registered(selected_key):
        return "Error: Missing or unregistered participant key."
    ratings = pad_ratings(list(answers))
    save_questionnaire_state(selected_key, lang_val, ratings, completed=False)
    raw_lang = str(lang_val or "").strip().lower()
    is_zh = raw_lang.startswith("zh") or "中文" in raw_lang
    note = "已自动保存当前选择。" if is_zh else "Selection saved automatically."
    return build_questionnaire_status(lang_val, ratings, extra_note=note)


def build_questionnaire_panel():
    with gr.Column(visible=False) as questionnaire_panel:
        q_header_md = gr.Markdown(_build_q_header_md("en"), visible=True)

        q_boxes: list[gr.Radio] = []
        for idx in range(NUM_QUESTIONS):
            radio = gr.Radio(
                choices=RATING_CHOICES_EN,
                value=None,
                label=QUESTIONS_EN[idx],
                interactive=True,
            )
            q_boxes.append(radio)

        q_status_md = gr.Markdown("", visible=True)

        submit_q_btn = gr.Button(
            "Complete & Continue to Conversation",
            variant="primary",
        )

    return {
        "questionnaire_panel": questionnaire_panel,
        "q_header_md": q_header_md,
        "q_boxes": q_boxes,
        "q_status_md": q_status_md,
        "submit_q_btn": submit_q_btn,
    }
