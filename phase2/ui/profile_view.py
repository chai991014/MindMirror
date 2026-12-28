import json
from typing import Optional

import gradio as gr

from phase1.utils import OCEAN_COLS
from phase2.services.questionnaire_store import (
    get_ocean_display_map,
    load_questionnaire_state,
)
from phase2.services.session_manager import (
    normalize_user_key,
    user_dir,
    user_log_path,
)
from phase2.ui.register_view import format_profile_field_label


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


def build_profile_summary_markdown(
    user_key: Optional[str],
    lang_val: str = "en",
    include_model_pred: bool = False,
) -> str:
    key = normalize_user_key(user_key)
    raw_lang = str(lang_val or "").strip().lower()
    is_zh = raw_lang.startswith("zh") or "中文" in raw_lang
    if not key:
        return (
            "### Profile & BFI-44 OCEAN\n- *No key*"
            if not is_zh
            else "### 个人资料与 BFI-44 OCEAN\n- *未选择 Key*"
        )

    meta_path = user_dir(key) / "user.json"
    profile: dict = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("profile"), dict):
                profile = loaded["profile"]
        except (OSError, json.JSONDecodeError):
            profile = {}

    age_val = format_profile_field_label("age", profile.get("age"))
    race_val = format_profile_field_label("race", profile.get("race"))
    edu_val = format_profile_field_label("education_level", profile.get("education_level"))
    occ_val = format_profile_field_label("occupation", profile.get("occupation"))
    q_state = load_questionnaire_state(key)
    ocean = get_ocean_display_map(q_state)
    ocean_line = ", ".join(f"`{trait[0].upper()}={ocean[trait]}`" for trait in OCEAN_COLS)

    pred_block = ""
    if include_model_pred:
        mirror_pred, lgbm_pred = _load_latest_pred_ocean(key)
        mirror_str = _format_ocean_compact(mirror_pred)
        lgbm_str = _format_ocean_compact(lgbm_pred)
        if is_zh:
            pred_block = (
                f"- **模型预测 (MirrorNet)：** {mirror_str}\n"
                f"- **模型预测 (Acoustic LGBM)：** {lgbm_str}\n\n"
                "> *OCEAN 说明（0–1）：O 开放性、C 尽责性、E 外向性、A 宜人性、N 神经质（情绪波动倾向）。*\n\n"
                "> ⚠️ **本次测试已完成，仅支持查看档案与预测结果。**\n\n"
                "---\n"
                "<div style='text-align: center; margin-top: 6px;'>"
                "<span style='display: inline-block; font-size: 0.95rem; line-height: 1.4; "
                "padding: 4px 12px; border-radius: 8px; "
                "background: rgba(245, 158, 11, 0.12); "
                "border: 1px solid rgba(245, 158, 11, 0.35);'>"
                "<strong>声明：</strong>本项目仅用于科研与实验测试，预测结果并不准确，仅供参考。"
                "</span></div>\n\n"
            )
        else:
            pred_block = (
                f"- **Model Pred (MirrorNet):** {mirror_str}\n"
                f"- **Model Pred (Acoustic LGBM):** {lgbm_str}\n\n"
                "> *OCEAN guide (0–1): O = Openness, C = Conscientiousness, E = Extraversion, A = Agreeableness, N = Neuroticism.*\n\n"
                "> ⚠️ **Session completed — read-only profile & predictions.**\n\n"
                "---\n"
                "<div style='text-align: center; margin-top: 6px;'>"
                "<span style='display: inline-block; font-size: 0.95rem; line-height: 1.4; "
                "padding: 4px 12px; border-radius: 8px; "
                "background: rgba(245, 158, 11, 0.12); "
                "border: 1px solid rgba(245, 158, 11, 0.35);'>"
                "<strong>Disclaimer:</strong> Research project &amp; experimental testing only; results are not accurate and are for reference only."
                "</span></div>\n\n"
            )
    else:
        if is_zh:
            pred_block = (
                "\n> ⚠️ **测试前提示：**\n"
                "> - 建议在**安静**的环境下尽量**一次性完成**本次交互测试。\n"
                "> - 若中途不便继续，之后随时可使用同一 Key 登录，从上次中断处接着聊。\n"
                "> - 开始时请记得允许浏览器的**麦克风权限**，以确保语音正常收音。\n\n"
            )
        else:
            pred_block = (
                "\n> ⚠️ **Before you start:**\n"
                "> - For a smoother experience, we recommend completing this session in **ONE sitting** in a **QUIET** environment.\n"
                "> - If you need to step away, you can sign back in with the same key anytime to pick up where you left off.\n"
                "> - Please remember to **ALLOW MIC PERMISSION** when prompted so audio can be captured properly.\n\n"
            )
    if is_zh:
        return (
            f"### 个人资料与音色设置 — `{key}`\n"
            f"- **年龄：** `{age_val}`\n"
            f"- **族群/背景：** `{race_val}`\n"
            f"- **学历：** `{edu_val}`\n"
            f"- **职业：** `{occ_val}`\n"
            f"- **BFI-44 OCEAN (0–1)：** {ocean_line}\n"
            f"{pred_block}"
            "---"
        )
    return (
        f"### Profile & Voice — `{key}`\n"
        f"- **Age:** `{age_val}`\n"
        f"- **Race / Background:** `{race_val}`\n"
        f"- **Education:** `{edu_val}`\n"
        f"- **Occupation:** `{occ_val}`\n"
        f"- **BFI-44 OCEAN (0–1):** {ocean_line}\n\n"
        f"{pred_block}"
        "---"
    )


def voice_panel_texts(lang_val: str) -> dict:
    raw_lang = str(lang_val or "").strip().lower()
    is_zh = raw_lang.startswith("zh") or "中文" in raw_lang
    if is_zh:
        return {
            "header": "### 请选择语音音色",
            "label": "音色",
            "choices": [("男声", "male"), ("女声", "female")],
            "back": "返回",
            "continue": "继续",
        }
    return {
        "header": "### Select Output Voice",
        "label": "Voice",
        "choices": [("Male", "male"), ("Female", "female")],
        "back": "Back",
        "continue": "Continue",
    }


def build_profile_panel():
    t = voice_panel_texts("en")
    with gr.Column(visible=False) as profile_panel:
        profile_summary_md = gr.Markdown(build_profile_summary_markdown("", "en"))

        profile_back_start_btn = gr.Button(
            "Back to Start Screen",
            variant = "secondary",
            visible = False,
        )

        with gr.Column(visible=True) as voice_panel:
            voice_header_md = gr.Markdown(t["header"])
            voice_radio = gr.Radio(
                choices = t["choices"],
                value = "male",
                label = t["label"],
                interactive = True,
            )
            with gr.Row():
                voice_back_btn = gr.Button(t["back"], variant="secondary", visible=False)
                voice_continue_btn = gr.Button(t["continue"], variant="primary")

    return {
        "profile_panel": profile_panel,
        "profile_summary_md": profile_summary_md,
        "profile_back_start_btn": profile_back_start_btn,
        "voice_panel": voice_panel,
        "voice_header_md": voice_header_md,
        "voice_radio": voice_radio,
        "voice_back_btn": voice_back_btn,
        "voice_continue_btn": voice_continue_btn,
    }
