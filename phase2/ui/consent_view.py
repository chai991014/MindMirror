from pathlib import Path
from typing import Optional

import gradio as gr

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

CONSENT_VERSION = "v1.0"

CONSENT_ITEMS_EN = [
    "I have read and understood the information above and had the opportunity to ask questions.",
    "I voluntarily agree to participate in the MindMirror study, including the BFI-44 questionnaire and recorded voice conversation.",
    "I understand that providing demographic information (age group, race/ethnicity, education level, occupation) is completely optional and will only be reported in aggregate.",
    "I understand that my live voice audio will be processed by the Google Gemini Live API during the session and stored locally in .wav format under my anonymous participant key for research evaluation.",
    "I understand that I may withdraw and request deletion of my data at any time prior to final anonymization/aggregation.",
]

CONSENT_ITEMS_ZH = [
    "本人已阅读并理解上述信息，且有机会提出疑问。",
    "本人自愿同意参与 MindMirror 研究，包括完成 BFI-44 问卷及进行录音语音对话。",
    "本人理解填写人口统计学信息（年龄段、种族、最高学历、职业类别）完全出于自愿，且相关数据仅用于整体汇总统计。",
    "本人理解测试期间的实时语音将由 Google Gemini Live API 处理，并会以 .wav 格式保存在研究者的本地环境中（关联匿名参与者密钥）用于研究评估。",
    "本人理解在最终数据匿名化/汇总前，可随时退出并要求删除个人数据。",
]


def normalize_consent_lang(lang_val: Optional[str]) -> str:
    raw = str(lang_val or "").strip().lower()
    return "zh" if (raw.startswith("zh") or "中文" in raw) else "en"


def load_consent_markdown(lang_val: Optional[str]) -> str:
    lang = normalize_consent_lang(lang_val)
    filename = (
        "MindMirror Informed Consent Form (ZH).md"
        if lang == "zh"
        else "MindMirror Informed Consent Form (EN).md"
    )
    md_path = ASSETS_DIR / filename
    if md_path.exists():
        return md_path.read_text(encoding="utf-8")
    return (
        "### 知情同意书缺失 / Consent Form Missing\n"
        f"File not found: `{md_path}`"
    )


def consent_items_for_lang(lang_val: Optional[str]) -> list[str]:
    return CONSENT_ITEMS_ZH if normalize_consent_lang(lang_val) == "zh" else CONSENT_ITEMS_EN


def build_consent_panel():
    with gr.Column(visible=False) as consent_panel:
        consent_md = gr.Markdown(load_consent_markdown("en"))

        gr.Markdown("**Consent Checklist / 知情同意确认项（需全部勾选）**")

        consent_checks: list[gr.Checkbox] = []
        for item in CONSENT_ITEMS_EN:
            consent_checks.append(gr.Checkbox(label=item, value=False, interactive=True))

        consent_error_box = gr.Textbox(
            label="Notice / 提示",
            value="",
            lines=1,
            interactive=False,
            visible=False,
        )

        with gr.Row(equal_height=True):
            consent_agree_btn = gr.Button(
                "I Agree & Continue / 同意并继续",
                variant="primary",
                scale=1,
            )
            consent_back_btn = gr.Button("Back / 返回", variant="secondary", scale=1)

    return {
        "consent_panel": consent_panel,
        "consent_md": consent_md,
        "consent_checks": consent_checks,
        "consent_error_box": consent_error_box,
        "consent_back_btn": consent_back_btn,
        "consent_agree_btn": consent_agree_btn,
    }


def open_consent_updates(lang_val: Optional[str], existing_consent: Optional[dict] = None):
    lang = normalize_consent_lang(lang_val)
    items = consent_items_for_lang(lang)
    already_accepted = bool(existing_consent and existing_consent.get("accepted"))
    check_updates = [
        gr.update(label=item, value=already_accepted, interactive=True)
        for item in items
    ]
    return (
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=True),   # consent_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # profile_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        load_consent_markdown(lang),
        *check_updates,
        gr.update(value="", visible=False),
    )
