from typing import Optional

import gradio as gr

AGE_CHOICES = [
    ("Under 18 / 18岁以下", "under_18"),
    ("18–24 / 18–24岁", "18_24"),
    ("25–34 / 25–34岁", "25_34"),
    ("35–44 / 35–44岁", "35_44"),
    ("45–54 / 45–54岁", "45_54"),
    ("55–64 / 55–64岁", "55_64"),
    ("65+ / 65岁及以上", "65_plus"),
    ("Prefer not to say / 不愿透露", "prefer_not_to_say"),
]

RACE_CHOICES = [
    ("Malay / Bumiputera / 马来族或土著", "malay_bumiputera"),
    ("Chinese / 华裔", "chinese"),
    ("Indian / 印裔", "indian"),
    ("Mixed / Multiracial / 混血或多族裔", "mixed"),
    ("Other / 其他", "other"),
    ("Prefer not to say / 不愿透露", "prefer_not_to_say"),
]

EDUCATION_CHOICES = [
    ("High school or below / 高中及以下", "high_school_or_below"),
    ("Diploma / Vocational / 大专或技职文凭", "diploma_vocational"),
    ("Bachelor's degree / 本科学士", "bachelors"),
    ("Master's degree / 硕士", "masters"),
    ("Doctorate (PhD) / 博士", "doctorate"),
    ("Prefer not to say / 不愿透露", "prefer_not_to_say"),
]

OCCUPATION_CHOICES = [
    ("Student / 在校学生", "student"),
    ("Technology & Engineering / 科技与工程", "tech_engineering"),
    ("Business, Finance & Consulting / 商业、金融与咨询", "business_finance"),
    ("Healthcare & Life Sciences / 医疗与生命科学", "healthcare"),
    ("Education & Research / 教育与科研", "education_research"),
    ("Creative, Media & Design / 创意、媒体与设计", "creative_media"),
    ("Service, Retail & Operations / 服务、零售与运营", "service_operations"),
    ("Self-employed / Freelance / 自由职业或个体户", "self_employed"),
    ("Unemployed / Retired / 待业或退休", "unemployed_retired"),
    ("Other / 其他", "other"),
    ("Prefer not to say / 不愿透露", "prefer_not_to_say"),
]

_AGE_LABEL_MAP = {v: k for k, v in AGE_CHOICES}
_RACE_LABEL_MAP = {v: k for k, v in RACE_CHOICES}
_EDU_LABEL_MAP = {v: k for k, v in EDUCATION_CHOICES}
_OCC_LABEL_MAP = {v: k for k, v in OCCUPATION_CHOICES}


def _split_bilingual_label(label: str, lang_val: str = "en") -> str:
    if " / " not in label:
        return label
    en_part, zh_part = label.split(" / ", 1)
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
    return zh_part.strip() if is_zh else en_part.strip()


def format_profile_field_label(
    field: str,
    raw_value: Optional[str],
    lang_val: str = "en",
    bilingual: bool = True,
) -> str:
    val = (raw_value or "prefer_not_to_say").strip() or "prefer_not_to_say"
    maps = {
        "age": _AGE_LABEL_MAP,
        "race": _RACE_LABEL_MAP,
        "education_level": _EDU_LABEL_MAP,
        "occupation": _OCC_LABEL_MAP,
    }
    label = maps.get(field, {}).get(val, val)
    return label if bilingual else _split_bilingual_label(label, lang_val)


def build_register_panel():
    with gr.Column(visible=False) as register_panel:
        gr.Markdown(
            "## Participant Registration / 参与者注册\n"
            "Create a new key and fill in general demographic details (optional fields support *Prefer not to say / 不愿透露*)."
        )

        reg_status_box = gr.Textbox(
            label="Registration Status / 注册状态",
            value="",
            lines=1,
            interactive=False,
            visible=False,
        )

        reg_key_box = gr.Textbox(
            label="New Participant Key / 新参与者密钥",
            placeholder="e.g. participant_01",
            lines=1,
            interactive=True,
        )

        with gr.Row(equal_height=True):
            reg_age_dd = gr.Dropdown(
                label="Age Range / 年龄段",
                choices=AGE_CHOICES,
                value="prefer_not_to_say",
                interactive=True,
            )
            reg_race_dd = gr.Dropdown(
                label="Race / Ethnicity / 种族或族裔",
                choices=RACE_CHOICES,
                value="prefer_not_to_say",
                interactive=True,
            )

        with gr.Row(equal_height=True):
            reg_edu_dd = gr.Dropdown(
                label="Education Level / 教育程度",
                choices=EDUCATION_CHOICES,
                value="prefer_not_to_say",
                interactive=True,
            )
            reg_occ_dd = gr.Dropdown(
                label="Occupation / 职业类别",
                choices=OCCUPATION_CHOICES,
                value="prefer_not_to_say",
                interactive=True,
            )

        with gr.Row(equal_height=True):
            reg_back_btn = gr.Button("Back / 返回", variant="secondary", scale=1)
            reg_submit_btn = gr.Button("Register & Continue / 注册并继续", variant="primary", scale=1)

    return {
        "register_panel": register_panel,
        "reg_key_box": reg_key_box,
        "reg_age_dd": reg_age_dd,
        "reg_race_dd": reg_race_dd,
        "reg_edu_dd": reg_edu_dd,
        "reg_occ_dd": reg_occ_dd,
        "reg_status_box": reg_status_box,
        "reg_back_btn": reg_back_btn,
        "reg_submit_btn": reg_submit_btn,
    }


def open_register_updates(prefill_key: Optional[str] = None):
    return (
        gr.update(visible=False),  # init_panel
        gr.update(visible=False),  # lang_panel
        gr.update(visible=False),  # consent_panel
        gr.update(visible=False),  # questionnaire_panel
        gr.update(visible=False),  # voice_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=True),   # register_panel
        gr.update(visible=False),  # main_ui
        gr.update(visible=False),  # expired_panel
        gr.update(value=(prefill_key or "").strip()),
        "prefer_not_to_say",
        "prefer_not_to_say",
        "prefer_not_to_say",
        "prefer_not_to_say",
        gr.update(value="", visible=False),
        gr.update(value="", visible=False),
    )
