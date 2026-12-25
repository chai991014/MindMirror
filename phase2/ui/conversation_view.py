import json
import os
import time
from typing import Optional

import gradio as gr
from fastrtc import WebRTC

from phase1.utils import OCEAN_COLS
from phase2.core.stream_handler import (
    LiveGeminiStreamHandler,
    get_active_draft_transcript,
    get_active_user_voice_state,
)
from phase2.services.admin_manager import get_user_status
from phase2.services.questionnaire_store import(
    get_ocean_display_map,
    load_questionnaire_state
)
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    KEY_LEASE_TTL_SEC,
    clear_conversation_lease,
    format_messages,
    get_or_load_key_history,
    is_bot_audio_playing,
    new_session_id,
    normalize_user_key,
    prune_expired_leases,
    remaining_lease_sec,
    start_conversation_lease,
    user_dir,
    user_log_path,
)
from phase2.ui.register_view import format_profile_field_label


def build_rtc_configuration() -> dict:
    ice_servers: list[dict] = [
        {"urls": ["stun:stun.l.google.com:19302"]},
    ]
    turn_urls_raw = os.getenv("WEBRTC_TURN_URLS", "").strip()
    turn_user = os.getenv("WEBRTC_TURN_USERNAME", "").strip()
    turn_cred = os.getenv("WEBRTC_TURN_CREDENTIAL", "").strip()

    if turn_urls_raw:
        urls = [u.strip() for u in turn_urls_raw.split(",") if u.strip()]
        if urls:
            entry: dict = {"urls": urls}
            if turn_user and turn_cred:
                entry["username"] = turn_user
                entry["credential"] = turn_cred
            ice_servers.append(entry)

    extra_json = os.getenv("WEBRTC_ICE_SERVERS_JSON", "").strip()
    if extra_json:
        try:
            extra_servers = json.loads(extra_json)
            if isinstance(extra_servers, list):
                ice_servers.extend(extra_servers)
        except json.JSONDecodeError:
            pass

    return {"iceServers": ice_servers}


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


def build_ocean_scores_markdown(user_key: Optional[str], lang_val: str = "en") -> str:
    key = normalize_user_key(user_key)
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
    q_state = load_questionnaire_state(key) if key else None
    bfi_map = get_ocean_display_map(q_state)
    bfi_str = _format_ocean_compact(bfi_map)

    mirror_pred, lgbm_pred = _load_latest_pred_ocean(key)
    mirror_str = _format_ocean_compact(mirror_pred)
    lgbm_str = _format_ocean_compact(lgbm_pred)

    if is_zh:
        return (
            f"**BFI-44 OCEAN score:** {bfi_str}  \n"
            f"**模型预测 (MirrorNet):** {mirror_str}  \n"
            f"**模型预测 (Acoustic LGBM):** {lgbm_str}\n\n"
            
            "<div style='text-align: center;'>"
            "<span style='display: inline-block; font-size: 1.15rem; line-height: 1.4; "
            "padding: 4px 12px; border-radius: 8px; "
            "background: rgba(245, 158, 11, 0.12); "
            "border: 1px solid rgba(245, 158, 11, 0.35);'>"
            "<strong>⚠️ 提示：</strong>聊到会话提示弹窗出现为止。"
            "</span></div>"
        )
    return (
        f"**BFI-44 OCEAN score:** {bfi_str}  \n"
        f"**Model Pred (MirrorNet):** {mirror_str}  \n"
        f"**Model Pred (Acoustic LGBM):** {lgbm_str}\n\n"
        
        "<div style='text-align: center;'>"
        "<span style='display: inline-block; font-size: 1.15rem; line-height: 1.4; "
        "padding: 4px 12px; border-radius: 8px; "
        "background: rgba(245, 158, 11, 0.12); "
        "border: 1px solid rgba(245, 158, 11, 0.35);'>"
        "<strong>⚠️ NOTE:</strong> chat until session notice pops out."
        "</span></div>"
    )


def refresh_ocean_on_enter(locked_key: Optional[str], lang_val: Optional[str], main_ui_visible: bool):
    if not main_ui_visible:
        return gr.skip(), gr.skip()
    key = normalize_user_key(locked_key)
    if not key:
        return gr.skip(), gr.skip()
    md = build_ocean_scores_markdown(key, lang_val or "en")
    return md, md


def enter_conversation_updates(
    selected_key: str,
    selected_lang: str,
    selected_voice: str = "male",
):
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
        gr.update(visible=False),  # profile_panel
        gr.update(visible=False),  # admin_panel
        gr.update(visible=True),   # main_ui
        gr.update(visible=False),  # expired_panel
        messages,
        0,
        sid,
        f"Initialized as '{selected_key}' ({norm_lang}) · Session {sid} · Prior turns: {len(history)}.",
        gr.update(value="", visible=False),
        f"{int(KEY_LEASE_TTL_SEC)}s",
        selected_voice,
    )


def build_profile_summary_markdown(
        user_key: Optional[str],
        lang_val: str = "en",
        include_model_pred: bool = False,
) -> str:
    key = normalize_user_key(user_key)
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
    if not key:
        return "### Profile & BFI-44 OCEAN\n- *No key*" if not is_zh else "### 个人资料与 BFI-44 OCEAN\n- *未选择 Key*"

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
    ocean_line = ", ".join(
        f"`{trait[0].upper()}={ocean[trait]}`" for trait in OCEAN_COLS
    )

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
                "\n> ⚠️ **建议在安静的环境下尽量一次性完成本次交互测试，以获得更连贯的体验和稳定的语音效果。"
                "若中途不便继续，之后随时可以使用同一 Key 登录，从上次中断处接着聊。**\n\n"
            )
        else:
            pred_block = (
                "\n> ⚠️ **For a smoother experience and consistent audio quality, we recommend completing this session "
                "in one sitting in a quiet environment. If you need to step away, you can sign back in with "
                "the same key anytime to pick up where you left off.**\n\n"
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
    is_zh = str(lang_val or "").strip().lower().startswith("zh")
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
        voice_header_md = gr.Markdown(t["header"])
        voice_radio = gr.Radio(
            choices=t["choices"],
            value="male",
            label=t["label"],
            interactive=True,
        )
        with gr.Row():
            voice_back_btn = gr.Button(t["back"], variant="secondary", visible=False)
            voice_continue_btn = gr.Button(t["continue"], variant="primary")

    return {
        "profile_panel": profile_panel,
        "profile_summary_md": profile_summary_md,
        "voice_header_md": voice_header_md,
        "voice_radio": voice_radio,
        "voice_back_btn": voice_back_btn,
        "voice_continue_btn": voice_continue_btn,
    }


def _render_speaking_wave_html(is_speaking: bool, rms_level: float) -> str:
    bar_count = 21
    if not is_speaking:
        level = 0
    else:
        level = max(1, min(4, int(rms_level * 4) + 1))

    active_cls = f"is-speaking level-{level}" if is_speaking else "is-idle level-0"
    mid = (bar_count - 1) / 2.0
    bar_items: list[str] = []
    for idx in range(bar_count):
        # Smoothly stagger phase from center outward so it reads like a wave
        dist = abs(idx - mid) / max(mid, 1.0)
        delay_sec = round(dist * 0.28, 3)
        bar_items.append(
            f'<span class="mm-wave-bar bar-{idx + 1}" style="animation-delay: {delay_sec}s;"></span>'
        )

    bars = "".join(bar_items)
    label = f"Speaking · RMS {int(round(rms_level * 100))}%" if is_speaking else "Ready"
    label_html = f'<span class="mm-wave-label">{label}</span>' if label else ""
    return (
        f'<div class="mm-wave-wrap {active_cls}" data-level="{level}">'
        f'<div class="mm-wave-bars">{bars}</div>'
        f"{label_html}"
        f"</div>"
    )


def sync_transcript(
    last_count: Optional[int],
    locked_key: Optional[str],
    session_id: Optional[str],
    current_messages: Optional[list[dict]],
    main_ui_visible: bool,
    current_wave_html: Optional[str] = None,
    lang_val: Optional[str] = "en",
    last_ocean_md: Optional[str] = None,
):
    idle_wave_html = _render_speaking_wave_html(False, 0.0)

    if not main_ui_visible:
        return (
            gr.skip(),
            (last_count if isinstance(last_count, int) else 0),
            gr.skip(),
            gr.skip(),
            gr.skip(),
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
        return (
            gr.skip(),
            prev_count,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    _sync_t0 = time.monotonic()
    key = normalize_user_key(locked_key)
    next_ocean_md = build_ocean_scores_markdown(key, lang_val or "en") if key else ""
    if key and next_ocean_md != (last_ocean_md or ""):
        ocean_md_out, last_ocean_out = next_ocean_md, next_ocean_md
    else:
        ocean_md_out, last_ocean_out = gr.skip(), gr.skip()

    if key and get_user_status(key) == "completed":
        ACTIVE_KEY_LEASES.pop(key, None)
        reason_text = (
            f"Session `{sid}` for key **`{key}`** has been completed. "
            f"Return to the start screen and enter your key to view OCEAN predictions.\n\n"
            f"密钥 **`{key}`** 的会话（`{sid}`）已完成；返回起始页后重新输入密钥可查看预测结果。"
        )
        return (
            gr.skip(),
            prev_count,
            f"Session {sid} for key '{key}' is no longer active.",
            gr.update(visible=False),
            gr.update(visible=True),
            reason_text,
            "0s (Completed)",
            idle_wave_html,
            ocean_md_out,
            last_ocean_out,
        )

    now_ts = time.monotonic()
    prune_expired_leases(now_ts)
    lease_info = ACTIVE_KEY_LEASES.get(key)
    if not isinstance(lease_info, dict):
        print(
            f"[DBG_SYNC] expired_return key={key} sid={sid} dt={time.monotonic() - _sync_t0:.3f}s "
            f"leases={list(ACTIVE_KEY_LEASES.keys())}",
            flush=True,
        )

        clear_conversation_lease(key, sid)
        reason_text = (
            f"Session `{sid}` for key **`{key}`** expired due to inactivity. "
            "Click **Return to Start Screen** below, then re-enter your key to resume chat.\n\n"
            f"密钥 **`{key}`** 的会话（`{sid}`）因长时间无操作已过期。 "
            "请点击下方 **Return to Start Screen** 返回起始页，再输入同一密钥继续测试。"
        )
        return (
            gr.skip(),
            prev_count,
            f"Session {sid} for key '{key}' has expired.",
            gr.update(visible=False),
            gr.update(visible=True),
            reason_text,
            "0s (Expired)",
            idle_wave_html,
            ocean_md_out,
            last_ocean_out,
        )

    active_sid = str(lease_info.get("session_id") or "").strip()
    if active_sid and active_sid != sid:
        _sync_dt = time.monotonic() - _sync_t0
        if _sync_dt > 0.2:
            print(f"[DBG_SYNC_SLOW] key={key} sid={sid} dt={_sync_dt:.3f}s", flush=True)
        reason_text = (
            f"Session `{sid}` for key **`{key}`** was replaced by a newer session (`{active_sid}`). "
            "Click **Return to Start Screen** below, then re-enter your key to resume chat.\n\n"
            f"密钥 **`{key}`** 的会话（`{sid}`）已被新会话（`{active_sid}`）替换。 "
            "请点击下方 **Return to Start Screen** 返回起始页，再输入同一密钥继续测试。"
        )
        return (
            gr.skip(),
            prev_count,
            f"Session {sid} for key '{key}' is no longer active.",
            gr.update(visible=False),
            gr.update(visible=True),
            reason_text,
            "0s (Replaced)",
            idle_wave_html,
            ocean_md_out,
            last_ocean_out,
        )

    playing_now = is_bot_audio_playing(key, now_ts)
    rem = remaining_lease_sec(key, sid)
    countdown_text = f"{rem}s (Playing)" if playing_now else f"{rem}s"

    is_speaking, rms_level = get_active_user_voice_state(key, sid)
    wave_html = _render_speaking_wave_html(is_speaking, rms_level)
    wave_out = gr.skip() if current_wave_html == wave_html else wave_html

    history = get_or_load_key_history(key)
    raw_draft_user, raw_draft_bot, awaiting_greeting = get_active_draft_transcript(key, sid)
    draft_user = raw_draft_user.lstrip()
    draft_bot = raw_draft_bot.lstrip()

    messages = format_messages(key, history)
    if draft_user.strip():
        messages.append({"role": "user", "content": f"[{key}] {draft_user} …"})
    elif awaiting_greeting and draft_bot.strip():
        messages.append({"role": "user", "content": f"[{key}] [Greeting]"})
    if draft_bot.strip():
        messages.append({"role": "assistant", "content": f"{draft_bot} …"})

    if current_messages == messages and len(history) == prev_count:
        return (
            gr.skip(),
            prev_count,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            countdown_text,
            wave_out,
            ocean_md_out,
            last_ocean_out,
        )

    has_draft = bool(draft_user.strip() or draft_bot.strip())
    status_text = (
        f"User '{key}' · Session {sid} · Completed turns: {len(history)} · Streaming..."
        if has_draft
        else f"User '{key}' · Session {sid} · Completed turns: {len(history)}"
    )

    return (
        messages,
        len(history),
        status_text,
        gr.skip(),
        gr.update(visible=False),
        gr.skip(),
        countdown_text,
        wave_out,
        ocean_md_out,
        last_ocean_out,
    )


def build_conversation_panel(handler: LiveGeminiStreamHandler):
    with gr.Column(visible=False) as main_ui:
        with gr.Row(visible=False):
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

        with gr.Row(visible=False):
            status_box = gr.Textbox(
                label="Status",
                value="Waiting for initialization...",
                interactive=False,
            )

        ocean_scores_md = gr.Markdown(
            value=build_ocean_scores_markdown("", "en"),
            elem_id="ocean-scores-bar",
        )

        chatbot = gr.Chatbot(
            label="Conversation History",
            height=300,
            type="messages",
            allow_tags=False,
            autoscroll=True,
            elem_id="chat-history",
        )

        gr.Markdown("<div style='text-align: center;'><strong>Mic Audio / 麦克风</strong></div>")

        speaking_wave = gr.HTML(
            value=_render_speaking_wave_html(False, 0.0),
            elem_id="speaking-wave",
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
            rtc_configuration=build_rtc_configuration(),
        )

    return {
        "main_ui": main_ui,
        "lang_dd": lang_dd,
        "locked_key_box": locked_key_box,
        "expiry_countdown_box": expiry_countdown_box,
        "status_box": status_box,
        "ocean_scores_md": ocean_scores_md,
        "webrtc": webrtc,
        "speaking_wave": speaking_wave,
        "chatbot": chatbot,
        "handler": handler,
    }
