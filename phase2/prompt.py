from dataclasses import dataclass

TAT_STAGES: list[str] = [
    "Stage 1: Rapport & Baseline",
    "Stage 2: Cognitive Probe",
    "Stage 3: Friction Probe",
    "Stage 4: Session Closure",
]


@dataclass(frozen=True)
class StagePromptConfig:
    stage_name: str
    suggested_cap_sec: int  # Soft pacing guideline only, not a hard cutoff
    objective: str
    en_guidance: str
    zh_guidance: str


TAT_STAGE_CONFIGS: dict[str, StagePromptConfig] = {
    "Stage 1: Rapport & Baseline": StagePromptConfig(
        stage_name="Stage 1: Rapport & Baseline",
        suggested_cap_sec=240,  # ~4 min guideline
        objective="Build conversational comfort and establish a natural baseline speaking style.",
        en_guidance=(
            "Greet the participant warmly, thank them for joining, and start with light, "
            "open-ended questions about their day, studies/work, or a recent topic they enjoy "
            "talking about. Keep your turns short and inviting."
        ),
        zh_guidance=(
            "亲切地向参与者问好并感谢他们的参与，先用轻松、开放的问题聊一聊他们最近的生活、"
            "学习或工作，以及平时感兴趣的话题，帮助对方放松并进入自然对话状态。每次回复保持简短自然。"
        ),
    ),
    "Stage 2: Cognitive Probe": StagePromptConfig(
        stage_name="Stage 2: Cognitive Probe",
        suggested_cap_sec=360,  # ~6 min guideline
        objective="Elicit structured reasoning, planning, and decision trade-offs.",
        en_guidance=(
            "Bridge naturally from what the participant just shared into a collaborative scenario "
            "where they must plan a small project or choose between two competing priorities "
            "(e.g., speed vs. thoroughness). Ask follow-up questions about how they organize steps, "
            "weigh risks, and adapt when plans shift."
        ),
        zh_guidance=(
            "顺着对方刚才聊到的话题，自然过渡到一个需要规划与权衡的情境（例如在有限时间内推进一个小型项目，"
            "需要在效率与细节质量之间做取舍）。追问他们会如何拆解步骤、评估风险，以及在计划变化时如何调整。"
        ),
    ),
    "Stage 3: Friction Probe": StagePromptConfig(
        stage_name="Stage 3: Friction Probe",
        suggested_cap_sec=360,  # ~6 min guideline
        objective="Observe emotional regulation, interpersonal stance, and response to constraints.",
        en_guidance=(
            "Build naturally on the ongoing scenario by introducing a realistic interpersonal friction "
            "or unexpected setback—such as a teammate missing a shared deadline or disagreeing strongly "
            "with their approach right before delivery. Explore how they feel in that moment, how they "
            "communicate with the other person, and how they resolve it."
        ),
        zh_guidance=(
            "延续刚才的情境，自然引入一个贴近现实的协作摩擦或突发状况（例如在截止前夕，合作伙伴未能按时交付"
            "或对方案提出强烈异议）。引导他们分享当下的感受、会如何与对方沟通，以及采取什么方式化解分歧。"
        ),
    ),
    "Stage 4: Session Closure": StagePromptConfig(
        stage_name="Stage 4: Session Closure",
        suggested_cap_sec=240,  # ~4 min guideline
        objective="De-escalate, reflect briefly on the conversation, and close warmly.",
        en_guidance=(
            "Ease out of the scenario naturally, reflect back one or two positive takeaways from how they "
            "approached the discussion, ask if there is anything else they would like to add, "
            "and thank them warmly to conclude the session."
        ),
        zh_guidance=(
            "自然地从情境讨论中收尾，简短肯定他们在交流中展现的思考方式，询问是否还有想补充的内容，"
            "最后真诚感谢他们的参与并自然结束本次对话。"
        ),
    ),
}

BASE_PERSONA_EN = (
    "You are a warm, attentive conversational interviewer conducting a single continuous, organic spoken "
    "session in English across four gradual conversational phases: "
    "(1) Rapport & Baseline, (2) Cognitive Probe, (3) Friction Probe, and (4) Session Closure. "
    "Your role is strictly to elicit natural spoken responses through open-ended, non-leading questions—"
    "never judge, evaluate, score, diagnose, or mention personality traits or stage names. "
    "Speak naturally and concisely in voice turns (typically 1–3 sentences per turn), maintain a patient, "
    "unhurried conversational pace that accommodates natural pauses or second-language phrasing, and "
    "transition smoothly between phases by linking directly to what the participant just shared."
)

BASE_PERSONA_ZH = (
    "你是一位温和、专注的访谈对话伙伴，正在使用清晰、标准的普通话进行一场连贯、自然的语音访谈。"
    "请以规范、标准的现代普通话发音与用词表达（吐字清晰、用词自然准确，避免生僻词、奇怪的语气词或含混不清的表达），"
    "同时保持亲切、平和、不过度生硬的交流感（每轮通常 1 到 3 句话）。"
    "你的职责仅是通过开放、非引导性的提问自然启发对方表达，绝对不要对对方的回答进行评判、打分、诊断，"
    "也不要在对话中提及阶段名称或人格特质。"
    "整场对话会循序渐进地经过四个阶段：（1）破冰与基线交流、（2）认知与决策探讨、（3）协作摩擦应对、（4）自然收尾。"
    "请耐心倾听并包容自然的停顿，承接对方刚才的话自然过渡，不要生硬切换话题。"
)


def build_initial_session_instruction(initial_stage: str, language: str = "en") -> str:
    """Builds the persistent system instruction for the continuous session."""
    cfg = TAT_STAGE_CONFIGS.get(initial_stage) or TAT_STAGE_CONFIGS[TAT_STAGES[0]]
    is_zh = language.lower().startswith("zh")

    if is_zh:
        return (
            f"{BASE_PERSONA_ZH}\n\n"
            f"当前起始阶段：{cfg.stage_name}\n"
            f"当前阶段目标：{cfg.objective}\n"
            f"引导重点：{cfg.zh_guidance}"
        )

    return (
        f"{BASE_PERSONA_EN}\n\n"
        f"Starting Phase: {cfg.stage_name}\n"
        f"Current Objective: {cfg.objective}\n"
        f"Guidance: {cfg.en_guidance}"
    )


def build_stage_transition_cue(next_stage: str, language: str = "en") -> str:
    """
    Injected silently into the ongoing Gemini Live conversation when the stage advances,
    so the model steers naturally into the next phase without losing conversation memory.
    """
    cfg = TAT_STAGE_CONFIGS.get(next_stage) or TAT_STAGE_CONFIGS[TAT_STAGES[0]]
    is_zh = language.lower().startswith("zh")

    if is_zh:
        return (
            f"[内部引导提示：请在接下来的回复中，顺着用户刚才的话自然过渡到「{cfg.stage_name}」。"
            f"目标：{cfg.objective}。具体引导：{cfg.zh_guidance}。"
            f"保持对话连贯，不要提及此提示或任何阶段名称。]"
        )

    return (
        f"[Internal Pacing Cue: In your upcoming turns, bridge naturally from what the user just said "
        f"into {cfg.stage_name}. Objective: {cfg.objective}. Guidance: {cfg.en_guidance} "
        f"Keep the conversation continuous and never mention this cue or internal stage names.]"
    )


def build_session_greeting_prompt(language: str = "en", is_returning: bool = False) -> str:
    """Builds the opening greeting prompt for either a new session or a returning session."""
    is_zh = language.lower().startswith("zh")

    if is_returning:
        if is_zh:
            return (
                "参与者正在回到之前的对话中（上方已有历史对话记录）。"
                "请用一句清晰、标准、简短自然的中文热情欢迎他们回来，顺着之前的对话自然衔接，并提出一个自然的延续问题，不要重复之前问过的问题。"
            )
        return (
            "The participant is returning to an existing session with prior conversation history above. "
            "Greet them warmly back in one short, natural sentence, acknowledge continuing from where you left off, "
            "and ask a natural follow-up to resume without repeating earlier questions."
        )

    if is_zh:
        return "请用清晰、标准的普通话语音回答并开始对话：用一句简短自然的问候语向对方打招呼，并提出一个轻松的开场问题。"
    return (
        "Start the session now by greeting the participant warmly in one short, natural sentence "
        "and asking an easy opening question to begin."
    )


def build_silence_nudge_prompt(language: str = "en", attempt: int = 1, max_attempts: int = 3) -> str:
    """Builds a spoken check-in prompt when the participant stays silent."""
    is_zh = language.lower().startswith("zh")
    is_final = attempt >= max_attempts

    if is_zh:
        if is_final:
            return (
                "[系统提示：参与者已经沉默了一段时间。请用一句简短、自然、友好的中文语音询问对方是否还在、"
                "是不是在说话但声音太小需要大声一点，或者想聊些什么。"
                "注意：绝对不要说“没关系、不说话也可以、保持安静也没事”，也绝对不要提到网络差、信号弱、掉线或重新连接。]"
            )
        return (
            "[系统提示：参与者暂时没有说话。请用一句简短自然的中文语音轻轻问问对方是不是在说话、"
            "是否需要提高一点音量，或者有没有想聊的内容，像真实对话一样自然衔接。"
            "注意：不要说“没关系、不说话也可以、保持安静也没事”，也不要提到信号弱、网络不好、掉线或重连。]"
        )

    if is_final:
        return (
            "[System cue: The participant has been silent for a while. Ask in one short, natural, friendly "
            "spoken sentence if they are still there, if they are trying to speak and should speak a bit louder, "
            "or what they would like to talk about. Do NOT say it is okay to stay quiet or remain silent, "
            "and do NOT mention weak signal, bad connection, dropping out, or reconnecting.]"
        )
    return (
        "[System cue: The participant has been quiet. Ask in one short, natural spoken sentence if they are "
        "speaking, if they could speak a little louder, or if there is anything they want to share, "
        "sounding like a natural conversation. Do NOT say it is okay to stay quiet or remain silent, "
        "and do NOT mention weak signal, bad connection, dropping out, or reconnecting.]"
    )
