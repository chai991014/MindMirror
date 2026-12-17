from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

from phase2.services.session_manager import normalize_user_key, user_dir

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

# Keyed by normalized_user_key -> dict(key, language, answers, completed, updated_at)
QUESTIONNAIRE_STATES: dict[str, dict] = {}


def questions_for_lang(lang: str) -> list[str]:
    return QUESTIONS_ZH if str(lang or "").strip().lower().startswith("zh") else QUESTIONS_EN


def choices_for_lang(lang: str) -> list[str]:
    return RATING_CHOICES_ZH if str(lang or "").strip().lower().startswith("zh") else RATING_CHOICES_EN


def rating_to_choice(rating: Optional[int], lang: str) -> Optional[str]:
    if not isinstance(rating, int) or not (1 <= rating <= 5):
        return None
    choices = choices_for_lang(lang)
    return choices[rating - 1]


def choice_to_rating(choice) -> Optional[int]:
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


def pad_ratings(raw_answers: Optional[list]) -> list[Optional[int]]:
    items = list(raw_answers or [])
    return [choice_to_rating(items[i]) if i < len(items) else None for i in range(NUM_QUESTIONS)]


def unanswered_indices(ratings: list[Optional[int]]) -> list[int]:
    return [idx + 1 for idx, val in enumerate(ratings) if val is None]


def has_any_answer(ratings: list[Optional[int]]) -> bool:
    return any(val is not None for val in ratings)


def questionnaire_file_path(user_key: str) -> Path:
    return user_dir(user_key) / "questionnaire.json"


def load_questionnaire_state(user_key: str) -> Optional[dict]:
    key = normalize_user_key(user_key)
    if not key:
        return None
    if key in QUESTIONNAIRE_STATES:
        return QUESTIONNAIRE_STATES[key]

    path = questionnaire_file_path(key)
    if not path.exists():
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(raw, dict):
        return None

    answers = raw.get("answers")
    if not isinstance(answers, list):
        answers = []

    state = {
        "key": key,
        "language": "zh" if str(raw.get("language") or "").strip().lower().startswith("zh") else "en",
        "answers": [choice_to_rating(a) for a in answers],
        "completed": bool(raw.get("completed", False)),
        "updated_at": str(raw.get("updated_at") or ""),
    }
    QUESTIONNAIRE_STATES[key] = state
    return state


def save_questionnaire_state(
    user_key: str,
    language: str,
    answers: list,
    completed: bool,
) -> dict:
    key = normalize_user_key(user_key)
    norm_lang = "zh" if str(language or "").strip().lower().startswith("zh") else "en"
    clean_answers = [choice_to_rating(a) for a in answers]
    state = {
        "key": key,
        "language": norm_lang,
        "answers": clean_answers,
        "completed": bool(completed),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    QUESTIONNAIRE_STATES[key] = state

    target_dir = user_dir(key)
    target_dir.mkdir(parents=True, exist_ok=True)
    questionnaire_file_path(key).write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return state


def clear_questionnaire_state(user_key: str, delete_file: bool = True) -> None:
    key = normalize_user_key(user_key)
    if not key:
        return
    QUESTIONNAIRE_STATES.pop(key, None)
    if delete_file:
        path = questionnaire_file_path(key)
        if path.exists():
            path.unlink(missing_ok=True)
