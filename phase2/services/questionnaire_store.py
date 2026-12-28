from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

from phase1.utils import OCEAN_COLS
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

_RAW_TRAIT_TO_OCEAN: dict[str, str] = {
    "O": "openness",
    "C": "conscientiousness",
    "E": "extraversion",
    "A": "agreeableness",
    "N": "neuroticism",
}


def _resolve_assets_dir() -> Path:
    phase2_assets = Path(__file__).resolve().parents[1] / "assets"
    if (phase2_assets / "bfi44_en.json").exists():
        return phase2_assets
    cwd_assets = Path.cwd() / "phase2" / "assets"
    if (cwd_assets / "bfi44_en.json").exists():
        return cwd_assets
    return Path.cwd() / "assets"


def _load_bfi_items(filename: str) -> list[dict]:
    path = _resolve_assets_dir() / filename
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 44:
        raise ValueError(f"Expected 44 BFI items in {path}, got {len(data) if isinstance(data, list) else type(data)}")
    ordered = sorted(data, key=lambda item: int(item["id"]))
    return ordered


BFI_ITEMS_EN: list[dict] = _load_bfi_items("bfi44_en.json")
BFI_ITEMS_ZH: list[dict] = _load_bfi_items("bfi44_zh.json")

QUESTIONS_EN: list[str] = [f"{item['id']}. {item['text']}" for item in BFI_ITEMS_EN]
QUESTIONS_ZH: list[str] = [f"{item['id']}. {item['text']}" for item in BFI_ITEMS_ZH]

NUM_QUESTIONS: int = len(BFI_ITEMS_EN)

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


def score_bfi44(ratings: list[Optional[int]]) -> Optional[dict]:
    padded = pad_ratings(ratings)
    if any(val is None for val in padded):
        return None

    item_scores: dict[int, int] = {}
    trait_vals: dict[str, list[int]] = {trait: [] for trait in OCEAN_COLS}

    for idx, item in enumerate(BFI_ITEMS_EN):
        item_id = int(item["id"])
        raw_val = int(padded[idx])
        scored_val = (6 - raw_val) if bool(item.get("reverse", False)) else raw_val
        item_scores[item_id] = scored_val
        raw_trait = str(item["trait"]).strip().upper()
        trait = _RAW_TRAIT_TO_OCEAN.get(raw_trait, raw_trait.lower())
        if trait in trait_vals:
            trait_vals[trait].append(scored_val)

    means_1_to_5 = {
        trait: round(sum(vals) / len(vals), 4)
        for trait, vals in trait_vals.items()
        if vals
    }
    norm_0_to_1 = {
        trait: round((score - 1.0) / 4.0, 4)
        for trait, score in means_1_to_5.items()
    }
    return {
        "mean_1_to_5": means_1_to_5,
        "norm_0_to_1": norm_0_to_1,
        "item_scored": item_scores,
    }


def get_ocean_display_map(
    state: Optional[dict],
    placeholder: str = "-",
) -> dict[str, str]:
    empty = {trait: placeholder for trait in OCEAN_COLS}
    if not isinstance(state, dict):
        return empty

    answers = pad_ratings(state.get("answers"))
    if not state.get("completed") or unanswered_indices(answers):
        return empty

    scores = state.get("scores")
    if not isinstance(scores, dict):
        scores = score_bfi44(answers)
    if not isinstance(scores, dict):
        return empty

    values = scores.get("norm_0_to_1") or {}

    result: dict[str, str] = {}
    for trait in OCEAN_COLS:
        val = values.get(trait)
        result[trait] = f"{float(val):.2f}" if isinstance(val, (int, float)) else placeholder
    return result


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

    clean_answers = pad_ratings(answers)
    completed = bool(raw.get("completed", False)) and not unanswered_indices(clean_answers)
    scores = raw.get("scores") if completed else None
    if completed and not isinstance(scores, dict):
        scores = score_bfi44(clean_answers)

    state = {
        "key": key,
        "language": "zh" if str(raw.get("language") or "").strip().lower().startswith("zh") else "en",
        "answers": clean_answers,
        "scores": scores,
        "completed": completed,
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
    raw_lang = str(language or "").strip().lower()
    norm_lang = "zh" if (raw_lang.startswith("zh") or "中文" in raw_lang) else "en"
    clean_answers = pad_ratings(answers)
    is_done = bool(completed) and not unanswered_indices(clean_answers)
    scores = score_bfi44(clean_answers) if is_done else None

    state = {
        "key": key,
        "language": norm_lang,
        "answers": clean_answers,
        "scores": scores,
        "completed": is_done,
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
