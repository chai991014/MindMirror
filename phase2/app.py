from fastapi import FastAPI
from fastapi.responses import JSONResponse
import gradio as gr
import os
from pathlib import Path
import sys
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")

from phase2.core.dialogue_engine import LiveAudioEngine
from phase2.core.feature_extractor import get_feature_extractor
from phase2.core.personality_engine import get_personality_engine
from phase2.core.stream_handler import (
    get_active_draft_transcript,
    get_active_user_voice_state,
)
from phase2.services.admin_manager import get_key_language
from phase2.services.session_manager import (
    ACTIVE_KEY_LEASES,
    normalize_user_key,
    user_log_path
)
from phase2.ui.conversation_view import (
    build_notice_markdown,
    build_ocean_scores_markdown,
    build_stage_progress_markdown,
)
from phase2.ui.main_view import build_ui

try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass

ASSETS_DIR = BASE_DIR / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"
CSS_PATH = ASSETS_DIR / "app.css"

app = FastAPI()


@app.get("/api/live-hud")
async def api_live_hud(key: str = "", sid: str = "", lang: str = "en"):
    norm_key = normalize_user_key(key)
    eff_sid = (sid or "").strip()
    if not eff_sid and norm_key:
        lease = ACTIVE_KEY_LEASES.get(norm_key)
        if isinstance(lease, dict):
            eff_sid = str(lease.get("session_id") or "").strip()

    saved_lang = (get_key_language(norm_key, default="") or "").strip().lower() if norm_key else ""
    q_lang = (lang or "").strip().lower()
    eff_lang = saved_lang or ("zh" if q_lang.startswith("zh") else "en")

    speaking, rms = get_active_user_voice_state(norm_key, eff_sid) if (norm_key and eff_sid) else (False, 0.0)
    scores_path = user_log_path(norm_key, "scores.jsonl") if norm_key else None
    turns_path = user_log_path(norm_key, "turns.jsonl") if norm_key else None

    draft_u, draft_b, awaiting_greet = (
        get_active_draft_transcript(norm_key, eff_sid)
        if (norm_key and eff_sid)
        else ("", "", False)
    )
    draft_sig = f"{len(draft_u)}:{len(draft_b)}:{int(bool(awaiting_greet))}"

    def _stat_sig(p):
        if p and p.exists():
            st = p.stat()
            return f"{st.st_mtime_ns}:{st.st_size}"
        return ""

    return JSONResponse(
        {
            "ocean_md": build_ocean_scores_markdown(norm_key, eff_lang),
            "notice_md": build_notice_markdown(eff_lang),
            "stage_md": build_stage_progress_markdown(norm_key, eff_lang),
            "scores_sig": _stat_sig(scores_path),
            "turns_sig": _stat_sig(turns_path),
            "speaking": bool(speaking),
            "rms_pct": int(round(float(rms) * 100)),
            "draft_sig": draft_sig,
        },
        headers={"Cache-Control": "no-store"},
    )


def warmup_scoring_models() -> None:
    engine = get_personality_engine()
    extractor = get_feature_extractor()
    print(
        f"[SCORING_WARMUP] ready device={engine.device} models={list(engine.registry.keys())} "
        f"text_model={extractor.model_name}",
        flush=True,
    )


def main() -> None:
    custom_css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    warmup_scoring_models()
    engine = LiveAudioEngine()
    demo = build_ui(custom_css=custom_css, engine=engine)
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    gr.mount_gradio_app(app, demo, path="/")
    uvicorn.run(app, host=host, port=port, access_log=False)


if __name__ == "__main__":
    main()
