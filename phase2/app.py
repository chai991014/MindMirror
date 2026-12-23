import os
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")

from phase2.core.dialogue_engine import LiveAudioEngine
from phase2.core.feature_extractor import get_feature_extractor
from phase2.core.personality_engine import get_personality_engine
from phase2.ui.main_view import build_ui

try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"
CSS_PATH = ASSETS_DIR / "app.css"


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
    demo.launch(
        server_name=host,
        server_port=port,
        favicon_path=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
        allowed_paths=[str(ASSETS_DIR)],
    )


if __name__ == "__main__":
    main()
