import os
from pathlib import Path

from core.dialogue_engine import LiveAudioEngine
from ui.main_view import build_ui

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "app.css"


def main() -> None:
    custom_css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    engine = LiveAudioEngine()
    demo = build_ui(custom_css=custom_css, engine=engine)
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
