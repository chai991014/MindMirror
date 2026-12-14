from collections import defaultdict
import gradio as gr
import numpy as np
from fastrtc import AdditionalOutputs, ReplyOnPause, WebRTC

from dialogue_engine import LiveAudioEngine
from prompt import TAT_STAGES, build_initial_session_instruction

engine = LiveAudioEngine()

MIN_TURN_RMS = 0.025
MIN_TURN_SEC = 0.6

# Per-session chat history keyed by webrtc_id
SESSION_HISTORIES: dict[str, list[dict]] = defaultdict(list)


def _normalize_float32_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / (32768.0 if peak <= 32768.0 else peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def _to_24k_1xN_float32(samples: np.ndarray) -> np.ndarray:
    norm = _normalize_float32_mono(samples)
    return norm.reshape(1, -1).astype(np.float32)


def _unpack_handler_args(args: tuple) -> tuple[str | None, str, str]:
    if len(args) >= 3:
        webrtc_id, stage, language = args[0], args[1], args[2]
    elif len(args) == 2:
        webrtc_id, stage, language = None, args[0], args[1]
    elif len(args) == 1:
        webrtc_id, stage, language = None, args[0], "en"
    else:
        webrtc_id, stage, language = None, TAT_STAGES[0], "en"
    return webrtc_id, (stage or TAT_STAGES[0]), (language or "en")


async def voice_reply(audio: tuple[int, np.ndarray], *args):
    if audio is None:
        return

    webrtc_id, stage, language = _unpack_handler_args(args)
    session_key = str(webrtc_id or "default")

    src_sr, samples = audio
    norm_samples = _normalize_float32_mono(samples)
    duration_sec = norm_samples.size / float(src_sr) if src_sr else 0.0
    rms = float(np.sqrt(np.mean(norm_samples ** 2))) if norm_samples.size else 0.0

    if duration_sec < MIN_TURN_SEC or rms < MIN_TURN_RMS:
        yield AdditionalOutputs(
            (
                session_key,
                f"**[Ignored noise]** ({stage} · `{language}`)",
                f"Skipped low-energy/short clip (dur={duration_sec:.2f}s, rms={rms:.4f})",
                f"Ignored noise (dur={duration_sec:.2f}s, rms={rms:.4f})",
            )
        )
        return

    instruction = build_initial_session_instruction(stage, language)
    print(
        f"[FASTRTC] id={session_key} stage={stage!r} lang={language!r} "
        f"dur={duration_sec:.2f}s rms={rms:.4f}",
        flush=True,
    )

    reply_audio, user_text, bot_text, status = await engine.run_audio_turn(
        (int(src_sr), norm_samples),
        system_instruction=instruction,
    )
    print(f"[FASTRTC] status={status} | you={user_text!r} | bot={bot_text!r}", flush=True)

    user_msg = f"**[{stage} · {language}]**\n{user_text or '_[no transcript]_'}"
    bot_msg = bot_text or "_[no 24 kHz audio returned]_"
    yield AdditionalOutputs((session_key, user_msg, bot_msg, status))

    if reply_audio is not None:
        out_sr, out_samples = reply_audio
        yield (int(out_sr), _to_24k_1xN_float32(out_samples))


def handle_additional_output(payload):
    if not payload:
        return list(SESSION_HISTORIES["default"]), ""

    if isinstance(payload, (tuple, list)) and len(payload) == 4:
        session_key, user_msg, bot_msg, status = payload
    elif isinstance(payload, (tuple, list)) and len(payload) == 3:
        session_key, user_msg, bot_msg = "default", payload[0], payload[1]
        status = payload[2]
    else:
        return list(SESSION_HISTORIES["default"]), ""

    history = SESSION_HISTORIES[str(session_key)]
    history.append({"role": "user", "content": str(user_msg)})
    history.append({"role": "assistant", "content": str(bot_msg)})
    return list(history), str(status)


def handle_language_change(language: str):
    print(f"[UI] Language changed to: {language!r}", flush=True)
    return f"Language set to {language}"


def clear_chat():
    print("[UI] Clear Chat clicked", flush=True)
    SESSION_HISTORIES.clear()
    return [], "Conversation cleared."


def build_ui() -> gr.Blocks:
    handler = ReplyOnPause(voice_reply)

    with gr.Blocks(title="MindMirror — Live Voice Chatbox") as demo:
        gr.Markdown("### MindMirror Live Voice Dialogue (FastRTC + Chatbox)")

        with gr.Row():
            stage_dd = gr.Dropdown(
                choices=TAT_STAGES,
                value=TAT_STAGES[0],
                label="TAT Stage",
                interactive=True,
            )
            lang_dd = gr.Dropdown(
                choices=["en", "zh"],
                value="en",
                label="Language",
                interactive=True,
            )
            clear_btn = gr.Button("Clear Chat", variant="secondary", interactive=True)

        with gr.Row():
            webrtc = WebRTC(
                mode="send-receive",
                modality="audio",
                label="Live Voice Stream",
            )

        status_box = gr.Textbox(label="Turn Status", interactive=False)

        chatbot = gr.Chatbot(
            label="Conversation History",
            height=420,
            type="messages",
            allow_tags=False,
        )

        webrtc.stream(
            fn=handler,
            inputs=[webrtc, stage_dd, lang_dd],
            outputs=[webrtc],
        )
        webrtc.on_additional_outputs(
            fn=handle_additional_output,
            outputs=[chatbot, status_box],
            queue=False,
            show_progress="hidden",
        )
        lang_dd.change(
            fn=handle_language_change,
            inputs=[lang_dd],
            outputs=[status_box],
            queue=True,
        )
        clear_btn.click(
            fn=clear_chat,
            inputs=None,
            outputs=[chatbot, status_box],
            queue=True,
        )

    demo.queue()
    return demo


def main() -> None:
    demo = build_ui()
    demo.launch()


if __name__ == "__main__":
    main()
