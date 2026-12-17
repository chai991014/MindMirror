from pathlib import Path
from typing import Optional
import wave

import numpy as np

from phase2.core.config import (
    DEFAULT_MIN_TRIM_HOLD_RATIO,
    DEFAULT_SPEECH_HOLD_SEC,
    DEFAULT_TAIL_TRIM_RATIO,
    MAX_AUDIO_SEC,
    MIN_AUDIO_SEC,
)


def normalize_mono_float32(samples: np.ndarray) -> np.ndarray:
    raw = np.asarray(samples).squeeze()
    if raw.size == 0:
        return np.zeros((0,), dtype=np.float32)

    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        scale = float(max(abs(info.min), info.max))  # int16 -> 32768.0
        arr = raw.astype(np.float32) / scale
    else:
        arr = raw.astype(np.float32)
        peak = float(np.max(np.abs(arr)))
        if peak > 1.5:
            arr = arr / (32768.0 if peak <= 32768.0 else peak)

    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def float32_to_pcm16_16k_bytes(samples: np.ndarray, src_sr: int) -> bytes:
    arr = normalize_mono_float32(samples)
    if arr.size == 0 or src_sr <= 0:
        return b""

    if src_sr != 16000:
        duration = arr.shape[0] / float(src_sr)
        dst_len = max(1, int(round(duration * 16000)))
        x_old = np.linspace(0.0, duration, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, duration, num=dst_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm16.tobytes()


def sanitize_pcm16_bytes(pcm_bytes: bytes) -> bytes:
    if not pcm_bytes:
        return b""
    even_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    return pcm_bytes[:even_len] if even_len > 0 else b""


def trim_end_by_hold_ratio(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC,
    trim_ratio: float = DEFAULT_TAIL_TRIM_RATIO,
    min_keep_sec: float = MIN_AUDIO_SEC,
    min_trim_hold_ratio: float = DEFAULT_MIN_TRIM_HOLD_RATIO,
) -> bytes:
    if not pcm16_bytes or sample_rate <= 0:
        return pcm16_bytes

    bytes_per_sample = 2  # mono int16
    total_samples = len(pcm16_bytes) // bytes_per_sample
    duration_sec = total_samples / float(sample_rate)
    min_samples = int(round(min_keep_sec * sample_rate))

    if total_samples <= min_samples:
        return pcm16_bytes

    skip_threshold_sec = max(0.0, float(hold_sec) * max(0.0, float(min_trim_hold_ratio)))
    if duration_sec <= skip_threshold_sec:
        return pcm16_bytes

    trim_sec = max(0.0, float(hold_sec) * max(0.0, float(trim_ratio)))
    trim_samples = int(round(trim_sec * sample_rate))
    keep_samples = max(min_samples, total_samples - trim_samples)
    return pcm16_bytes[: keep_samples * bytes_per_sample]


def save_turn_audio_wav(
    audio_dir: Path,
    turn_id: str,
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    save_enabled: bool = True,
    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC,
    trim_ratio: float = DEFAULT_TAIL_TRIM_RATIO,
    min_audio_sec: float = MIN_AUDIO_SEC,
    max_audio_sec: float = MAX_AUDIO_SEC,
) -> tuple[Optional[str], float, str]:
    raw_duration_sec = round(len(pcm16_bytes) / float(sample_rate * 2), 3) if pcm16_bytes else 0.0

    if not save_enabled or not pcm16_bytes:
        return None, raw_duration_sec, "empty" if not pcm16_bytes else "saving_disabled"

    if raw_duration_sec < min_audio_sec:
        return None, raw_duration_sec, "too_short"

    final_pcm = trim_end_by_hold_ratio(
        pcm16_bytes,
        sample_rate=sample_rate,
        hold_sec=hold_sec,
        trim_ratio=trim_ratio,
        min_keep_sec=min_audio_sec,
    )
    duration_sec = round(len(final_pcm) / float(sample_rate * 2), 3) if final_pcm else 0.0
    quality_flag = "unusually_long" if duration_sec > max_audio_sec else "ok"

    audio_dir.mkdir(parents=True, exist_ok=True)
    wav_path = audio_dir / f"{turn_id}.wav"

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # PCM16 = 2 bytes per sample
        wf.setframerate(sample_rate)
        wf.writeframes(final_pcm)

    return f"audio/{turn_id}.wav", duration_sec, quality_flag
