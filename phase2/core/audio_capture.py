from collections import deque
from dataclasses import dataclass, field
import time
from typing import Optional

from phase2.core.config import (
    DEFAULT_SPEECH_HOLD_SEC,
    DYNAMIC_RMS_ALPHA_NOISE,
    DYNAMIC_RMS_ALPHA_SPEECH,
    DYNAMIC_RMS_INIT,
    DYNAMIC_RMS_MARGIN,
    DYNAMIC_RMS_MAX,
    DYNAMIC_RMS_MIN,
    PRE_ROLL_BYTES,
    PRE_ROLL_MIN_RMS,
    SEND_CHUNK_BYTES,
    STUCK_FRAME_RMS_REPEAT_LIMIT,
)


@dataclass
class TurnAudioCapture:

    hold_sec: float = DEFAULT_SPEECH_HOLD_SEC
    pre_roll_max_bytes: int = PRE_ROLL_BYTES
    send_chunk_bytes: int = SEND_CHUNK_BYTES

    in_speech: bool = False
    speech_start_ts: Optional[float] = None
    last_speech_ts: float = 0.0
    utterance_end_ts: Optional[float] = None
    flushed_this_pause: bool = False

    pcm_send_buf: bytearray = field(default_factory=bytearray)
    turn_audio_buf: bytearray = field(default_factory=bytearray)
    thinking_buf: bytearray = field(default_factory=bytearray)
    thinking_max_bytes: int = 16000 * 2 * 20
    capturing_thinking: bool = False
    pre_roll_buf: deque[bytes] = field(default_factory=deque)
    pre_roll_bytes: int = 0

    dyn_rms_thresh: float = DYNAMIC_RMS_INIT
    prev_gate_rms: Optional[float] = None
    same_rms_count: int = 0
    is_stuck_repeat: bool = False

    def start_thinking_capture(self) -> None:
        self.thinking_buf.clear()
        self.capturing_thinking = True

    def append_thinking(self, pcm_16k: bytes) -> None:
        if not self.capturing_thinking or self.in_speech or not pcm_16k:
            return
        self.thinking_buf.extend(pcm_16k)
        overflow = len(self.thinking_buf) - self.thinking_max_bytes
        if overflow > 0:
            del self.thinking_buf[:overflow]

    def discard_thinking(self) -> None:
        self.thinking_buf.clear()
        self.capturing_thinking = False

    def eval_rms_gate(self, frame_rms: float) -> tuple[bool, float]:
        thresh = max(DYNAMIC_RMS_MIN, min(DYNAMIC_RMS_MAX, self.dyn_rms_thresh))

        if self.prev_gate_rms is not None and abs(frame_rms - self.prev_gate_rms) < 1e-7:
            self.same_rms_count += 1
        else:
            self.same_rms_count = 0

        self.prev_gate_rms = frame_rms
        self.is_stuck_repeat = self.same_rms_count >= STUCK_FRAME_RMS_REPEAT_LIMIT

        if self.is_stuck_repeat:
            self.dyn_rms_thresh = thresh
            return False, thresh

        is_speech = frame_rms >= thresh

        if not is_speech:
            est_floor = max(DYNAMIC_RMS_MIN, min(DYNAMIC_RMS_MAX * 0.7, frame_rms))
            target = max(DYNAMIC_RMS_MIN, min(DYNAMIC_RMS_MAX, est_floor * DYNAMIC_RMS_MARGIN))
            thresh = (1.0 - DYNAMIC_RMS_ALPHA_NOISE) * thresh + DYNAMIC_RMS_ALPHA_NOISE * target
        else:
            baseline = max(DYNAMIC_RMS_MIN, min(thresh, DYNAMIC_RMS_INIT))
            thresh = (1.0 - DYNAMIC_RMS_ALPHA_SPEECH) * thresh + DYNAMIC_RMS_ALPHA_SPEECH * baseline

        thresh = max(DYNAMIC_RMS_MIN, min(DYNAMIC_RMS_MAX, thresh))
        self.dyn_rms_thresh = thresh
        return is_speech, thresh

    def push_pre_roll(self, pcm_16k: bytes, frame_rms: float = 1.0) -> None:
        if not pcm_16k or frame_rms < PRE_ROLL_MIN_RMS:
            return
        self.pre_roll_buf.append(pcm_16k)
        self.pre_roll_bytes += len(pcm_16k)
        while self.pre_roll_bytes > self.pre_roll_max_bytes and self.pre_roll_buf:
            evicted = self.pre_roll_buf.popleft()
            self.pre_roll_bytes -= len(evicted)

    def begin_turn(
        self,
        now: float,
        include_pre_roll: bool = True,
        clear_existing: bool = True,
    ) -> None:
        self.in_speech = True
        self.speech_start_ts = now
        self.utterance_end_ts = None
        self.flushed_this_pause = False
        if clear_existing:
            self.turn_audio_buf.clear()
        if self.thinking_buf:
            self.turn_audio_buf.extend(self.thinking_buf)
            self.thinking_buf.clear()
        self.capturing_thinking = False
        if include_pre_roll and self.pre_roll_buf:
            self.turn_audio_buf.extend(b"".join(self.pre_roll_buf))
            self.pre_roll_buf.clear()
            self.pre_roll_bytes = 0

    def append_active(self, pcm_16k: bytes, now: float) -> None:
        self.last_speech_ts = now
        self.pcm_send_buf.extend(pcm_16k)
        self.turn_audio_buf.extend(pcm_16k)

    def handle_pause(self, pcm_16k: bytes, frame_rms: float, active_thresh: float, now: float) -> Optional[bytes]:
        if frame_rms >= active_thresh and not self.is_stuck_repeat:
            self.last_speech_ts = now
        self.pcm_send_buf.extend(pcm_16k)
        self.turn_audio_buf.extend(pcm_16k)

        settled_long_enough = (now - self.last_speech_ts) >= self.hold_sec
        if not settled_long_enough:
            return None

        self.in_speech = False
        self.speech_start_ts = None
        if self.utterance_end_ts is None:
            self.utterance_end_ts = now

        if self.flushed_this_pause:
            return None

        self.flushed_this_pause = True
        flush_bytes = bytes(self.pcm_send_buf)
        self.pcm_send_buf.clear()
        return flush_bytes or None

    def pop_send_chunk(self) -> Optional[bytes]:
        if len(self.pcm_send_buf) < self.send_chunk_bytes:
            return None
        chunk = bytes(self.pcm_send_buf)
        self.pcm_send_buf.clear()
        return chunk

    def take_turn_pcm_and_reset(self) -> bytes:
        turn_pcm_bytes = bytes(self.turn_audio_buf)
        self.clear_turn()
        return turn_pcm_bytes

    def clear_turn(self) -> None:
        self.turn_audio_buf.clear()
        self.thinking_buf.clear()
        self.capturing_thinking = False
        self.pre_roll_buf.clear()
        self.pre_roll_bytes = 0
        self.in_speech = False

    def clear_utterance_end(self) -> None:
        self.utterance_end_ts = None

    def reset_for_new_session(self) -> None:
        self.clear_turn()
        self.pcm_send_buf.clear()
        self.speech_start_ts = None
        self.last_speech_ts = 0.0
        self.utterance_end_ts = None
        self.flushed_this_pause = False
        self.dyn_rms_thresh = DYNAMIC_RMS_INIT
        self.prev_gate_rms = None
        self.same_rms_count = 0
        self.is_stuck_repeat = False
        self.hold_sec = DEFAULT_SPEECH_HOLD_SEC
        self.last_speech_ts = time.monotonic()
