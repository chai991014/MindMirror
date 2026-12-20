# Audio duration, saving, and end-of-turn trimming constants
SAVE_TURN_AUDIO: bool = True
MIN_AUDIO_SEC: float = 0.5
MAX_AUDIO_SEC: float = 30.0
DEFAULT_SPEECH_HOLD_SEC: float = 2.5
DEFAULT_MIN_TRIM_HOLD_RATIO: float = 1.2
DEFAULT_TAIL_TRIM_RATIO: float = 0.8

# Pre-roll, dynamic RMS gate, and streaming chunk constants
PRE_ROLL_BYTES: int = 32000
PRE_ROLL_MIN_RMS: float = 1e-6
DYNAMIC_RMS_MIN: float = 0.002
DYNAMIC_RMS_MAX: float = 0.035
DYNAMIC_RMS_INIT: float = 0.005
DYNAMIC_RMS_MARGIN: float = 1.35
DYNAMIC_RMS_ALPHA_NOISE: float = 0.03
DYNAMIC_RMS_ALPHA_SPEECH: float = 0.02
STUCK_FRAME_RMS_REPEAT_LIMIT: int = 8
SEND_CHUNK_BYTES: int = 3200

# Stream concurrency, session lease, and silence-nudge defaults
MAX_CONCURRENT_SESSIONS: int = 3
KEY_LEASE_TTL_SEC: float = 15.0
MAX_SILENCE_NUDGES: int = 3
SILENCE_NUDGE_SEC: float = 10.0
#
# # Stage transition thresholds
# MIN_VALID_TURN_SEC: float = 2.0
# STAGE_TRANSITION_CONFIGS: dict[str, dict[str, float | int]] = {
#     "Stage 1: Rapport & Baseline": {
#         "min_audio_sec": 60.0,
#         "target_audio_sec": 90.0,
#         "min_turns": 4,
#         "max_turns": 12,
#     },
#     "Stage 2: Cognitive Probe": {
#         "min_audio_sec": 120.0,
#         "target_audio_sec": 180.0,
#         "min_turns": 6,
#         "max_turns": 18,
#     },
#     "Stage 3: Friction Probe": {
#         "min_audio_sec": 120.0,
#         "target_audio_sec": 180.0,
#         "min_turns": 6,
#         "max_turns": 18,
#     },
#     "Stage 4: Session Closure": {
#         "min_audio_sec": 20.0,
#         "target_audio_sec": 45.0,
#         "min_turns": 2,
#         "max_turns": 6,
#     },
# }

# Stage transition thresholds (temporary debug preset)
MIN_VALID_TURN_SEC: float = 1.0
STAGE_TRANSITION_CONFIGS: dict[str, dict[str, float | int]] = {
    "Stage 1: Rapport & Baseline": {
        "min_audio_sec": 1.0,
        "target_audio_sec": 3.0,
        "min_turns": 2,
        "max_turns": 6,
    },
    "Stage 2: Cognitive Probe": {
        "min_audio_sec": 1.0,
        "target_audio_sec": 999.0,
        "min_turns": 2,
        "max_turns": 2,
    },
    "Stage 3: Friction Probe": {
        "min_audio_sec": 1.0,
        "target_audio_sec": 3.0,
        "min_turns": 2,
        "max_turns": 6,
    },
    "Stage 4: Session Closure": {
        "min_audio_sec": 1.0,
        "target_audio_sec": 2.0,
        "min_turns": 2,
        "max_turns": 3,
    },
}
