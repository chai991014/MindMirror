"""
Phase 1: Dual-Stream Feature Extraction for MindMirror
- Input Metadata : C:/Users/JY/Desktop/MindMirror/dataset/dataset_local/dataset_master.csv
- Acoustic Stream: openSMILE eGeMAPSv02 Functionals (88-D)
- Lexical Stream : Frozen intfloat/multilingual-e5-base (768-D, passage-prefixed, mean-pooled, L2-normalized)
- Output Cache   : ./dataset_local/features/features_{train|val|test|master}.pt
"""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import opensmile
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from utils import setup_logger

# ==============================================================================
# CONFIGURATION
# ==============================================================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT_DIR, "dataset")
LOCAL_DIR = os.path.join(BASE_DIR, "dataset_local")
MASTER_CSV = os.path.join(LOCAL_DIR, "dataset_master.csv")
FEATURE_DIR = os.path.join(LOCAL_DIR, "features")
os.makedirs(FEATURE_DIR, exist_ok=True)

MODEL_NAME = "intfloat/multilingual-e5-base"
TARGET_COLS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "interview",
]

TEXT_BATCH_SIZE = 64
MAX_SEQ_LEN = 256  # EDA max transcript length is 85 words (~120 subword tokens)
NUM_AUDIO_WORKERS = max(1, (os.cpu_count() or 4) - 2)


setup_logger(FEATURE_DIR,f"Feature_Extraction")


# ==============================================================================
# 1. ACOUSTIC STREAM: openSMILE eGeMAPSv02 (88-D)
# ==============================================================================
_worker_smile = None


def _init_smile_worker():
    global _worker_smile
    _worker_smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def _extract_single_wav(audio_path: str) -> np.ndarray:
    try:
        feat_df = _worker_smile.process_file(audio_path)
        vec = feat_df.to_numpy(dtype=np.float32).squeeze(0)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        return vec
    except Exception:
        return np.zeros(88, dtype=np.float32)


def extract_acoustic_features(audio_paths: list[str]) -> tuple[np.ndarray, list[str]]:
    print("\n" + "=" * 65)
    print(f" [STREAM 1] EXTRACTING openSMILE eGeMAPSv02 (88-D) | Workers: {NUM_AUDIO_WORKERS}")
    print("=" * 65)

    # Probe feature names once
    probe = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    feature_names = list(probe.feature_names)
    assert len(feature_names) == 88, f"Expected 88 eGeMAPS features, got {len(feature_names)}"

    vectors = []
    with ProcessPoolExecutor(max_workers=NUM_AUDIO_WORKERS, initializer=_init_smile_worker) as executor:
        for vec in tqdm(
            executor.map(_extract_single_wav, audio_paths, chunksize=32),
            total=len(audio_paths),
            desc="Extracting eGeMAPS",
        ):
            vectors.append(vec)

    u_A = np.stack(vectors, axis=0).astype(np.float32)
    print(f"[✓] Acoustic Tensor Shape: {u_A.shape} | Mean: {u_A.mean():.4f} | Std: {u_A.std():.4f}")
    return u_A, feature_names


# ==============================================================================
# 2. LEXICAL STREAM: Frozen multilingual-e5-base (768-D)
# ==============================================================================
def average_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None].clamp(min=1e-9)


@torch.no_grad()
def extract_lexical_features(transcriptions: list[str], device: torch.device) -> np.ndarray:
    print("\n" + "=" * 65)
    print(f" [STREAM 2] ENCODING {MODEL_NAME} (768-D) | Device: {device}")
    print("=" * 65)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    # E5 models require the "passage: " prefix for document/transcript encoding
    prefixed_texts = [f"passage: {t.strip()}" for t in transcriptions]

    all_embeddings = []
    use_amp = device.type == "cuda"

    for start_idx in tqdm(range(0, len(prefixed_texts), TEXT_BATCH_SIZE), desc="Encoding E5-Base"):
        batch_texts = prefixed_texts[start_idx : start_idx + TEXT_BATCH_SIZE]
        encoded = tokenizer(
            batch_texts,
            max_length=MAX_SEQ_LEN,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(**encoded)
            pooled = average_pool(outputs.last_hidden_state, encoded["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)

        all_embeddings.append(normalized.cpu().to(torch.float32).numpy())

    u_L = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    print(f"[✓] Lexical Tensor Shape : {u_L.shape} | Mean L2-Norm: {np.linalg.norm(u_L, axis=1).mean():.4f}")
    return u_L


# ==============================================================================
# 3. MAIN PIPELINE & CACHING
# ==============================================================================
def run():
    if not os.path.exists(MASTER_CSV):
        raise FileNotFoundError(f"Master CSV not found: {MASTER_CSV}")

    df = pd.read_csv(MASTER_CSV)
    print(f"[✓] Loaded {len(df)} rows from {MASTER_CSV}")

    # Normalize audio paths to match current LOCAL_DIR if needed
    df["audio_path"] = df.apply(
        lambda r: os.path.join(LOCAL_DIR, "audios", str(r["split"]), f"{r['video_id']}.wav"),
        axis=1,
    )
    missing = (~df["audio_path"].apply(os.path.exists)).sum()
    if missing > 0:
        raise RuntimeError(f"Found {missing} missing WAV files! Verify audio directory before extraction.")

    df["parent_video_id"] = df["video_id"].astype(str).apply(lambda x: x.rsplit(".", 1)[0])
    clean_transcripts = df["transcription"].fillna("").astype(str).tolist()

    # Extract Stream 1 (Audio) & Stream 2 (Text)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    u_A, egemaps_names = extract_acoustic_features(df["audio_path"].tolist())
    u_L = extract_lexical_features(clean_transcripts, device=device)
    targets = df[TARGET_COLS].to_numpy(dtype=np.float32)

    # Save master & per-split cached feature tensors
    master_payload = {
        "u_A": torch.from_numpy(u_A),
        "u_L": torch.from_numpy(u_L),
        "targets": torch.from_numpy(targets),
        "target_cols": TARGET_COLS,
        "egemaps_names": egemaps_names,
        "splits": df["split"].tolist(),
        "video_ids": df["video_id"].tolist(),
        "parent_video_ids": df["parent_video_id"].tolist(),
        "age_groups": df["age_group"].to_numpy(dtype=np.int64),
    }
    master_pt = os.path.join(FEATURE_DIR, "features_master.pt")
    torch.save(master_payload, master_pt)
    print(f"\n[✓] Saved master features: {master_pt}")

    for split_name in ["train", "val", "test"]:
        mask = (df["split"] == split_name).to_numpy()
        split_payload = {
            "u_A": torch.from_numpy(u_A[mask]),
            "u_L": torch.from_numpy(u_L[mask]),
            "targets": torch.from_numpy(targets[mask]),
            "target_cols": TARGET_COLS,
            "egemaps_names": egemaps_names,
            "video_ids": df.loc[mask, "video_id"].tolist(),
            "parent_video_ids": df.loc[mask, "parent_video_id"].tolist(),
            "age_groups": df.loc[mask, "age_group"].to_numpy(dtype=np.int64),
        }
        split_pt = os.path.join(FEATURE_DIR, f"features_{split_name}.pt")
        torch.save(split_payload, split_pt)
        print(f"[✓] Saved {split_name:<5} features: {split_pt} (N={mask.sum()})")

    print("\n" + "=" * 65)
    print(" PHASE 1 DUAL-STREAM FEATURE EXTRACTION COMPLETE ")
    print("=" * 65)


if __name__ == "__main__":
    run()
