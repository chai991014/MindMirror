"""
Preprocess Pipeline for ChaLearn First Impressions V2
- Annotation Files Source: ./dataset_raw/*.pkl
- Raw Video Files Source:   ./dataset_raw/hf_repo/
- Output Audios:           ./dataset_local/audios/{split}/*.wav
- Output Tables:           ./dataset_local/dataset_{split}.csv & dataset_master.csv
"""

import os
import glob
import pickle
import pandas as pd
from tqdm import tqdm
from moviepy import VideoFileClip

# ==============================================================================
# DIRECTORY PATH CONFIGURATION
# ==============================================================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT_DIR, "dataset")
RAW_DIR = os.path.join(BASE_DIR, "dataset_raw")          # Where your .pkl files are located
VIDEO_DIR = os.path.join(RAW_DIR, "hf_repo")             # Where the downloaded videos are
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset_local")
AUDIO_BASE_DIR = os.path.join(OUTPUT_DIR, "audios")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(AUDIO_BASE_DIR, exist_ok=True)

TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism", "interview"]

# Split mapping definitions
SPLIT_CONFIGS = {
    "train": {
        "pkl_filename": "annotation_training.pkl",
        "parquet_url": "https://huggingface.co/api/datasets/yeray142/first-impressions-v2/parquet/default/train/0.parquet",
        "video_subfolder": "train"
    },
    "val": {
        "pkl_filename": "annotation_validation.pkl",
        "parquet_url": "https://huggingface.co/api/datasets/yeray142/first-impressions-v2/parquet/default/validation/0.parquet",
        "video_subfolder": "val"
    },
    "test": {
        "pkl_filename": "annotation_test.pkl",
        "parquet_url": "https://huggingface.co/api/datasets/yeray142/first-impressions-v2/parquet/default/test/0.parquet",
        "video_subfolder": "test"
    }
}


def load_annotation_pickle(pkl_filename):
    """Loads the annotation pickle directly from dataset_raw."""
    pkl_path = os.path.join(RAW_DIR, pkl_filename)
    if not os.path.exists(pkl_path):
        print(f"[!] Warning: Could not find '{pkl_path}'")
        return None

    print(f"[✓] Loaded annotation file from: {pkl_path}")
    with open(pkl_path, "rb") as f:
        # latin1 encoding handles numpy array formatting inside the pickle
        return pickle.load(f, encoding="latin1")


def fetch_transcripts(parquet_url):
    """Pulls text transcripts directly without triggering video decoding errors."""
    try:
        df = pd.read_parquet(parquet_url, engine="pyarrow", columns=["video_id", "transcription", "age_group"])
        return df
    except Exception as e:
        print(f"    [!] Parquet fetch warning: {e}. Transcripts may be empty for this split.")
        return pd.DataFrame()


def convert_video_to_wav(video_path, audio_path):
    """Converts MP4 to 16 kHz Mono WAV audio."""
    if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
        return True
    try:
        with VideoFileClip(video_path) as clip:
            if clip.audio is not None:
                clip.audio.write_audiofile(
                    audio_path,
                    fps=16000,
                    nbytes=2,
                    codec="pcm_s16le",
                    ffmpeg_params=["-ac", "1"],
                    logger=None
                )
                return True
    except Exception:
        return False
    return False


def process_split(split_name, config):
    print("\n" + "=" * 65)
    print(f" PROCESSING SPLIT: {split_name.upper()} ")
    print("=" * 65)

    # 1. Load Ground Truth Labels from dataset_raw/
    annotations = load_annotation_pickle(config["pkl_filename"])
    if annotations is None:
        print(f"[!] Skipping {split_name} due to missing annotation file.")
        return None

    available_traits = [t for t in TRAITS if t in annotations]
    print(f"[*] Found Target Labels: {available_traits}")

    # 2. Locate Video Files
    search_dir = os.path.join(VIDEO_DIR, config["video_subfolder"])
    if not os.path.exists(search_dir):
        search_dir = VIDEO_DIR

    video_paths = glob.glob(os.path.join(search_dir, "**", "*.mp4"), recursive=True)
    # Filter for the specific split if all videos are dumped together
    if search_dir == VIDEO_DIR:
        first_trait_dict = annotations[available_traits[0]]
        video_paths = [vp for vp in video_paths if os.path.basename(vp) in first_trait_dict or os.path.splitext(os.path.basename(vp))[0] in first_trait_dict]

    print(f"[*] Found {len(video_paths)} matching .mp4 video files.")
    if not video_paths:
        return None

    # 3. Setup Audio Output Directory
    split_audio_dir = os.path.join(AUDIO_BASE_DIR, split_name)
    os.makedirs(split_audio_dir, exist_ok=True)

    # 4. Fetch Transcripts
    df_meta = fetch_transcripts(config["parquet_url"])

    # 5. Extract Audios and Pair with Labels
    records = []
    for vp in tqdm(video_paths, desc=f"Converting & Aligning {split_name}"):
        fname = os.path.basename(vp)                          # e.g., '--Ymqszjv54.001.mp4'
        vid_id = os.path.splitext(fname)[0]                   # e.g., '--Ymqszjv54.001'
        audio_path = os.path.join(split_audio_dir, f"{vid_id}.wav")

        audio_ok = convert_video_to_wav(vp, audio_path)

        row = {
            "split": split_name,
            "video_id": vid_id,
            "filename": fname,
            "audio_path": audio_path if audio_ok else None,
            "video_path": vp
        }

        # Match OCEAN targets
        has_label = False
        for t in available_traits:
            score = annotations[t].get(fname)
            if score is None:
                score = annotations[t].get(f"{vid_id}.mp4")
            if score is None:
                score = annotations[t].get(vid_id)
            row[t] = score
            if score is not None:
                has_label = True

        if has_label:
            records.append(row)

    df_split = pd.DataFrame(records)

    # 6. Merge Transcripts
    if not df_meta.empty and "video_id" in df_meta.columns:
        df_meta["match_id"] = df_meta["video_id"].apply(lambda x: os.path.splitext(str(x))[0])
        df_split["match_id"] = df_split["video_id"].apply(lambda x: os.path.splitext(str(x))[0])
        df_split = pd.merge(
            df_split,
            df_meta[["match_id", "transcription", "age_group"]].drop_duplicates(subset=["match_id"]),
            on="match_id",
            how="left"
        ).drop(columns=["match_id"])

    # 7. Save Split CSV
    split_csv_path = os.path.join(OUTPUT_DIR, f"dataset_{split_name}.csv")
    df_split.to_csv(split_csv_path, index=False)
    print(f"[✓] Saved {split_name} split to: {split_csv_path} ({len(df_split)} rows)")

    return df_split


def run():
    all_splits = []
    for split_name, config in SPLIT_CONFIGS.items():
        df_split = process_split(split_name, config)
        if df_split is not None and not df_split.empty:
            all_splits.append(df_split)

    if all_splits:
        df_master = pd.concat(all_splits, ignore_index=True)

        # Order columns cleanly: Metadata -> Inputs -> Target Labels
        lead_cols = ["split", "video_id", "audio_path", "transcription"]
        label_cols = [c for c in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism", "interview"] if c in df_master.columns]
        other_cols = [c for c in df_master.columns if c not in lead_cols + label_cols]

        df_master = df_master[[c for c in lead_cols if c in df_master.columns] + other_cols + label_cols]

        master_path = os.path.join(OUTPUT_DIR, "dataset_master.csv")
        df_master.to_csv(master_path, index=False)

        print("\n" + "=" * 65)
        print(" DATASET PREPROCESSING COMPLETE ")
        print("=" * 65)
        print(f"[✓] Master Table Saved To : {master_path}")
        print(f"[✓] Total Processed Files : {len(df_master)}")
        for s in ["train", "val", "test"]:
            print(f"    - {s.capitalize()} Samples: {len(df_master[df_master['split'] == s])}")
        print("=" * 65)


if __name__ == "__main__":
    run()
