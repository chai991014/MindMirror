import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Configure paths
DATA_DIR = r"C:\Users\JY\Desktop\MindMirror\dataset\dataset_local"
MASTER_PATH = os.path.join(DATA_DIR, "dataset_master.csv")
OUTPUT_DIR = os.path.join(DATA_DIR, "eda_reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define target columns
TARGET_COLS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    "interview",
]

# Set visualization style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.autolayout"] = True


class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def setup_logger(output_dir, file_name):
    os.makedirs(output_dir, exist_ok=True)
    log_file_path = os.path.join(output_dir, f"log_{file_name}.txt")
    sys.stdout = DualLogger(log_file_path)
    return log_file_path


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
setup_logger(OUTPUT_DIR,f"EDA_{timestamp}")


def run_eda(csv_path: str):
    print("=" * 60)
    print(f"LOADING DATA: {csv_path}")
    print("=" * 60)

    df = pd.read_csv(csv_path)

    # 1. Basic Dataset Info
    print("\n[1] DATASET OVERVIEW")
    print(f"Total rows: {df.shape[0]}, Total columns: {df.shape[1]}")
    print("\nColumn Info & Missing Values:")
    info_df = pd.DataFrame(
        {
            "Data Type": df.dtypes,
            "Non-Null Count": df.notnull().sum(),
            "Null Count": df.isnull().sum(),
            "Null %": (df.isnull().sum() / len(df)) * 100,
        }
    )
    print(info_df)

    # 2. Split Distribution & Parent Video ID Analysis
    if "split" in df.columns:
        print("\n[2] SPLIT DISTRIBUTION")
        split_counts = df["split"].value_counts()
        split_pcts = df["split"].value_counts(normalize=True) * 100
        print(pd.DataFrame({"Count": split_counts, "Percentage (%)": split_pcts}))

        if "video_id" in df.columns:
            df["parent_video_id"] = df["video_id"].astype(str).apply(lambda x: x.rsplit(".", 1)[0])
            print("\nPARENT VIDEO ID DISTRIBUTION & OVERLAP ANALYSIS")
            total_unique_parents = df["parent_video_id"].nunique()
            print(f"Total unique parent videos: {total_unique_parents} (across {len(df)} clips)")

            parent_stats = []
            split_parent_sets = {}
            for s in ["train", "val", "test"]:
                if s in df["split"].values:
                    sub = df[df["split"] == s]
                    p_set = set(sub["parent_video_id"])
                    split_parent_sets[s] = p_set
                    clips_per_parent = sub.groupby("parent_video_id").size()
                    parent_stats.append({
                        "Split": s,
                        "Clips": len(sub),
                        "Unique Parents": len(p_set),
                        "Coverage (%)": round((len(p_set) / total_unique_parents) * 100, 2),
                        "Avg Clips/Parent": round(clips_per_parent.mean(), 2),
                        "Max Clips/Parent": clips_per_parent.max(),
                    })
            parent_dist_df = pd.DataFrame(parent_stats)
            print(parent_dist_df.to_string(index=False))
            parent_dist_df.to_csv(os.path.join(OUTPUT_DIR, "parent_video_distribution.csv"), index=False)

            # Pairwise & 3-way parent overlap across splits
            tr_p = split_parent_sets.get("train", set())
            va_p = split_parent_sets.get("val", set())
            te_p = split_parent_sets.get("test", set())
            any_overlap = (tr_p & va_p) | (tr_p & te_p) | (va_p & te_p)
            all_three = tr_p & va_p & te_p
            retained_if_dropped = len(df[~df["parent_video_id"].isin(any_overlap)])

            print(
                f"\nPairwise Overlap  -> Train∩Val: {len(tr_p & va_p)}, Train∩Test: {len(tr_p & te_p)}, Val∩Test: {len(va_p & te_p)}")
            print(f"3-Way Overlap     -> Train∩Val∩Test: {len(all_three)} parent videos")
            print(
                f"Total Overlapping -> {len(any_overlap)} / {total_unique_parents} parent videos ({len(any_overlap) / total_unique_parents * 100:.2f}%)")
            print(
                f"Sample Retention  -> Naive removal would retain only {retained_if_dropped} / {len(df)} clips ({retained_if_dropped / len(df) * 100:.2f}%)")

    # 3. Modality Integrity Check (Audio Files & Transcript Word Counts)
    print("\n[3] MODALITY INTEGRITY CHECK")
    if "audio_path" in df.columns:
        missing_wavs = df["audio_path"].apply(lambda p: pd.isna(p) or not os.path.exists(str(p))).sum()
        print(f"Missing/Invalid WAV files: {missing_wavs} / {len(df)}")

    if "transcription" in df.columns:
        clean_text = df["transcription"].fillna("").astype(str).str.strip()
        empty_text_count = (clean_text == "").sum()
        word_counts = clean_text.apply(lambda s: len(s.split()) if s else 0)
        print(f"Empty transcripts        : {empty_text_count} / {len(df)} ({(empty_text_count / len(df)) * 100:.2f}%)")
        print(
            f"Transcript word count    : Mean={word_counts.mean():.1f}, Median={word_counts.median():.0f}, Max={word_counts.max()}")

    # 4. Descriptive Statistics for Target Labels
    available_targets = [col for col in TARGET_COLS if col in df.columns]
    print(f"\n[4] DESCRIPTIVE STATISTICS ({len(available_targets)} Target Labels)")
    stats_df = df[available_targets].describe().T
    stats_df["skew"] = df[available_targets].skew()
    stats_df["kurtosis"] = df[available_targets].kurtosis()
    print(stats_df[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skew"]])

    # Save summary table to CSV
    stats_df.to_csv(os.path.join(OUTPUT_DIR, "target_summary_statistics.csv"))

    # 5. Target Distribution Plots (Histograms + KDE)
    print("\n[5] GENERATING TARGET DISTRIBUTION PLOTS...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, col in enumerate(available_targets):
        sns.histplot(
            df[col],
            kde=True,
            ax=axes[idx],
            bins=30,
            color="royalblue",
            edgecolor="white",
        )
        axes[idx].set_title(
            f"{col.capitalize()} (Mean: {df[col].mean():.2f}, Std: {df[col].std():.2f})",
            fontsize=12,
            fontweight="bold",
        )
        axes[idx].set_xlabel("Score [0, 1]")
        axes[idx].set_ylabel("Frequency")

    for j in range(len(available_targets), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Target Score Distributions across Master Dataset", fontsize=15, fontweight="bold")
    dist_path = os.path.join(OUTPUT_DIR, "target_distributions.png")
    plt.savefig(dist_path, dpi=300)
    plt.close()
    print(f"[✓] Saved distribution plots to: {dist_path}")

    # 6. Target Correlation Matrix
    print("\n[6] COMPUTING PEARSON CORRELATION MATRIX...")
    corr_matrix = df[available_targets].corr(method="pearson")
    print(corr_matrix.round(3))

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Pearson Correlation Between Target Traits & Interview", fontsize=13, fontweight="bold")
    corr_path = os.path.join(OUTPUT_DIR, "target_correlation_matrix.png")
    plt.savefig(corr_path, dpi=300)
    plt.close()
    print(f"[✓] Saved correlation matrix heatmap to: {corr_path}")

    # 7. Cross-Split Target Comparison (if split column exists)
    if "split" in df.columns:
        print("\n[7] CHECKING CROSS-SPLIT CONSISTENCY (TRAIN vs VAL vs TEST)...")
        split_means = df.groupby("split")[available_targets].mean().T
        split_stds = df.groupby("split")[available_targets].std().T
        comparison_df = pd.concat([split_means, split_stds], axis=1, keys=["Mean", "Std"])
        print(comparison_df.round(3))
        comparison_df.to_csv(os.path.join(OUTPUT_DIR, "split_consistency_comparison.csv"))

    print("\n" + "=" * 60)
    print(f"[✓] EDA COMPLETE! All visual & tabular reports saved to:\n    {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_eda(MASTER_PATH)
