import os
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

    # 2. Split Distribution Check (if split column exists)
    if "split" in df.columns:
        print("\n[2] SPLIT DISTRIBUTION")
        split_counts = df["split"].value_counts()
        split_pcts = df["split"].value_counts(normalize=True) * 100
        print(pd.DataFrame({"Count": split_counts, "Percentage (%)": split_pcts}))

    # 3. Descriptive Statistics for Target Labels
    available_targets = [col for col in TARGET_COLS if col in df.columns]
    print(f"\n[3] DESCRIPTIVE STATISTICS ({len(available_targets)} Target Labels)")
    stats_df = df[available_targets].describe().T
    stats_df["skew"] = df[available_targets].skew()
    stats_df["kurtosis"] = df[available_targets].kurtosis()
    print(stats_df[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skew"]])

    # Save summary table to CSV
    stats_df.to_csv(os.path.join(OUTPUT_DIR, "target_summary_statistics.csv"))

    # 4. Target Distribution Plots (Histograms + KDE)
    print("\n[4] GENERATING TARGET DISTRIBUTION PLOTS...")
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

    plt.suptitle("Target Score Distributions across Master Dataset", fontsize=15, fontweight="bold")
    dist_path = os.path.join(OUTPUT_DIR, "target_distributions.png")
    plt.savefig(dist_path, dpi=300)
    plt.close()
    print(f"[✓] Saved distribution plots to: {dist_path}")

    # 5. Target Correlation Matrix
    print("\n[5] COMPUTING PEARSON CORRELATION MATRIX...")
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

    # 6. Cross-Split Target Comparison (if split column exists)
    if "split" in df.columns:
        print("\n[6] CHECKING CROSS-SPLIT CONSISTENCY (TRAIN vs VAL vs TEST)...")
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
