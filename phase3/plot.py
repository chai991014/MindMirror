from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import OCEAN_COLS


def _save_replay_plots(
    eval_dir: Path,
    model_names: list[str],
    per_trait_df: pd.DataFrame,
    comp_df: pd.DataFrame | None,
    dpi: int = 200,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    models = [m for m in model_names if m in set(per_trait_df["model_key"])]
    if not models:
        return artifacts

    mae_pivot = (
        per_trait_df.pivot(index="model_key", columns="trait", values="mae")
        .reindex(index=models, columns=OCEAN_COLS)
    )
    bias_pivot = (
        per_trait_df.pivot(index="model_key", columns="trait", values="signed_bias")
        .reindex(index=models, columns=OCEAN_COLS)
    )
    r_pivot = (
        per_trait_df.pivot(index="model_key", columns="trait", values="pearson_r")
        .reindex(index=models, columns=OCEAN_COLS)
    )
    sr_pivot = (
        per_trait_df.pivot(index="model_key", columns="trait", values="std_ratio")
        .reindex(index=models, columns=OCEAN_COLS)
    )

    x_labels = [t[:1].capitalize() for t in OCEAN_COLS]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=dpi)

    def _draw_heatmap(
        ax: Any,
        data: np.ndarray,
        plot_data: np.ndarray,
        title: str,
        cmap: str,
        vmin: float,
        vmax: float,
        fmt: str,
        dark_check: Any,
    ) -> None:
        im = ax.imshow(plot_data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(np.arange(len(OCEAN_COLS)))
        ax.set_xticklabels(x_labels)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models)
        for i in range(len(models)):
            for j in range(len(OCEAN_COLS)):
                val = float(data[i, j])
                if np.isfinite(val):
                    ax.text(
                        j, i, fmt.format(val),
                        ha="center", va="center", fontsize=8.5,
                        color="white" if dark_check(val) else "black",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    mae_arr = mae_pivot.to_numpy(dtype=np.float64)
    mae_vmax = max(float(np.nanmax(mae_arr)) if np.any(np.isfinite(mae_arr)) else 0.5, 0.05)
    _draw_heatmap(
        axes[0, 0], mae_arr, mae_arr, "MAE (Phase 3 Replay)", "YlOrRd", 0.0, mae_vmax, "{:.3f}",
        lambda v: v > mae_vmax * 0.65,
    )

    bias_arr = bias_pivot.to_numpy(dtype=np.float64)
    bias_abs_max = max(float(np.nanmax(np.abs(bias_arr))) if np.any(np.isfinite(bias_arr)) else 0.5, 0.05)
    _draw_heatmap(
        axes[0, 1], bias_arr, bias_arr, "Signed Bias (pred - true)", "RdBu_r", -bias_abs_max, bias_abs_max, "{:+.3f}",
        lambda v: abs(v) > bias_abs_max * 0.55,
    )

    r_arr = r_pivot.to_numpy(dtype=np.float64)
    _draw_heatmap(
        axes[1, 0], r_arr, r_arr, "Pearson r (Phase 3 Replay)", "RdBu_r", -1.0, 1.0, "{:.2f}",
        lambda v: abs(v) > 0.55,
    )

    sr_arr = sr_pivot.to_numpy(dtype=np.float64)
    finite_sr = sr_arr[np.isfinite(sr_arr)]
    sr_p99 = float(np.percentile(finite_sr, 99)) if finite_sr.size else 2.0
    sr_vmax = max(2.0, sr_p99)
    sr_clipped = np.clip(sr_arr, 0.0, sr_vmax)
    sr_has_clip = bool(finite_sr.size and np.any(finite_sr > sr_vmax))
    sr_title = (
        f"StdRatio = std(pred)/std(true) (clip≤{sr_vmax:.2f})"
        if sr_has_clip
        else "StdRatio = std(pred)/std(true)"
    )
    _draw_heatmap(
        axes[1, 1], sr_arr, sr_clipped, sr_title, "YlGnBu", 0.0, sr_vmax, "{:.2f}",
        lambda v: v > sr_vmax * 0.62,
    )

    fig.tight_layout()
    heatmap_path = eval_dir / "phase3_replay_per_trait_heatmaps.png"
    fig.savefig(heatmap_path, bbox_inches="tight")
    plt.close(fig)
    artifacts["per_trait_heatmaps_png"] = str(heatmap_path)

    if comp_df is not None and {"p1_test_mae", "p1_test_pearson_r"}.issubset(comp_df.columns):
        comp_plot = comp_df.set_index("model_key").reindex(models)
        x = np.arange(len(models))
        w = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=dpi)

        axes[0].bar(x - w / 2, comp_plot["p1_test_mae"], width=w, label="Phase 1 Test")
        axes[0].bar(x + w / 2, comp_plot["mae_mean"], width=w, label="Phase 3 Replay (cum)")
        axes[0].set_title("5-Trait Mean MAE: Phase 1 vs. Phase 3")
        axes[0].set_ylabel("MAE")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=22, ha="right", fontsize=8.5)
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        axes[1].bar(x - w / 2, comp_plot["p1_test_pearson_r"], width=w, label="Phase 1 Test")
        axes[1].bar(x + w / 2, comp_plot["pearson_r_mean"], width=w, label="Phase 3 Replay (cum)")
        axes[1].axhline(0.0, color="black", linewidth=0.9)
        axes[1].set_title("5-Trait Mean Pearson r: Phase 1 vs. Phase 3")
        axes[1].set_ylabel("Pearson r")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(models, rotation=22, ha="right", fontsize=8.5)
        axes[1].legend(frameon=False)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        comp_path = eval_dir / "phase3_replay_vs_phase1_comparison.png"
        fig.savefig(comp_path, bbox_inches="tight")
        plt.close(fig)
        artifacts["vs_phase1_png"] = str(comp_path)

    return artifacts


def _save_granularity_plots(
    eval_dir: Path,
    summary_rows: list[dict[str, Any]],
    corr_5x5_session: pd.DataFrame,
    raw_stage_df: pd.DataFrame,
    stage_order: list[str],
    pred_icc_mean: float,
    mae_icc_val: float,
    dpi: int = 200,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}

    # 1. Error-bar plot: Mean ± SD across raw_turn / raw_stage / raw_session
    raw_order = ["raw_turn", "raw_stage", "raw_session"]
    row_map = {str(r["granularity"]): r for r in summary_rows}
    labels = [k for k in raw_order if k in row_map]
    if labels:
        means = np.array([float(row_map[k]["mae_mean"]) for k in labels], dtype=np.float64)
        sds = np.nan_to_num(
            np.array([float(row_map[k]["mae_sd"]) for k in labels], dtype=np.float64),
            nan=0.0,
        )
        x = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=dpi)
        ax.errorbar(x, means, yerr=sds, fmt="o", capsize=5, elinewidth=1.5, markersize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("MAE (Mean ± SD)")
        ax.set_title("Independent Raw-Slice Granularity MAE (MirrorNet)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        err_path = eval_dir / "phase3_granularity_mae_errorbar.png"
        fig.savefig(err_path, bbox_inches="tight")
        plt.close(fig)
        artifacts["granularity_errorbar_png"] = str(err_path)

    # 2. TAT stage distribution (boxplot + Mean ± SD) & n_turns diagnostic
    if not raw_stage_df.empty:
        stage_groups = [
            raw_stage_df.loc[raw_stage_df["stage"] == st, "mae"].to_numpy(dtype=np.float64)
            for st in stage_order
        ]
        stage_means = np.array([float(np.mean(g)) if len(g) else np.nan for g in stage_groups])
        stage_sds = np.array([float(np.std(g)) if len(g) else np.nan for g in stage_groups])
        x = np.arange(len(stage_order))

        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=dpi)

        axes[0].boxplot(stage_groups, tick_labels=stage_order, showmeans=False)
        axes[0].errorbar(
            x + 1,
            stage_means,
            yerr=stage_sds,
            fmt="D",
            color="black",
            capsize=4,
            markersize=5,
            label="Mean ± SD",
        )
        axes[0].set_ylabel("Stage MAE (raw slice)")
        pred_icc_txt = f"{pred_icc_mean:.3f}" if np.isfinite(pred_icc_mean) else "NA"
        mae_icc_txt = f"{mae_icc_val:.3f}" if np.isfinite(mae_icc_val) else "NA"
        axes[0].set_title("TAT Stage MAE (raw slice)")
        axes[0].set_xlabel(
            f"Boxplot + Mean ± SD | pred ICC(3,1)={pred_icc_txt}, MAE ICC(3,1)={mae_icc_txt}",
            fontsize=8.5,
        )
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        axes[0].legend(frameon=False, fontsize=8.5)

        for st in stage_order:
            sub = raw_stage_df[raw_stage_df["stage"] == st]
            axes[1].scatter(sub["n_turns"], sub["mae"], label=st, alpha=0.85)
        axes[1].set_xlabel("n_turns in stage")
        axes[1].set_ylabel("Stage MAE")
        axes[1].set_title("Stage MAE vs. Turn Count")
        axes[1].grid(True, linestyle="--", alpha=0.4)
        axes[1].legend(frameon=False, fontsize=8.5)

        fig.tight_layout()
        dist_path = eval_dir / "phase3_stage_distribution.png"
        fig.savefig(dist_path, bbox_inches="tight")
        plt.close(fig)
        artifacts["stage_distribution_png"] = str(dist_path)

        # 2b. Stage-wise XAI: trait alpha_t trajectories + acoustic norm_a context
        if all(f"alpha_{t}" in raw_stage_df.columns for t in OCEAN_COLS):
            fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=dpi)
            sx = np.arange(len(stage_order))
            for trait in OCEAN_COLS:
                col = f"alpha_{trait}"
                means_t = np.array(
                    [
                        float(raw_stage_df.loc[raw_stage_df["stage"] == st, col].mean())
                        if not raw_stage_df.loc[raw_stage_df["stage"] == st, col].empty
                        else np.nan
                        for st in stage_order
                    ],
                    dtype=np.float64,
                )
                sds_t = np.array(
                    [
                        float(raw_stage_df.loc[raw_stage_df["stage"] == st, col].std())
                        if not raw_stage_df.loc[raw_stage_df["stage"] == st, col].empty
                        else np.nan
                        for st in stage_order
                    ],
                    dtype=np.float64,
                )
                axes[0].errorbar(sx, means_t, yerr=sds_t, marker="o", capsize=3, label=trait[:1].upper())
            axes[0].set_xticks(sx)
            axes[0].set_xticklabels(stage_order)
            axes[0].set_ylabel("Gate α_t (Mean ± SD)")
            axes[0].set_title("Stage-Wise Gate α_t by Trait (TAT Diagnostic)")
            axes[0].grid(True, linestyle="--", alpha=0.4)
            axes[0].legend(frameon=False, fontsize=8.5, ncol=5)

            if "norm_a" in raw_stage_df.columns:
                norm_means = np.array(
                    [
                        float(raw_stage_df.loc[raw_stage_df["stage"] == st, "norm_a"].mean())
                        if not raw_stage_df.loc[raw_stage_df["stage"] == st, "norm_a"].empty
                        else np.nan
                        for st in stage_order
                    ],
                    dtype=np.float64,
                )
                axes[1].bar(sx, norm_means, width=0.55)
                axes[1].set_xticks(sx)
                axes[1].set_xticklabels(stage_order)
                axes[1].set_ylabel("Mean Standardised Acoustic Norm")
                axes[1].set_title("Stage-Wise Acoustic Norm Drift Context")
                axes[1].grid(axis="y", linestyle="--", alpha=0.4)
            else:
                axes[1].set_visible(False)

            fig.tight_layout()
            xai_stage_path = eval_dir / "phase3_stage_xai_diagnostics.png"
            fig.savefig(xai_stage_path, bbox_inches="tight")
            plt.close(fig)
            artifacts["stage_xai_png"] = str(xai_stage_path)

            if {"delta_y_acoustic", "delta_mae_acoustic_zero"}.issubset(raw_stage_df.columns):
                dya_means = np.array(
                    [
                        float(raw_stage_df.loc[raw_stage_df["stage"] == st, "delta_y_acoustic"].mean())
                        if not raw_stage_df.loc[raw_stage_df["stage"] == st, "delta_y_acoustic"].empty
                        else np.nan
                        for st in stage_order
                    ],
                    dtype=np.float64,
                )
                dmae_means = np.array(
                    [
                        float(raw_stage_df.loc[raw_stage_df["stage"] == st, "delta_mae_acoustic_zero"].mean())
                        if not raw_stage_df.loc[raw_stage_df["stage"] == st, "delta_mae_acoustic_zero"].empty
                        else np.nan
                        for st in stage_order
                    ],
                    dtype=np.float64,
                )
                fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=dpi)
                w = 0.34
                axes[0].bar(sx - w / 2, dya_means, width=w, label="Δy_A (zero acoustic)")
                axes[0].bar(sx + w / 2, dmae_means, width=w, label="ΔMAE (zero acoustic)")
                axes[0].axhline(0.0, color="black", linewidth=0.9)
                axes[0].set_xticks(sx)
                axes[0].set_xticklabels(stage_order)
                axes[0].set_ylabel("Perturbation Delta")
                axes[0].set_title("Stage-Wise Acoustic Zeroing Summary", pad=26)
                y_min = min(float(np.nanmin(dmae_means)), 0.0)
                y_max = max(float(np.nanmax(dya_means)), 0.0)
                axes[0].set_ylim(y_min * 1.15 if y_min < 0 else -0.05, y_max * 1.18 if y_max > 0 else 0.05)
                axes[0].grid(axis="y", linestyle="--", alpha=0.4)
                axes[0].legend(
                    frameon=False,
                    fontsize=8.5,
                    ncol=2,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.01),
                )

                trait_cols = [f"delta_ya_{t}" for t in OCEAN_COLS if f"delta_ya_{t}" in raw_stage_df.columns]
                if len(trait_cols) == len(OCEAN_COLS):
                    hm = np.array(
                        [
                            [
                                float(raw_stage_df.loc[raw_stage_df["stage"] == st, c].mean())
                                if not raw_stage_df.loc[raw_stage_df["stage"] == st, c].empty
                                else np.nan
                                for st in stage_order
                            ]
                            for c in trait_cols
                        ],
                        dtype=np.float64,
                    )
                    abs_max = max(float(np.nanmax(np.abs(hm))) if np.any(np.isfinite(hm)) else 0.5, 0.05)
                    im = axes[1].imshow(hm, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max, aspect="equal")
                    axes[1].set_xticks(sx)
                    axes[1].set_xticklabels(stage_order)
                    axes[1].set_yticks(np.arange(len(OCEAN_COLS)))
                    axes[1].set_yticklabels([t[:1].upper() for t in OCEAN_COLS])
                    axes[1].set_title("Mean Δy_A by Trait & Stage", pad=26)
                    for i in range(hm.shape[0]):
                        for j in range(hm.shape[1]):
                            val = float(hm[i, j])
                            if np.isfinite(val):
                                axes[1].text(
                                    j, i, f"{val:+.2f}",
                                    ha="center", va="center", fontsize=8.0,
                                    color="white" if abs(val) > abs_max * 0.55 else "black",
                                )
                    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
                else:
                    axes[1].set_visible(False)

                fig.subplots_adjust(wspace=0.28)
                fig.tight_layout()
                zero_path = eval_dir / "phase3_stage_zeroing.png"
                fig.savefig(zero_path, bbox_inches="tight")
                plt.close(fig)
                artifacts["stage_zeroing_png"] = str(zero_path)

    # 3. Session-level 5x5 Pearson r heatmap (subject-level validity)
    arr = corr_5x5_session.to_numpy(dtype=np.float64)
    x_labels = [c.replace("pred_", "")[:1].capitalize() for c in corr_5x5_session.columns]
    y_labels = [r.replace("true_", "")[:1].capitalize() for r in corr_5x5_session.index]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=dpi)
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_title("raw_session 5×5 Pearson r (Subject-Level)")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=22, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = float(arr[i, j])
            if np.isfinite(val):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if abs(val) > 0.55 else "black",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    hm_path = eval_dir / "phase3_session_5x5_corr_raw_slice_mirrornet.png"
    fig.savefig(hm_path, bbox_inches="tight")
    plt.close(fig)
    artifacts["session_5x5_raw_png"] = str(hm_path)

    return artifacts


def _save_by_lang_corr_plot(
    eval_dir: Path,
    corr_by_lang: dict[str, tuple[int, pd.DataFrame]],
    dpi: int = 200,
) -> str | None:
    langs = [lang for lang in ("en", "zh") if lang in corr_by_lang]
    if not langs:
        return None
    fig, axes = plt.subplots(1, len(langs), figsize=(6.2 * len(langs), 4.9), dpi=dpi, squeeze=False)
    x_labels = [c.replace("pred_", "")[:1].capitalize() for c in OCEAN_COLS]
    y_labels = [r.replace("true_", "")[:1].capitalize() for r in OCEAN_COLS]
    im = None
    for ax, lang in zip(axes[0], langs):
        n_sub, df = corr_by_lang[lang]
        arr = df.to_numpy(dtype=np.float64)
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_title(f"{lang.upper()} 5×5 Pearson r (n={n_sub})")
        ax.set_xticks(np.arange(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=8.5)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = float(arr[i, j])
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, color="white" if abs(val) > 0.55 else "black")
    if im is not None:
        fig.colorbar(im, ax=axes[0].tolist(), fraction=0.035, pad=0.03)
    out_path = eval_dir / "phase3_by_lang_5x5_corr_side_by_side.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _save_loso_influence_plot(
    eval_dir: Path,
    inf_df: pd.DataFrame,
    n_subjects: int,
    dpi: int = 200,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * n_subjects)), dpi=dpi)
    y_pos = np.arange(len(inf_df))
    ax.hlines(y=y_pos, xmin=0.0, xmax=inf_df["delta_i"].to_numpy())
    ax.plot(inf_df["delta_i"].to_numpy(), y_pos, "o")
    ax.axvline(0.0, linestyle="--", linewidth=1.0)
    labels = [f"{r.session_key} ({r.language or 'na'})" for r in inf_df.itertuples()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Δ_i = LOO MAE - Full MAE (<0: MAE drops when dropped)")
    ax.set_title(f"LOSO Mean-MAE Influence Plot (MirrorNet, N={n_subjects})")
    fig.tight_layout()
    inf_png = eval_dir / "phase3_loso_influence.png"
    fig.savefig(inf_png, bbox_inches="tight")
    plt.close(fig)
    return inf_png


def _save_trim_plots(
    eval_dir: Path,
    summary_df: pd.DataFrame,
    dpi: int = 200,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}

    pooled_df = summary_df[summary_df["scope"] == "pooled"]
    if not pooled_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=dpi)
        axes[0].bar(pooled_df["variant"], pooled_df["mae_mean"])
        axes[0].set_title("Paired Replay MAE (MirrorNet)")
        axes[0].set_ylabel("MAE")
        axes[1].bar(pooled_df["variant"], pooled_df["alpha_t_mean"])
        axes[1].set_title("Mean Gate Weight α_t")
        axes[1].set_ylabel("α_t")
        fig.tight_layout()
        paired_png = eval_dir / "phase3_trim_paired_comparison.png"
        fig.savefig(paired_png)
        plt.close(fig)
        artifacts["paired_comparison_png"] = str(paired_png)

    scope_order = [
        s for s in ("pooled", "tail_affected_turns", "head_tail_affected_turns")
        if s in set(summary_df["scope"])
    ]
    trim_variants = [v for v in ("tail_trimmed", "head_tail_trimmed") if v in set(summary_df["variant"])]

    if scope_order and trim_variants:
        fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=dpi)
        x = np.arange(len(scope_order))
        width = 0.34 if len(trim_variants) == 2 else 0.5
        all_vals: list[float] = []
        for idx, v in enumerate(trim_variants):
            offset = (idx - (len(trim_variants) - 1) / 2.0) * width
            vals = [
                float(summary_df.loc[(summary_df["scope"] == sc) & (summary_df["variant"] == v), "delta_mae_vs_raw"].iloc[0])
                for sc in scope_order
            ]
            all_vals.extend(vals)
            ax.bar(x + offset, vals, width=width, label=v)
        ax.axhline(0.0, color="black", linewidth=0.9)
        if all_vals and min(all_vals) < 0:
            ax.set_ylim(bottom=min(all_vals) * 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(scope_order, fontsize=9.5)
        ax.set_ylabel("ΔMAE vs. raw")
        ax.set_title("Paired ΔMAE vs. Raw Across Scopes (MirrorNet)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        delta_png = eval_dir / "phase3_trim_delta_mae_grouped.png"
        fig.savefig(delta_png, bbox_inches="tight")
        plt.close(fig)
        artifacts["delta_mae_grouped_png"] = str(delta_png)

    return artifacts


def _save_xai_share_comparison_plot(
    eval_dir: Path,
    comp_df: pd.DataFrame,
    dpi: int = 200,
) -> str | None:
    if comp_df.empty or not {"p1_acoustic_share_pct", "p3_acoustic_share_pct"}.issubset(comp_df.columns):
        return None
    labels = [t[:1].capitalize() for t in comp_df["trait"]]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=dpi)
    ax.bar(x - w / 2, comp_df["p1_acoustic_share_pct"], width=w, label="Phase 1 Acoustic %")
    ax.bar(x + w / 2, comp_df["p3_acoustic_share_pct"], width=w, label="Phase 3 Acoustic %")
    ax.axhline(50.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share (%)")
    ax.set_title("Acoustic Share Drift: Phase 1 vs. Phase 3 (MirrorNet)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_png = eval_dir / "phase3_xai_share_p1_vs_p3.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def _save_xai_zeroing_comparison_plot(
    eval_dir: Path,
    comp_df: pd.DataFrame,
    dpi: int = 200,
) -> str | None:
    required = {"p1_delta_y_acoustic", "p3_delta_y_acoustic", "p1_delta_y_linguistic", "p3_delta_y_linguistic", "p1_delta_mae", "p3_delta_mae", "p1_delta_alpha_t", "p3_delta_alpha_t"}
    if comp_df.empty or not required.issubset(comp_df.columns):
        return None
    labels = [t[:1].capitalize() if t != "overall" else "Overall" for t in comp_df["trait"]]
    x = np.arange(len(labels))
    w = 0.36
    metrics = [
        ("delta_y_acoustic", "Δy_A"),
        ("delta_y_linguistic", "Δy_L"),
        ("delta_mae", "ΔMAE"),
        ("delta_alpha_t", "Δα_t"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=dpi)
    for ax, (col, title) in zip(axes.flat, metrics):
        ax.bar(x - w / 2, comp_df[f"p1_{col}"], width=w, label="Phase 1")
        ax.bar(x + w / 2, comp_df[f"p3_{col}"], width=w, label="Phase 3")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_title(f"{title}: Phase 1 vs. Phase 3")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes.flat[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    out_png = eval_dir / "phase3_xai_zeroing_p1_vs_p3.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)
