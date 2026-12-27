### MindMirror Phase 1 / Phase 2 / Phase 3 完整执行方案

#### 一、Phase 1：底座补齐与扰动锚点
* **`utils.py`**：将 `acoustic_scaler.joblib` 持久化纳入 `load_phase1_data`（落盘至 `output/phase1_outputs/checkpoints/acoustic_scaler.joblib`，对齐 `nan_to_num` 口径），清理未用导入与冗余占位逻辑。
* **`evaluation.py`**：删去未进主线的重复聚合与闲置元数据读取，保留 6 模型横向对比（支撑 4.1）与三类基础导出；补齐端到端前向置零扰动 XAI（仅 `mirrornet`：`Δy_A`、`Δy_L`、`ΔMAE`、`Δalpha_t` 及 `clip(0.0, 1.0)` 说明）与可选 `signed_bias`。

#### 二、Phase 2：线上双模型收口（剔除分语种导出）
* **`utils_2.py`**：删除未引用 helper（如 `to_float32_array`），正式出表前将 `DEFAULT_EVAL_OUTPUT_DIR` 切回正式目录，按需保留 `stage_turns`、`stage_audio_sec`、`quality_flags`。
* **`evaluation_2.py`**：移除 `compute_guarded_r_dis`、分语种循环/导出与 `model_summaries_by_language`；不把 `xai_stats` / `acoustic_scaler.joblib` 塞回正式出表；正式出表前切回 `filter_mode="exclude"`，仅保留 `pooled` 双模型主表、`phase2_5x5_corr_{model}.csv`、运行时/累计 `RTF` 与 `phase2_subject_metrics.csv`。

#### 三、Phase 3：独立降噪 + 推理类 + 纯 MirrorNet 分步出表
* **模块分工**
  * `utils.py`：路径解析、去重与 `scored is True` 过滤、按 `turn_id` 左连接 `turns.jsonl`、`questionnaire.json` / `user.json` 元数据挂载、`acoustic_scaler.joblib` 校验（含 `scaler_sha256`）、统一 `OCEAN_COLS` 读写与缓存 `manifest` 校验（锁定 `n_turns_used`、`missing_npz_count`、全量 $N$、`xai_stats` 来源与 `input_clip: null`）。
  * `denoise.py`（独立预处理）：先执行并落盘降噪后音频/特征缓存，保留 `audio_quality_flag` 与时长元数据。
  * `inference.py`（`InferenceEngine` 类）：封装冻结权重与前向推理（支撑 `denoise`、`zeroing`，以及按需对齐用的 `replay`），并在 `manifest.json` 写明 `input_clip: null` 与 `xai_stats` 来源。
  * `evaluation.py`：硬编码 `main(arg)` 分发独立主函数，分步运行；**4.3–4.7 仅聚焦 `MirrorNet`**
    1. `run_replay()`（按需/对齐入口）：仅在缺字段、需回放 parity 校验或补齐基线对齐时调用 `InferenceEngine.run("replay")`。
    2. `run_denoise_eval()`（4.6）：消费 `denoise.py` 产物并调用 `InferenceEngine.run("denoise")`，输出 `Raw vs. Denoised` 表/图。
    3. `run_granularity()`（4.3）：直读 Phase 2 原生记录（`scores.jsonl` + `turns.jsonl`）聚合 `Turn / Stage / Session`、`5×5` 与 Stage `ICC3,1`（标注累计态快照口径）。
    4. `run_by_lang()`（4.4）：直读 Phase 2 原生记录（`scores.jsonl` + `language` + `y_true`），按 `en`/`zh` 输出 `MirrorNet` 指标、`5×5` 与 `α_t` / `Δα_t`。
    5. `run_loso()`（4.5）：直读 Phase 2 原生被试级 `MirrorNet` 预测表，做纯数学留一剔除（`Full`、`Mean±SD`、`Min–Max`、`Max |Δ|`、`Δ_i`）与 Influence 排序，主表不删离群人。
    6. `run_xai_share()`（4.7.1，独立函数 & 独立落盘）：基于冻结权重与回放/特征缓存计算 `alpha_t × norm` 声学/文本占比（仅作 Phase 3 独立诊断/跨域漂移对照表，不覆盖 Phase 1 锚点），并强制输出溯源字段（`z_max_abs`、`z_p99_abs`、`mean_norm_a`、`mean_norm_l`、`n_turns_used`、`missing_npz_count`、`scaler_sha256`、`xai_stats` 来源、`input_clip: null`）。
    7. `run_xai_zeroing()`（4.7.2，独立函数 & 独立落盘）：调用 `InferenceEngine.run("zeroing")` 落盘端到端置零扰动结果，计算 `Δy_A`、`Δy_L`、`ΔMAE`、`Δα_t` 及输出 `clip(0.0, 1.0)` 说明。

#### 四、溯源与代码核对底线（替代原“一次性诊断留证”定位）
* **跨域偏移与归因溯源**：不再把 `alpha_t × norm` 塞回 `evaluation_2.py` 正式出表；改为在 `run_xai_share()` 独立落盘中直接记录 `z_max_abs`、`z_p99_abs`、`mean_norm_a`/`mean_norm_l` 与份额位移，供 Chapter 4.7.1 与 5.2 交叉对照。
* **输入截断核对结论**：`feature_extractor.py`、`session_manager.py`、`stream_handler.py`、`personality_engine.py` 与 `mirrornet.py` 全链路均无 `u_A` / `u_a_scaled` 的 `clip` 或 `clamp`（仅做 `nan_to_num` 与最终 OCEAN 输出裁剪），且历史回填缺帧会带来轻微权重偏差；保持线上权重与历史口径不变，仅在 `inference.py` 的 `manifest.json` 与 `run_xai_share()` 溯源注脚中登记 `input_clip: null`。

#### 五、执行顺序与全局护栏
* **跑序**：Phase 1 → Phase 2（`exclude` + 正式目录出表）→ `denoise.py` → `evaluation.py` 依次执行 `granularity`、`by_lang`、`loso`、`xai_share`、`xai_zeroing` 及 `denoise`；缺字段或需核对时再补跑 `replay`。
* **护栏**：直读原生记录前校验 `mirrornet` 预测、`alpha_t` 完整性与 `filter_mode="exclude"`；缓存绑定 `manifest`（`n_turns_used`、`missing_npz_count`、全量 $N$、scaler 路径/`scaler_sha256`、`xai_stats` 来源、`input_clip: null`）；全程不重算 `r_dis`，主表不混入 `MSE`/`R²`/`1-MAE`，不在 Phase 3 重复占用在线 `T_feat`/`T_inf`/`RTF` 主口径。