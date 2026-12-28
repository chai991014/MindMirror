### MindMirror Phase 1 / Phase 2 / Phase 3 完整执行方案

#### 一、Phase 1：底座补齐、EDA 留痕与扰动锚点
* **`utils.py`**：将 `acoustic_scaler.joblib` 持久化纳入 `load_phase1_data`（落盘至 `output/phase1_outputs/checkpoints/acoustic_scaler.joblib`，对齐 `nan_to_num` 口径），清理未用导入与冗余占位逻辑。
* **离线 EDA 留痕**：Phase 1 阶段已执行数据与特征分布 EDA（仅作为前置核查与跨数据集对齐依据，论文正文不单独展开 Phase 1 EDA 结果表）。
* **`evaluation.py`**：删去未进主线的重复聚合与闲置元数据读取，保留 6 模型横向对比（支撑 4.1）与三类基础导出；补齐端到端前向置零扰动 XAI（仅 `mirrornet`：`Δy_A`、`Δy_L`、`ΔMAE`、`Δalpha_t` 及 `clip(0.0, 1.0)` 说明）与可选 `signed_bias`。

#### 二、Phase 2：线上双模型收口、质控 EDA 与分语种剔除
* **`eda.py`（质控诊断，只读）**：复用现有依赖与黑白名单过滤，输出 `eda_phase2_summary.json`、`eda_phase2_subjects.csv`、`eda_phase2_turns_quality.csv`、`eda_phase2_targets.csv` 与声学/目标相关性图；包含自适应首尾边界诊断（`lead_silence_sec`、`lead_silence_ratio_pct`、`interior_silence_ratio`、`tail_silence_sec`、`trailing_silence_sec`、多阈值占比与按被试长尾统计），用于定位采集缺陷与偏科样本，不改动线上落盘。
* **`utils_2.py`**：删除未引用 helper（如 `to_float32_array`），正式出表前将 `DEFAULT_EVAL_OUTPUT_DIR` 切回正式目录，按需保留 `stage_turns`、`stage_audio_sec`、`quality_flags`。
* **`evaluation_2.py`**：移除 `compute_guarded_r_dis`、分语种循环/导出与 `model_summaries_by_language`；不把 `xai_stats` / `acoustic_scaler.joblib` 塞回正式出表；正式出表前切回 `filter_mode="exclude"`，仅保留 `pooled` 双模型主表、`phase2_5x5_corr_{model}.csv`、运行时/累计 `RTF` 与 `phase2_subject_metrics.csv`。

#### 三、Phase 3：独立首尾裁剪 + 推理类 + 纯 MirrorNet 分步出表
* **模块分工**
  * `utils.py`：路径解析、去重与 `scored is True` 过滤、按 `turn_id` 左连接 `turns.jsonl`、`questionnaire.json` / `user.json` 元数据挂载、`acoustic_scaler.joblib` 校验（含 `scaler_sha256`）、统一 `OCEAN_COLS` 读写与缓存 `manifest` 校验（锁定 `n_turns_used`、`missing_npz_count`、全量 $N$、`xai_stats` 来源、`input_clip: null` 及裁剪溯源字段）。
  * `trim.py`（独立离线预处理，不改 Phase 2 原生库）：基于现有依赖生成两份隔离缓存与清单（`tail_trim_manifest.json` / `head_tail_trim_manifest.json`，记录删减秒数与 `MIN_AUDIO_SEC` 回退次数）：
    * `TailTrimmed`（采集缺陷补齐对照）：仅裁剪检测到的语音末帧 + 保护窗之后的句尾长尾静音，保留句首思考静默。
    * `HeadTailTrimmed`（静音边界敏感性对照）：在 `TailTrimmed` 基础上进一步裁掉句首静音边界，用于检验边界静音特征对模型判断的影响。
  * `inference.py`（`InferenceEngine` 类）：封装冻结权重与前向推理（仅保留 `replay` 与 `zeroing`；裁剪变体通过独立目录/缓存键调用 `replay` 完成同源回放），并在 `manifest.json` 写明 `input_clip: null` 与 `xai_stats` 来源。
  * `evaluation.py`：硬编码 `main(arg)` 分发独立主函数，分步运行；**4.3–4.7 仅聚焦 `MirrorNet`**
    1. `run_replay()`（按需/对齐入口）：仅在缺字段、需回放 parity 校验或补齐基线对齐时调用 `InferenceEngine.run("replay")`。
    2. `run_trim_eval()`（4.6，独立裁剪主对照）：消费 `trim.py` 与隔离 `replay` 缓存，输出 `Raw`、`TailTrimmed`、`HeadTailTrimmed` 三方配对对照表/图（`MAE`、`StdRatio`、`Signed Bias`、`α_t` 偏移及偏科子集如 `abcde`）；其余 `4.3–4.5`、`4.7` 模块保持单线主口径，仅在主对照出现异常时做定向旁路说明。
    3. `run_granularity()`（4.3）：直读 Phase 2 原生记录（`scores.jsonl` + `turns.jsonl`）聚合 `Turn / Stage / Session`、`5×5` 与 Stage `ICC3,1`（标注累计态快照口径）。
    4. `run_by_lang()`（4.4）：直读 Phase 2 原生记录（`scores.jsonl` + `language` + `y_true`），按 `en`/`zh` 输出 `MirrorNet` 指标、`5×5` 与 `α_t` / `Δα_t`。
    5. `run_loso()`（4.5）：直读 Phase 2 原生被试级 `MirrorNet` 预测表，做纯数学留一剔除（`Full`、`Mean±SD`、`Min–Max`、`Max |Δ|`、`Δ_i`）与 Influence 排序，主表不删离群人。
    6. `run_xai_share()`（4.7.1，独立函数 & 独立落盘）：基于冻结权重与回放/特征缓存计算 `alpha_t × norm` 声学/文本占比（仅作 Phase 3 独立诊断/跨域漂移对照表，不覆盖 Phase 1 锚点），并强制输出溯源字段（`z_max_abs`、`z_p99_abs`、`mean_norm_a`、`mean_norm_l`、`n_turns_used`、`missing_npz_count`、`scaler_sha256`、`xai_stats` 来源、`input_clip: null`）。
    7. `run_xai_zeroing()`（4.7.2，独立函数 & 独立落盘）：调用 `InferenceEngine.run("zeroing")` 落盘端到端置零扰动结果，计算 `Δy_A`、`Δy_L`、`ΔMAE`、`Δα_t` 及输出 `clip(0.0, 1.0)` 说明。

#### 四、溯源与代码核对底线（替代原“一次性诊断留证”定位）
* **跨域偏移与归因溯源**：不再把 `alpha_t × norm` 塞回 `evaluation_2.py` 正式出表；改为在 `run_xai_share()` 独立落盘中直接记录 `z_max_abs`、`z_p99_abs`、`mean_norm_a`/`mean_norm_l` 与份额位移，供 Chapter 4.7.1 与 5.2 交叉对照。
* **输入截断核对结论**：`feature_extractor.py`、`session_manager.py`、`stream_handler.py`、`personality_engine.py` 与 `mirrornet.py` 全链路均无 `u_A` / `u_a_scaled` 的 `clip` 或 `clamp`（仅做 `nan_to_num` 与最终 OCEAN 输出裁剪），且历史回填缺帧会带来轻微权重偏差；保持线上权重与历史口径不变，仅在 `inference.py` 的 `manifest.json`、`trim` 清单与 `run_xai_share()` 溯源注脚中登记 `input_clip: null` 及裁剪护栏参数。

#### 五、执行顺序与全局护栏
* **跑序**：Phase 1（含前置 EDA）→ Phase 2（`eda.py` 质控 + `exclude` 正式目录出表）→ `trim.py`（生成 `TailTrimmed` / `HeadTailTrimmed` 隔离缓存）→ `evaluation.py` 依次执行 `granularity`、`by_lang`、`loso`、`xai_share`、`xai_zeroing` 及 `trim_eval`；缺字段或需核对时再补跑 `replay`。
* **护栏**：直读原生记录前校验 `mirrornet` 预测、`alpha_t` 完整性与 `filter_mode="exclude"`；各裁剪变体独立累计、禁止跨缓存串台；缓存绑定 `manifest`（`n_turns_used`、`missing_npz_count`、全量 $N$、scaler 路径/`scaler_sha256`、`xai_stats` 来源、`input_clip: null` 与裁剪回退统计）；边界裁剪不视作全量去静音，全程不重算 `r_dis`，主表不混入 `MSE`/`R²`/`1-MAE`，不在 Phase 3 重复占用在线 `T_feat`/`T_inf`/`RTF` 主口径。