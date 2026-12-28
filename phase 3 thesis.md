### 一、现有稿件修改清单（Abstract & Chapters 1–3）

* **Abstract & Front Matter**
  * 实验设计由 `two-phase` 改为 `three-phase`：Phase 1（离线基准与双口径 XAI）、Phase 2（在线实时评估与采集质控）、Phase 3（冻结主干的离线回放、时序粒度、跨语种对照、首尾静音边界对照、双口径 XAI 与 LOSO 稳健性）。
  * 指标同步：`MAE`、`MSE`、`R²`、`Pearson r`、`StdRatio`、`Signed Bias`、累计 `RTF`、Stage-level `ICC3,1`、`5×5` 矩阵，以及双口径 XAI（`alpha_t × norm` 内部校准与跨域漂移对照；端到端置零扰动）。彻底移除 `rdis`。
  * 术语统一：`agree bias` 统一为 `acquiescence bias`。
  * **List of Symbols and Abbreviations**：删除 `rdis`，补齐 `StdRatio`、`Signed Bias`、`Δαt`（或 `Δalpha_t`）、`RTF_cumulative` 及边界裁剪对照标识（`TailTrimmed`、`HeadTailTrimmed`）。
  * **List of Figures / Tables**：更新 Figure 3.1 标题与页码，预留 3.7 导航表及 Chapter 4 的 7 大主题图表条目。

* **Chapter 1（Introduction）**
  * **1.3 / 1.4（RQ & RO，不动核心骨架、不新增 RQ4）**：
    * **RQ1 / RO1**：保持不变（异步双引擎隔离架构与非阻塞低延迟）。
    * **RQ2 / RO2**：补充 *under offline benchmark, conversational noise, and boundary-trimming conditions*，收口 4.6（首尾静音边界对照）与 4.7（双口径 XAI）。
    * **RQ3 / RO3**：补充 *across temporal granularities (turn, stage, session) and robustness to outlier sessions*，收口 4.3（TAT 三粒度）与 4.5（LOSO）。
  * **1.5（Research Scope and Significance）**：两阶段改为三阶段，注明 Phase 1 与 Phase 2 均包含前置 EDA 质控留痕（Phase 1 EDA 仅作前置核查与对齐，不单独展开结果表；Phase 2 EDA 用于定位采集缺陷与偏科样本），且 Phase 3 复用 Phase 2 落盘数据并冻结 `mirrornet.pt`，不占用在线推理延迟。

* **Chapter 2（Literature Review）**
  * 保持不变。

* **Chapter 3（Methodology）**
  * **3.1 & Figure 3.1**：拓展为 **three-phase** 流程，补画 Phase 3 分支并删去 `rdis`。
  * **3.3.2 & 3.3.3**：核对 `Ltotal` 中 `λ3e` 符号一致性；明确 `alpha_t × norm` 内部归因以 Phase 1 `forward_xai_test` 为同分布锚点，Phase 3 仅作为独立诊断/跨域漂移对照表；注明全链路输入特征无 `clip`（`input_clip: null`），`clip(0.0, 1.0)` 仅作用于最终 OCEAN 输出边界。
  * **3.5 & 3.6.2（对齐实装）**：补写后台 5 线程 `_SCORING_EXECUTOR`、`get_or_update_c_features`（`c_turns`、`c_weight_sec`）、`save_turn_features_npz`、按 `turn_id` 去重、`goodbye_prompt_pending` 终局等待 `_last_scored_turn_id` 后置 `completed` 并清租约；明确 Phase 2 线上运行双模型（`MirrorNet` + `Unimodal Acoustic LightGBM`）单轮推理与累计态落盘，以及只读 EDA 边界诊断口径（保留句首思考缓冲，不改动线上落盘）。
  * **新增 3.6.3（Phase 3: Offline Replay & Robustness Analysis）**：
    * 复用 `audio/*.wav`、`features/*.npz`、`turns.jsonl`、`scores.jsonl` 与 BFI-44 `questionnaire.json`，全程冻结 `mirrornet.pt`。三方裁剪对照走隔离 replay 重算，不与原生快照混比。
    * 校验 `acoustic_scaler.joblib`（`SCALE_ACOUSTIC=True`）与 `manifest.json`（锁定 `n_turns_used`、`missing_npz_count`、全量 $N$、`scaler_sha256`、`xai_stats` 来源、`input_clip: null` 及裁剪护栏/回退统计）。
    * 明确 **4.3–4.7 仅聚焦 `MirrorNet`**（如需对比基线仅作附录或表注说明，不进主表）：包含 `Raw`、`TailTrimmed`（采集缺陷补齐对照，保留句首思考静默）与 `HeadTailTrimmed`（首尾静音边界敏感性对照）的同源离线回放配对、双口径 XAI（`run_xai_share` 与 `run_xai_zeroing` 独立函数、独立落盘）、累计态 `Turn / Stage / Session` 聚合、`en`/`zh` 分语种对照与 LOSO 抽检（全量 $N$ 进主表，不删离群人）。

---

### 二、Section 3.7 Evaluation Metrics 定稿

**开头放置中性研究维度导航表（不带 Chapter 4 节号）：**

| Evaluation Dimension | Phase / Data Source | Evaluated Models | Core Metrics |
| :--- | :--- | :--- | :--- |
| Overall Performance & Domain Shift | Phase 1 (`ChaLearn` Test); Phase 2 (`Live`); Phase 3 (`Replay`) | All 6 models | `MAE`, `r`, `StdRatio`, `Signed Bias` (P1 adds `MSE`/`R²`/`1-MAE`) |
| Live Real-Time Performance | Phase 2 (`Live` runtime logs) | `MirrorNet` & `A-LGBM` | `T_feat`, `T_inf`, `T_total`, `RTF_cumulative` |
| Temporal Granularity & TAT Stage | Phase 3 (`scores.jsonl` cumulative snapshots) | `MirrorNet` | `Turn`/`Stage`/`Session` error bars, `ICC3,1`, `5×5` matrix |
| Cross-Lingual & Local Accent Context | Phase 3 (`scores.jsonl`, split by `en`/`zh`) | `MirrorNet` | `MAE`, `r`, `StdRatio`, `Signed Bias`, `α_t` / `Δα_t`, `5×5` matrix |
| Outlier Sensitivity & LOSO Robustness | Phase 3 (subject-level `MirrorNet` table) | `MirrorNet` | `Full`, `Mean±SD`, `Min–Max`, `Max \|Δ\|`, Influence plot |
| Boundary Silence & Trimming Ablation | Phase 3 (`Raw` vs. `TailTrimmed` vs. `HeadTailTrimmed` replay) | `MirrorNet` | `MAE`, `Signed Bias`, `r`, `StdRatio`, `Δα_t`, trim/fallback stats |
| Explainability & Modality Attribution | Phase 1 (`Test`); Phase 3 (`Replay`) | `MirrorNet` | `alpha×norm` share (%) + provenance (`z_max_abs`, `z_p99_abs`, `scaler_sha256`); zeroing: `Δy_A`, `Δy_L`, `ΔMAE`, `Δα_t` |

**导航表下方展开 4 个定义小节（只写定义与边界，不剧透结果）：**

* **3.7.1 Core Prediction Error, Bias, and Distribution Metrics**：统一 `MAE`、`Pearson r`、`StdRatio`（`PredStd/TargStd`）；P2/P3 补 `Signed Bias`（`y_pred - y_true`）；`MSE`、`R²`、`Accuracy = 1 - MAE` 仅限 Phase 1。
* **3.7.2 Psychometric Validity and Temporal Consistency**：P2 仅报 Pooled `5×5` 区分效度矩阵；P3 报 `en`/`zh` 分语种矩阵（注明小分组 $N$ 仅作方向性对照）与 Stage-level `ICC3,1`（$k=4$）；注明 Turn/Stage/Session 基于线上**累计态快照**聚合（非独立切片差分）；彻底移除 `rdis`。
* **3.7.3 Computational Feasibility and Runtime Profiling**：`T_feat`、`T_inf`（双模型拆分）、`T_total`（mean/median/p95）与 `RTF_cumulative`；主口径分母为累计有效语音时长 `c_weight_sec`（仅在缺字段时回退单轮 `rtf`，标明为兜底口径而非主口径）；写明 `scored is False` 过滤与按 `turn_id` 去重口径。
* **3.7.4 Attribution, Perturbation, Boundary Trimming, and Robustness**：
  * **内部校准归因与跨域漂移对照（`run_xai_share`：`alpha_t × norm`）**：Phase 1 `forward_xai_test` 为同分布锚点；Phase 3 独立输出并单独成表用于横向对比跨域位移，强制附带客观溯源注脚（`z_max_abs`、`z_p99_abs`、`mean_norm_a` / `mean_norm_l`、`n_turns_used`、`missing_npz_count`、`scaler_sha256`、`xai_stats` 来源与 `input_clip: null`）。
  * **外部因果探针（`run_xai_zeroing`：端到端置零扰动）**：在 Phase 1（对齐锚点）与 Phase 3（仅 `MirrorNet`）置零 `u_a_s` / `u_l` 并重算 `α_t`，报 `Δy_A`、`Δy_L`、`ΔMAE`、`Δα_t` 与输出 `clip(0.0, 1.0)` 说明。
  * **首尾裁剪对照与 LOSO**：仅 `MirrorNet`；在同源离线回放中对比 `Raw`、`TailTrimmed`（句尾补齐，保留句首思考）与 `HeadTailTrimmed`（首尾边界敏感性，附保护窗与 `MIN_AUDIO_SEC` 回退统计），并报 LOSO 综合指标（5-trait mean：`Full`、`Mean±SD`、`Min–Max`、`Max |Δ|` + Influence 图）。

---

### 三、Chapter 4（Results）：按 7 大主题组织

* **4.1 Overall Model Performance & Domain Shift (P1 vs. P2 vs. P3)**
  * P1（6 模型含 `MSE`/`R²`/`1-MAE`）与 P2/P3（`MAE`/`r`/`StdRatio`/`Signed Bias`）上下分表展示，注明不直接混比绝对 `MAE`。
  * 配 P1 `MAE` vs. `StdRatio` 气泡图（气泡大小 = `r`）与 P2 Pooled `5×5` 热力图。
* **4.2 Live Real-Time Performance (`MirrorNet` & `A-LGBM`, P2)**
  * 后台异步延迟与 `RTF_cumulative` 汇总表（mean/median/p95）+ `T_total` / `RTF_cumulative` 分布双子图。
* **4.3 TAT Stage & Temporal Granularity (`MirrorNet`, P3)**
  * 基于累计态快照的 `Turn` / `Stage` / `Session` 误差棒图（`Mean ± SD`）、汇总表（含 Stage-level `ICC3,1`）与对应 `5×5` 矩阵。
* **4.4 Cross-Lingual & Local Accent Context (`MirrorNet`, P3)**
  * `en` vs. `zh` 分组表（`MAE`/`r`/`StdRatio`/`Signed Bias`）、`TriBar` 图（`MAE` 与 `α_t` / `Δα_t`）及分语种 `5×5` 热力图（1×2 子图或放附录），均限定为 `MirrorNet` 产物。
* **4.5 Outlier Sensitivity & LOSO Robustness (`MirrorNet`, P3)**
  * 全量 $N$ 折 LOSO 汇总表（`Full`/`Mean±SD`/`Min–Max`/`Max |Δ|`）+ **Influence 图**（排序水平棒棒糖图，标注语种标签定位离群被试进 Case Study）；逐被试明细放附录。
* **4.6 Boundary Silence & Trimming Ablation (`MirrorNet`, P3)**
  * `Raw`、`TailTrimmed`（采集缺陷补齐）与 `HeadTailTrimmed`（首尾静音边界敏感性）三方配对汇总表（含偏科子集如 `abcde` 与回退率）+ 双柱/折线对比图（`MAE`、`StdRatio`、`Signed Bias` 与 `Δα_t` 漂移）。
* **4.7 Model Explainability & Modality Attribution (`MirrorNet`, P1 & P3)**
  * **4.7.1 Internal Calibration & Cross-Domain Share Drift (`run_xai_share`)**
    * Phase 1 vs. Phase 3 独立成表，配 5 维度 A/L 占比柱状图；表注客观列出 `z_max_abs`、`z_p99_abs`、`input_clip: null` 与 `scaler_sha256` 溯源信息。
  * **4.7.2 End-to-End Zeroing Perturbation (`run_xai_zeroing`)**
    * Phase 1 与 Phase 3 对齐表及双柱图（`Δy_A`、`Δy_L`、`ΔMAE`、`Δα_t`）。

---

### 四、Chapter 5（Discussion）

* **5.1 Regression Toward the Mean and APP-to-APR Scale Mismatch Persist Across Settings**（对应 4.1）
* **5.2 Boundary Silence, Cross-Lingual Factors and Modality Reliance**（对应 4.4、4.6、4.7；结合 `TailTrimmed` 的采集缺陷补齐效果与 `HeadTailTrimmed` 的首尾静音敏感性，用 `4.7.1` 的 P1 vs. P3 份额位移及局部极端 Z-score 溯源注脚客观论证跨域分布偏移，并与 `4.7.2` 置零扰动形成互补论证）
* **5.3 Temporal Aggregation Granularity: Turn vs. Stage vs. Session Trade-offs**（对应 4.3）
* **5.4 Engineering Feasibility Outpaces Zero-Shot Trait Validity**（对应 4.2）
* **5.5 Methodological Implications: Zero-Shot Baselines, Statistic Provenance and LOSO Robustness**（对应 4.5）

---

### 五、Chapter 6（Conclusion）

* **6.1 Conclusion**：按 RQ1–RQ3 收口异步双引擎闭环、模态与门控补偿、首尾边界对照与跨语种 APP-to-APR 迁移边界。
* **6.2 Limitations**：小样本与人口学覆盖、中文 ASR 错字与短句敏感性、句尾长尾残留与被试偏科、边界裁剪不等同于全量去静音（句中停顿仍保留）、Live 与 ChaLearn 底层声学分布偏移（局部极端 Z-score 与 `input_clip: null` 下的 `alpha_t × norm` 漂移）、累计态快照平滑残留、离群被试波动、测量信度不足，以及非临床/非招聘伦理边界。
* **6.3 Future Work**：扩大双语自评对齐样本、ASR 置信度/时长自适应加权、跨域声学通道归一化与独立验证集校准、低干扰自适应交互策略。