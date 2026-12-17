# DC-M01 ドキュメント全体案内

## 0. この地図について

本ファイルは `DC-M01` の `docs/` 配下にある **予定（`plans/`）・候補（`candidates/`）・現行仕様/台帳（`specs/`）・旧予定（`archive/`）** を整理した全体案内です。  
`KAITO9999/DC-M01` の `docs/` 直下に存在した全ファイル（10/29〜12/12）を網羅し、現行契約として残すべきものと当時の作業記録として退避すべきものを仕分けしています。判定が割れる境界ファイルは末尾の **「4. 旧予定かどうか要確認（保留リスト）」** に明示しています。

---

## 1. ディレクトリ構成（全体ツリー）

```text
docs/
├── INDEX.md                                      # 全体案内（予定・候補・仕様・旧予定の地図）
│
├── plans/                                        # 【1. 予定（実行順・ゲートに組込済）】
│   ├── _master/                                  # 全体統括（横断）
│   │   ├── core_design_philosophy.md
│   │   ├── TERMINAL_GOALS_memory-world-checklist-hyai.md
│   │   ├── 2026-11-13_master-implementation-plan.md
│   │   ├── 2026-12-17_mechanism-and-dependency-schedule.md  # 機構別整理ビュー（依存ツリー・判断基準・候補統合先、参照専用）
│   │   └── EXECUTION_QUEUE.md                    # 短期実行キューのみ（旧節は archive へ分離）
│   ├── native/                                   # ── 独自実装 ──
│   │   ├── P0_P1_P4/                             # 2026-11-13_language-virtual-linux-demo-learning-plan.md
│   │   ├── P1_P2_multimodal/                     # 2026-11-11_gru-native-multimodal-rebuild-plan.md
│   │   ├── P3_effective_neuron/                  # 2026-11-13_effective-neuron-system-plan.md
│   │   └── P6_backend/                           # BACKEND_EXECUTION_MATRIX.md
│   └── research/                                 # ── 研究実装 ──
│       ├── P1_representation/                    # 2026-12-09_hmdlm-integration.md
│       └── P0_P4_unified_roadmap/                # 2026-12-02_unified-learning-and-runtime-roadmap.md
│
├── candidates/                                   # 【2. 候補（PLAN ONLY / 未採択・調査中）】
│   ├── _registry/                                # 2026-12-17_candidates-by-environment.md, 2026-12-17_kv-ar-hybrid-candidate-additions.md, 2026-12-05_research-candidates.md, 2026-11-28_research-sources-index.md
│   ├── native/                                   # ── 独自実装候補 ──
│   │   ├── P0_P4_reasoning_eval/                 # 2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md
│   │   ├── P1_benchmark_weight_edit/             # 2026-12-08_benchmark-and-weight-edit-plan.md
│   │   ├── P4_memory_chsr/                       # 2026-12-08_conversation-history-snapshot-retrieval.md
│   │   ├── P6_resource_autonomy/                 # 2026-11-28_resource-budget-autonomy-track.md
│   │   └── cross_runtime_arch/                   # 2026-11-29_integrated-runtime-reasoning-architecture.md
│   └── research/                                 # ── 研究実装候補 ──
│       ├── P0_P4_tool_action/                    # research-track-flowagent, research-track-lara-vla, diffusion-native-tool-execution-study
│       ├── P1_latent_and_transfer/               # research-track-coconut, research-track-latent-ecot, teacher-transfer-and-language-integrity
│       ├── P1_P3_embedding_neuron/               # embedding-representation-and-cuvs-track, 2026-11-13_effective-neuron-research-plan.md
│       ├── P2_P4_multimodal_world/               # research-track-pearl
│       ├── P3_P4_memory_calibration/             # sequence-memory-inference-candidates, knowledge-boundary-and-calibration-plan, self-improvement-learning-track
│       └── P6_execution_backend/                 # 2026-11-29_burn-first-native-execution-plan.md
│
├── specs/                                        # 【補足枠：予定表ではない現行仕様・運用台帳】
│   ├── ACTIVE_PATH.md
│   ├── COMMANDS.md
│   ├── FOUNDATION_ARCHITECTURE.md
│   ├── PROVIDER_LEARNING_ROUTE.md
│   ├── LEARNING_DATA_CANDIDATES.md
│   ├── DELTA_STATE_PROGRESSION.md
│   ├── 2026-11-28_crosscutting-replacement-audit.md
│   ├── 2026-10-31_reward_control.md
│   ├── 2026-11-05_utf8_memory_layout.md
│   ├── 2026-11-06_evidence_weighting.md
│   └── 2026-11-13_p6-local-placement-runtime.md  # ※11/28 新方針追記あり
│
└── archive/                                      # 【3. 旧予定（削除せず退避）】
    ├── 2026-10_initial_architecture/             # 10/29〜10/31 初期設計・経済性・RL・予測・OpenCL 等
    ├── 2026-11_qwen_mainline_superseded/         # 11/04〜11/13 旧路線・Qwen3.5 主軸期・監査等
    ├── 2026-12_ncm_hdlm_superseded/              # 11/14〜11/29 NCM/P1-P6 監査・診断・旧統合路線等
    └── extracted_history/                        # EXECUTION_QUEUE.md / ACTIVE_PATH.md から切り出した過去スナップショット
```

> **補足（研究候補に関する引き継ぎメモ）**: `plans/research/P1_representation/2026-12-09_hmdlm-integration.md` に関連し、調査時点で HMDLM の公式コードは非公開・未リリースであったため、代替・比較対象として `Bolmo` / `Eso-LMs` / `DiffuMamba` 等が候補調査線上に挙がっていたことを付記します（ツリー構造自体は上記から変更していません）。

---

## 2. 現行台帳・仕様（`specs/`）配置一覧

予定表（`plans/`）でも未採択候補（`candidates/`）でもない、現行の運用台帳・横断監査・基盤仕様をここに置きます。

| 分類 | ファイル名 | 役割・備考 |
| --- | --- | --- |
| 現行台帳・横断資料（C群） | `ACTIVE_PATH.md` | 現行アクティブパスの台帳（旧節は `archive/extracted_history/` へ分離） |
| 現行台帳・横断資料（C群） | `COMMANDS.md` | 実行コマンド・運用手順 |
| 現行台帳・横断資料（C群） | `FOUNDATION_ARCHITECTURE.md` | 基盤アーキテクチャ定義 |
| 現行台帳・横断資料（C群） | `PROVIDER_LEARNING_ROUTE.md` | プロバイダ学習ルート台帳 |
| 現行台帳・横断資料（C群） | `LEARNING_DATA_CANDIDATES.md` | 学習データ候補台帳 |
| 現行台帳・横断資料（C群） | `DELTA_STATE_PROGRESSION.md` | 状態遷移・差分進行仕様 |
| 現行台帳・横断資料（C群） | `2026-11-28_crosscutting-replacement-audit.md` | 横断置換監査（最新契約） |
| 現行基盤仕様（A群より残置） | `2026-10-31_reward_control.md` | 報酬制御の基盤契約 |
| 現行基盤仕様（A群より残置） | `2026-11-05_utf8_memory_layout.md` | UTF-8 メモリレイアウト仕様 |
| 現行基盤仕様（A群より残置） | `2026-11-06_evidence_weighting.md` | 根拠重み付け仕様 |
| 現行配置方針（B群より残置） | `2026-11-13_p6-local-placement-runtime.md` | P6 ローカル配置ランタイム（※11/28 新方針追記あり） |

---

## 3. 旧予定・履歴退避（`archive/`）仕分け一覧

10/29〜11/29 のファイル群のうち、**時点スナップショット・旧モデル路線・完了/置換済み監査**と判断したものを以下へ退避します（削除はしません）。

### 3-1. `archive/2026-10_initial_architecture/`
- 10/29 初期設計・状況記録（リポジトリ実在確認分を追加）:
  - `architecture_plan.md`
  - `agent_training_plan_2026-10-30.md`
  - `implementation_status_2026-10-29.md`
  - `elite_rl_design.md`
  - `gpu_feasibility_audit_2026-10-29.md`
  - `qat_context_memory_design_2026-10-29.md`
  - `reward_learning_research_2026-10-29.md`
  - `2026-10-30_learning_economy.md`
- 予測・数値モデル系（5本）:
  - `2026-10-30_forecast_attention_staged-memory.md`
  - `2026-10-30_fps_adaptive_snapshots_and_model_assessment.md`
  - `2026-10-31_forecast_conservative.json`
  - `2026-10-31_forecast_moderate.json`
  - `2026-10-31_forecast_optimistic.json`
- 初期実験・OpenCL/360M/初期探索系:
  - `2026-10-31_memory_first_reasoning_opencl.md`
  - `2026-10-31_research_curve_comparison.md`
  - `2026-11-04_360m_inference_console.md`

### 3-2. `archive/2026-11_qwen_mainline_superseded/`
- 11/04〜11/13 旧路線・Qwen3.5 主軸期・監査・変換記録:
  - `2026-11-04_qwen35_recurrent_step.md`
  - `2026-11-05_memory_reasoning_intent_and_priorities.md`
  - `STRUCTURE_AUDIT_2026-11-05.md`
  - `2026-11-06_resume-state.md`
  - `2026-11-08-recurrent-model-conversion.md`
  - `2026-11-09-memory-first-workbench-expansion.md`
  - `2026-11-09_memory-first-implementation-roadmap.md`
  - `2026-11-09_memory-first-implementation-status.md`
  - `DC-M01_SYSTEM_ARCHITECTURE_REVIEW_2026-11-09.md`
  - `2026-11-10_qwen35-quantization-assessment.md`
  - `2026-11-11_tinychargru_unified_multimodal_status.md`（`2026-11-11_gru-native-multimodal-rebuild-plan.md` へ移行前の中間ステータス）
  - `2026-11-13_architecture-audit.md`
  - `2026-11-13_design-implementation-reconciliation.md`
  - `2026-11-13_p6-learning-method-review.md`

### 3-3. `archive/2026-12_ncm_hdlm_superseded/`
- 11/14〜11/15 時点の診断・追補・置換済み監査および 11/29 旧統合路線:
  - `2026-11-14_auto-placement-and-training-review.md`
  - `2026-11-14_batch-memory-and-training-diagnostics.md`
  - `2026-11-14_qwen35-and-training-review.md`
  - `2026-11-15_acceleration-and-learning-expansion.md`
  - `2026-11-15_architecture-and-context-replacement-audit.md`
  - `2026-11-15_cpu-thread-budget.md`
  - `2026-11-15_native-model-and-job-management-update.md`
  - `2026-11-15_ncm-semantic-tokenizer-integration.md`
  - `2026-11-15_p1-p6-training-research-and-p0-plan.md`
  - `2026-11-15_resource-driven-maintenance.md`
  - `2026-11-15_training-pipeline-audit.md`
  - `2026-11-15_trim-audit.md`
  - `2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`

### 3-4. `archive/extracted_history/`
- `EXECUTION_QUEUE.md` および `ACTIVE_PATH.md` から切り出した過去スナップショット・完了済みセクション。

---

## 4. 旧予定かどうか要確認（保留リスト）

以下のファイルは、**現行実装の契約として `specs/`（または `plans/`）に残すべき要素**と、**11/15 以前の旧版として `archive/` へ退避すべき要素**が混在しているため、引き継ぎ時または最終整理時に中身を見て確定してください（`scripts/reorganize_docs.sh` では安全のため `docs/` 直下に残す設定になっています）。

### A群（10/30〜11/08）の保留項目
- `2026-10-30_reward_stability_and_qat.md` — `reward_control.md` に統合済みなら `archive/`、QAT 制約が独立契約なら `specs/`
- `2026-10-31_md_cache_importance_reward_drive.md` — キャッシュ重要度駆動が現行実装に残っているか要確認
- `2026-10-31_training_validation_integrity.md` — 検証整合性ルールが現行テスト基盤に生きているか要確認
- `2026-10-31_tokenizer_safe_input.md` — UTF-8 入力安全契約が `utf8_memory_layout.md` に吸収されたか要確認
- `2026-11-01_arithmetic_generalization.md` / `2026-11-01_curiosity-and-exploration.md` / `2026-11-01_problem-weighting-specialist-memory.md` — 現行学習方針に残るか、初期実験記録として `archive/` か要確認
- `2026-11-01_tool-use-and-html-control.md` — ツール利用・HTML 制御の現行契約か旧版か要確認
- `2026-11-04_reward_memory_calibration.md` — `knowledge-boundary-and-calibration-plan` 側へ移行済みか、`specs/` 残置か要確認
- `2026-11-04_logic_audit.md` — 監査基準が現行か時点記録か要確認
- `2026-11-05_foundation-and-access-implementation-plan.md` — `FOUNDATION_ARCHITECTURE.md` に移行済みなら `archive/`
- `2026-11-05_hyai-mutual-auth-integration-plan.md` — HyAI 相互認証の現行仕様か旧計画か要確認
- `2026-11-06_memory-compression-audit.md` / `2026-11-06_spatial-symbol-datasets.md` — 現行データ/圧縮仕様か旧記録か要確認
- `2026-11-07_external-correction-path.md` / `2026-11-07_memory-html-qatsplit.md` / `2026-11-08-web-search-memory-management.md` — 現行経路か置換済みか要確認

### B群（11/09〜11/15）の保留項目
- `2026-11-11_shared-model-duplex-ncm-inference.md` — ※NCM 表記を含むが一部概念を流用中。流用概念を抽出して `specs/` に残すか、`archive/2026-12_ncm_hdlm_superseded/` 側で参照用として残すか要確認
- `2026-11-15_backend-and-structured-output-followup.md` — 現行 `BACKEND_EXECUTION_MATRIX.md` に統合済みか未完了追補があるか要確認
- `2026-11-15_tool-demo-dataset-implementation.md` / `2026-11-15_tool-demo-dataset-v2-implementation.md` / `2026-11-15_tool-help-and-manual-token-candidates.md` — `P0_P1_P4` 計画に統合済みか、v2 実装仕様として `specs/` に残すか要確認

---

## 5. 公開・フォルダ整理時の適用手順

リポジトリルートで `bash scripts/reorganize_docs.sh` を実行すると、`docs/` 直下のファイルを上記ツリーへ一括移動できます（GitHub の公開設定は `Settings > General > Danger Zone > Change repository visibility` から `Public` へ切り替えてください）。
