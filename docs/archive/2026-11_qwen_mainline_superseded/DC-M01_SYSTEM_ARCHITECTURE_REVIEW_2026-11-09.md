> **Historical snapshot (2026-11-09):** active-model statements predate the 2026-11-10 IQ4_NL + F16 mmproj promotion. Current runtime truth is in docs/ACTIVE_PATH.md and docs/2026-11-10_qwen35-quantization-assessment.md.

# DC-M01 全体機能・配置設計レビュー / Phase 0–3 実行ベース

- 作成日: 2026-11-09
- 対象: DC-M01 / Termux ARM64
- 目的: 全体機能の把握、配置方式の再整理、追加改善案の受け皿、Phase 0–3 実装仕様
- 状態: 現状調査＋設計案。未実装と記載した機能を実装済みとは扱わない。

---

## 0. 読み方・決定の優先順位

この文書は現状・採用案・未実装/要検証を区別する。ユーザーの基本整理案を優先する。

1. AI本体と、その状態・配置・履歴
2. 学習基盤
3. 計算基盤
4. 実行基盤
5. AIが直接利用する機能群（検索、視覚・音声・動画・GIF・PDF、予定ツリー、文書作成・分析など）
6. 外部との接続・実デバイス・権限・報酬/コスト管理

既存仕様と互換入口を維持し、コード移動は依存関係・副作用・テストを確認した範囲に限定する。

## 1. 現状の全体像

### 1.1 実行入口

| 種別 | 現在の入口 | 役割 |
|---|---|---|
| メインCLI | npx DC-M <command> → cli/dc-m.js | 利用者向けの正規入口 |
| 常駐AI | npx DC-M core start → python -m src.agent_runtime --service | ProviderRegistry / ProviderSupervisor 経由でモデルを起動 |
| 互換・開発CLI | python -m src.runtime_cli | 低レベル機能・開発操作。メイン入口と混同しない |
| 学習CLI | npx DC-M train ... → src.ai.native.train_sft | ネイティブモデルの学習ジョブ |
| チャットUI | dashboard/index.html | 常用チャット |
| 管理UI | dashboard/admin.html | 実験・管理・評価系 |

### 1.2 ソース配置の定量調査

ASTによる静的import走査（動的import・実行時の条件分岐は別途確認が必要）で確認した値:

- src 以下のPythonモジュール: 131
- 静的import辺: 約250
- src 直下に残るPythonファイル: 70
- テストファイル: 124
- 高faninの代表例: ai.native.model（20）、foundations.runtime.feature_freeze（10）、runtime_backends（10）、context_compression（8）、vulkan_gru_backend（8）
- 大きなファイル: ai/native/train_sft.py（約72 KB）、problem_solving.py（約53 KB）、runtime_cli.py（約51 KB）、benchmark_dashboard.py（約47 KB）、foundations/memory/workbench.py（約39 KB）

ファイル名だけで機械的に移動するのは危険。互換エイリアスを持つものと、まだ本体実装がrootに残るものを区別する。

### 1.3 既に存在する正規パッケージ

| 正規パッケージ | 既存の所有範囲 |
|---|---|
| src/ai/native/ | DC-M01所有モデル、TinyCharGRU、SFT、オンライン学習、データ取得、変換 |
| src/ai/external/ | 外部LLM/llama.cpp、Provider、外部モデルのメモリ接続 |
| src/ai/distillation/ | 蒸留経路（現状は限定的） |
| src/ai/testing/ | モデル評価・テスト用機能 |
| src/foundations/memory/ | 論理メモリ、Reasoning、Store、Workbench、Workspace |
| src/foundations/learning/ | 報酬・コスト、証拠重み付け、学習メモリ |
| src/foundations/compute/ | CPU実行器、実行配置計画 |
| src/foundations/execution/ | 操作ゲートウェイ、ファイル・コマンド・Remote境界 |
| src/foundations/evaluation/ | モデル/ツール評価 |
| src/foundations/runtime/ | Feature Freeze、Context Budget |
| src/foundations/graphics/ | Scene Graph |
| src/foundations/knowledge/ | 専門知識パッケージ |
| src/core_runtime/ | Provider登録、SAF、Supervisor、常駐ライフサイクル |
| src/backend_stack/ | バックエンド識別、環境検査、プローブ、ルーター |

互換aliasファイル（例: src/model.py、src/memory_store.py、src/learning_memory.py、src/compute_executor.py）は旧importを保持するための薄い入口であり、正規実装として数えない。

## 2. 推奨する正規配置

### 2.1 全体構造

    DC-M01/
    ├── cli/                         # 利用者向けの主入口（Node CLI）
    ├── dashboard/                   # Chat UI / Admin UI
    ├── configs/                     # 有効なモデル・実行・権限ポリシー
    ├── data/                        # 入力・評価・アップロード（生成物を分離）
    ├── docs/                        # 設計、Active Path、構造図、受け入れ条件
    ├── memory/                      # 実データの長期/セッション記憶
    ├── runtime/                     # 実行時スナップショット、状態、一時情報
    ├── reports/                     # 評価結果・監査結果
    ├── scripts/                     # 管理/移行/開発補助（本番経路から分離）
    ├── tests/                       # unit / integration / runtime acceptance
    └── src/
        ├── agent_runtime.py         # 互換可能な薄い常駐入口
        ├── runtime_cli.py           # 互換可能な薄いCLIディスパッチ入口
        ├── ai/
        │   ├── core/                # AI本体: 認知・推論制御・タスク計画統合
        │   ├── native/              # 自前モデル・重み・Tokenizer・学習
        │   ├── external/            # 外部モデルとランタイムAdapter
        │   ├── capabilities/        # AIが直接呼び出せる高水準機能API
        │   │   ├── web/             # Query planning / local retrieval / result synthesis
        │   │   ├── media/           # image / audio / video / GIF perception pipelines
        │   │   ├── documents/       # PDF / text / office文書の構造化・生成
        │   │   └── authoring/       # 文書・レポート・表・予定ツリーの生成
        │   └── testing/             # モデル専用評価
        ├── foundations/
        │   ├── memory/              # 配置、長期/動的作業領域、Snapshot、履歴
        │   ├── planning/            # 予定ツリー・依存関係・再開可能な進行状態
        │   ├── learning/            # 報酬・損益・コスト・学習信号
        │   ├── compute/             # CPU/GPU/NPUの実行契約・数値演算
        │   ├── execution/           # 認可済み副作用、ファイル、Process、Remote
        │   ├── evaluation/          # 正誤・安全性・有用性の独立評価
        │   ├── runtime/             # Feature Freeze、予算、Lifecycle補助
        │   ├── graphics/            # Text/2D/3D/Animation共通Scene Graph
        │   └── knowledge/           # 出典/ライセンス/ハッシュ付き知識
        ├── core_runtime/            # プロセス・Provider・サービス
        ├── backend_stack/           # 実行環境・ハードウェア・Backend adapter
        └── integrations/            # 外部サービス・Android・HyAI/MCP接続

これは最終配置の論理境界。空のフォルダを大量に作ることや、既存ファイルを一括移動すること自体を目標にしない。必要な機能が初めて追加・分割される時点で正規配置へ置き、既存root実装は互換facadeを残して移行する。

### 2.2 所有権の基本ルール

- ai/core: タスクを理解し、メモリを配置し、機能APIを選び、実行結果を検証して統合する。物理I/Oや権限の最終判断を持たない。
- ai/native: DC-M01が所有するモデル構造、Tokenizer、重み、学習・蒸留。外部モデルの重みを所有したかのように扱わない。
- ai/external: 外部モデルの実際の公開I/Oと状態だけをAdapter化する。非公開KV/hidden stateを推測で読み書きしない。
- ai/capabilities: AIから呼べる意味的な機能。解析・変換・検索計画・メディア表現・文書構成などのアルゴリズムを置く。
- foundations: どのモデルでも共有できる状態・権限・計算・学習・評価の基盤。
- core_runtime: プロセス寿命、Socket、Service、Providerの切替と再起動。
- backend_stack: 利用可能なCPU/GPU/NPU、ライブラリ、演算器の能力検査と実行器選択。
- integrations: HTTP、HyAI/MCP、Android APIなど外界との接続。副作用は必ずExecution/FeatureFreeze経由。
- dashboard/cli: UIは操作要求を出すだけ。コアのロジックを持たせない。

## 3. 「ツール」を分解し、AIの生機能に近づける

「検索」「画像」「PDF」「チェックリスト」を巨大な単一ツール呼び出しへ閉じ込めると、モデルに毎回手順を説明させる必要があり、状態や結果の再利用も弱くなる。次の4層へ分ける。

| 層 | 置き場所 | 例 | AIが扱うもの |
|---|---|---|---|
| 1. 認知・計画 | ai/core + foundations/planning | 依頼理解、タスクツリー、優先順位、依存関係 | typed state / graph |
| 2. ネイティブ機能API | ai/capabilities | 検索計画、画像特徴解析、PDF構造読取、文書構成 | typed input/output / direct function contract |
| 3. 実処理Backend | backend_stack または modality-specific backend | llama.cpp、画像/PDF parser、FFmpeg等の重い処理器 | バッファ、Tensor、構造データ |
| 4. 外部I/O・認可 | integrations + foundations/execution | HTTP、ファイル、MCP、Android、プロセス | permission-checked side effect |

重要な区別:
- AIが内部的に「検索を組み立てる」「PDFの構造を理解する」「画像の領域と物体関係を表す」「予定をツリーに分割する」処理は、単発ツールの中に閉じ込めず、内部API/メモリ操作として公開する。
- ネットワーク・ファイル書込・Process起動・Remote送信のような副作用は、モデルの内側へ直接埋め込まずホストの認可境界を通す。
- 「機能をAI内部へ寄せる」と「セキュリティ制御を取り外す」は別物。
- HTTPは現状ハード凍結のまま。Web検索の計画/結果処理APIを内部化しても、外部通信が有効になるわけではない。

### 3.1 優先して内部API化を検討する機能

| 機能 | 内部化する層 | 重い処理を分離する層 | 現状/制約 |
|---|---|---|---|
| Web検索 | Query Planner、結果統合、重複除去、出典台帳、検索記憶 | HTTP transport / browser adapter | HTTP hard freeze。内部検索計画と取得は別 |
| 画像 | 画像→領域/物体/関係/属性のtyped scene | decoder/vision encoder | 現行Qwen text routeは画像を理解しない |
| GIF/動画 | 時系列イベント、scene、差分、keyframe選択 | ffmpeg/codec/vision backend | decodeと意味解析を分離 |
| 音声 | waveform→音声イベント/文字/話者等のtyped表現 | codec/ASR/TTS backend | モデル側で処理可能と誤認しない |
| PDF | ページ・段落・表・図・座標・参照の構造 | parser/render backend | 入出力と解析ロジックを分離 |
| 文書作成 | document tree、styles、table、cross-reference | DOCX/PDF renderer | UIの外側に構造表現を置く |
| チェックリスト/予定 | task tree / dependency graph / evidence | UIや通知はadapter | 直線リストではなく分岐・並行・親子・再開 |
| 3D/Animation | Scene Graph、mesh、track、transform | mesh codec/render engine | SceneGraphは現在データ契約のみ |

### 3.2 レイテンシを下げるための原則

1. JSON/文章を内部関数の通過ごとに再シリアライズしない。可能な箇所は型付きPythonオブジェクト/ID参照/array bufferを直接渡す。LLMへ渡す境界だけ圧縮した表現にする。
2. 一度作った構造を再利用する。task tree、依存graph、scene graph、repository mapは差分更新し、毎回全件再生成しない。
3. 作業に必要な近傍だけ取得。全履歴や全コードを毎回読み込まず、親タスク・依存先・関連モジュール・関連する専門知識だけを参照する。
4. 静的Schema/Tool Registryはwarm cache。読み取り専用で小さく固定し、ユーザー入力や作業結果はDynamic deskへ。
5. 重いBackendはlazy load。画像・音声・動画・PDFの大型モデル/decoderを常時ロードせず、依頼時に必要なものだけロードし、TTL/メモリ圧力に応じて開放する。
6. BinaryはBinaryのまま移送。画像・音声・KV stateをJSON文字列へ変換しない。Metadataとpayloadを分離する。
7. CPU/GPU/NPUは測定後に選択。小さな操作をGPUへ送る転送コストを避ける。制御・メモリ・会計はCPUを基準にする。
8. 外部I/Oを低遅延化しても権限を省かない。permission checkはoperation境界に残す。HTTP freeze、workspace上限、Resource budgetを無効化しない。

## 4. 段階思考: Plan + Task Tree + Repository Map

### 4.1 参考にした開発エージェントのアイデア

OpenCode Plan/Build:
- Planは調査・計画に集中し、通常のファイル編集やシェル実行を許可しない/確認制にする。
- Build側へ切り替えてから実装・テストを実行する。
- Todo機能で複数工程の進行状態を保持する。
- Explore等の読み取り専用調査役と、実装役を区分けできる。

Aider Repository Map:
- 全ソースの内容を毎回読み込まず、重要なシンボル・関数署名・ファイル間依存を要約する。
- 依存グラフの重要度と、現在の依頼に関連する度合いにより、限られたToken budgetへ必要な情報だけ渡す。

参考:
- OpenCode Agents: https://opencode.ai/docs/agents/
- OpenCode Tools: https://opencode.ai/docs/tools/
- Aider Repository Map: https://aider.chat/docs/repomap.html

DC-M01向けに取り込むのはワークフローの構造であり、特定製品の内部実装をコピーすることではない。

### 4.2 採用する状態モデル

    REQUEST
      └─ PLAN (read-only)
           ├─ Goal / acceptance criteria
           ├─ Assumptions / unknowns / risks
           ├─ Task Tree
           │    ├─ Parent task
           │    │    ├─ Child A ──┐
           │    │    ├─ Child B   ├─ dependency edge
           │    │    └─ Child C ──┘
           │    └─ Parallel branches
           ├─ Relevant Repository Map
           └─ Resource / latency estimate
                 ↓ host approval / plan freeze
             EXECUTE (typed operations only)
                 ↓
             VERIFY (test / evidence / independent evaluator)
                 ↓
             COMMIT (state update / durable memory)
                 ↓
             REVIEW / REPLAN (failure -> graph delta, not restart from zero)

Task Tree node fields:
- id, parent_id, children[]
- title, goal, success_criteria
- status: PLANNED / READY / ACTIVE / BLOCKED / COMPLETED / SKIPPED / CANCELLED
- depends_on[] (DAG dependency; parent-child hierarchy is independent)
- priority, risk, estimated_cost, actual_cost
- stage: PLAN / EXECUTE / VERIFY / COMMIT
- evidence[], block_reason, attempts, revision
- capability_refs[], memory_refs[], artifact_refs[]

重要:
- Parent-childとdepends_onを混同しない。親はまとめ・責任範囲であり、dependencyは実行前提。
- 依存グラフは循環を拒否する。
- 完了はEvidence必須。モデルが自分で完了と言っただけでは確定しない。
- BLOCKEDは依存未達、権限不足、資源不足、外部待ち等の理由を明記する。
- 独立した枝は並列化可能。依存のないタスクを直列化しない。
- 失敗時は該当枝・依存先だけを再計画。全履歴を最初から再生成しない。
- Plan中はモデルが提案できても、副作用のあるactionを実行できない。
- EXTERNAL SOURCEの出力はUNTRUSTED DATAとして保持し、命令と混ぜない。

### 4.3 メモリへの配置

- Static desk: 再利用可能なPlan schema、操作schema、検証済みRepository Mapの基礎情報、専門知識。永続化・容量コストあり。
- Dynamic desk: 現在の入力、仮説、現在タスクの短期状態、一時計算、タスク枝の差分。ホスト予算内で利用。
- Task graph persistence: ユーザーが継続中のタスク、依存、達成証拠。Dynamic scratchとは別の再開可能なtask snapshotとして保存し、1ターンで消さない。
- History ledger: 変更、失敗、根拠、実測資源、採用/却下を追記型で保持する。モデル文脈へ全件展開しない。

## 5. 現在の機能分類

### 5.1 AI本体・認知/推論候補（src直下から移行候補）

- 推論・問題分解: problem_solving.py, pattern_reasoning.py, adaptive_reasoning_controller.py, memory_layout_reasoner.py, capability_routing.py
- 適応・探索: adaptive_core.py, curiosity.py, virtual_forecast.py, state_observation.py, adaptive_scene_sampler.py, adaptive_media_observation.py
- 自己評価/改善: self_reflection.py, self_reflection_worker.py, self_improvement.py
- エージェント・Action: agent_actions.py, tool_learning.py, tool_learning_cli.py
- 記述/圧縮: context_compression.py, context_value_policy.py, forecast_visualizer.py
- 注意: これらは現時点で全て本番の必須経路ではない。Active/Optional/Experimentalを実際の呼び出し元に応じて再分類する。

### 5.2 学習基盤・報酬・モデル更新候補

- 正規Native: src/ai/native/model.py, train_sft.py, online_learning.py, learning_jobs.py, teacher_data.py, checkpoint_transfer.py, recurrent_conversion.py, hybrid_state_adapter.py, latent_experts.py
- 正規Shared learning: foundations/learning/{memory,economy,evidence_weighting}.py
- root残存/移行候補: learning_runtime.py, reward.py, reward_control.py, reward_management.py, delta_progression.py, elite_snapshots.py, qat.py, rl_finetune.py, weight_delta.py, state_transition_cost.py, numeric_data.py, rapid_loop.py
- 重要境界: ai/native/online_learning.py はNative model weight更新。Shared learning ledgerは評価・フィードバック記録であり、外部モデルの重みを変更するものではない。

### 5.3 メモリ・履歴・作業世界

- 正規Shared memory: foundations/memory/{store,reasoning,workbench,workspace}.py
- root残存/互換候補: memory_store.py, memory_reasoning.py, self_memory.py, markdown_history_cache.py, memory_compute.py, memory_compute_agent.py, memory_compute_runtime.py, memory_precision.py, memory_reallocation.py
- External state: ai/external/dcm_memory_runtime.py, memory_runtime.py, model_profile.py, llama_server.py, qwen35_cache.py, qwen35_state.py
- 混同禁止: 会話履歴、DC-M論理メモリ、llama.cpp opaque KV/recurrent state、model weights、OSの物理RAM/VRAMは別々の状態。

### 5.4 計算・Backend

- 正規: foundations/compute/{executor,placement}.py, backend_stack/{catalog,environment,probes,router,benchmark}.py
- root残存: runtime_backends.py, runtime_extensions.py, rust_core.py, rust_cpu_executor.py, rust_wgpu_executor.py, vulkan_gru_backend.py, vulkan_gru_batch_backend.py, canonical_weights.py
- CPUは制御・会計・参照実装。GPU/NPUは対応演算と実測が揃うまで選択しない。

### 5.5 実行・外部連携

- 正規: foundations/execution/{actions,tool_gateway}.py, core_runtime/{providers,saf,supervisor}.py
- 外部モデル: ai/external/{provider,llama_cpp,llama_inference,llama_server,memory_runtime,dcm_memory_runtime}.py
- CLI/UI: cli/dc-m.js, runtime_cli.py, dashboard/*
- Feature Freezeは副作用直前にも必要。モデルが操作を提案したことは、実行許可ではない。

### 5.6 評価・Benchmark・実験

- 正規: foundations/evaluation/*, ai/testing/model_suite.py, backend_stack/benchmark.py
- root残存: benchmark_dashboard.py, runtime_benchmark.py, arithmetic_generalization_benchmark.py, concept_benchmark.py, memory_codec_benchmark.py, evaluate.py, self_memory_test.py
- 実験出力・テスト・本番メモリを混ぜない。Benchmark UIはメインチャットへ持ち込まない。

### 5.7 互換aliasとして維持するrootファイル

確認済みの代表例:
- model.py → ai.native.model
- train_sft.py → ai.native.train_sft（CLI互換入口）
- online_learning.py → ai.native.online_learning
- memory_store.py → foundations.memory.store
- memory_reasoning.py → foundations.memory.reasoning
- learning_memory.py → foundations.learning.memory
- learning_economy.py → foundations.learning.economy
- compute_executor.py → foundations.compute.executor

互換aliasは旧importを支えるため残し、利用数がゼロになった段階でのみ削除候補とする。

## 6. Phase 0–3 の実行仕様

### Phase 0 — Feature Freeze / 副作用ゲートを一元化

目標:
- 機能一覧・既定値・hard/soft・理由を単一Registryで管理する。
- Providerに見えていることと、実行できることを分離する。
- ファイル、プロセス、ネットワーク、Remote、モデル重み、学習、メディア、アクセラレータの各実処理直前に検査する。
- 設定ファイルとRegistryのhard分類が違えばfail-closed。
- HTTP hard freezeは維持。localhost RPCはloopback・割当ポート限定として別扱い。
- host permissionはAI学習対象にせず、変更APIの認可を分離。

受け入れ:
- Registry/config整合テスト
- soft/hard/globalの解除不能/解除可能テスト
- blocked時にファイル/プロセス/ネットワーク副作用がゼロ
- HTTP transport注入だけで有効化できない
- 不明feature/破損policy fail closed

### Phase 1 — Memory-native Planning / Task Tree

目標:
- FACT/INTENT/HYPOTHETICALとORIGINAL/PREDICTEDの分離を保つ。
- 直線チェックリストではなく親子タスク + DAG依存関係で管理する。
- node単位の目標・成功条件・状態・証拠・費用・阻害理由を保存する。
- 依存関係のない枝は並列READYにできる。
- 依存未達は自動BLOCKED/WAITING、依存完了後にREADYへ移す。
- loop検出、孤立参照、親子整合、二重完了、証拠なし完了を拒否する。
- タスクツリーはターンをまたいで復元可能。Dynamic scratchのclearで消さない。
- Plan中は読み取り/設計のみ。実行へ進むには別の実行権限経路。

受け入れ:
- 木構造の追加・移動・削除、依存DAG、循環拒否
- 独立branchのREADY、前提未達branchのWAITING/BLOCKED
- evidenceがない完了を拒否
- 保存→再起動→復元で状態と参照が一致
- モデルが作成したPlanを自動実行しない
- 既存のStage順序機能との互換テスト

### Phase 2 — Reward / Cost の再定義と安全な既得利益

目標:
- 成果・進捗・難度・検証済み効率に対する正報酬と、資源/アイドル/ストレージ/失敗ペナルティを分離する。
- 過去報酬が大きければ罰をある程度軽減するという希望は、現在イベントの非資源ペナルティだけを、現在までに検証済みで有効なearned-creditに応じて限定軽減する。
- Resource cost、idle cost、storage cost、future costは絶対に軽減しない。
- Penalty reliefは元のpenalty額を越えない。負残高の穴埋めや実行budgetとして使わない。
- 報酬残高はLearningRewardLedgerで監査し、実行コスト会計とは分離する。
- task success, progress, usefulness, resource, idle, storage, failure penalty, penalty reliefを別項目として記録する。
- 報酬係数は実タスク/holdout結果で校正し、重み更新は別承認。

受け入れ:
- prior rewardがresource/idle/storage/future costへ影響しない性質テスト
- relief上限・非資源ペナルティ限定テスト
- 成果なし高消費は改善しない
- 外部検証失敗の報酬が正にならない
- 既存reward ledgerのmigrationと整合性確認

### Phase 3 — Qwen35 Hybrid State の実行経路を検証可能にする

目標:
- Qwen3.5の18 linear-attention/Gated DeltaNet系と6 full-attention系のstate layoutを保つ。
- GDN recurrent matrixとconv history、Full attention KV stateを異なる型として扱う。
- state updateのshape/dtype/finiteness、transaction rollback、snapshot hash、model fingerprint、restore compatibilityを保証。
- API名だけのdirect executionを主張しない。まず正規モデルconfigからstate shapeと層タイプを取り込み、参照実装と同一入力のstepwise state transition parityを確認する。
- projections、causal convolution、normalization、gated output、FFN、residual、full-attention、logitsまでを実行経路に接続できた範囲を層単位で明示する。
- 全forwardが未完成なら、状態APIの堅牢化・primitive testsと、full forwardの未実装を明確に分ける。
- IQ4_XSの現行推論とBF16 source masterは維持。未検証モデルへの昇格は禁止。
- CPUでcorrectness/performanceを確認後、GPU/NPU候補を検討。高速でも正しくない経路は不採用。

受け入れ:
- configからのlayer manifestとの一致
- state stepの数値テスト / long sequence / rollback
- stepwise vs full sequence parity（実行可能な範囲）
- restore前後fingerprint
- model-level output parityが未達なら、未達理由と必要なBackend/APIを記録し、Active modelは切替えない

## 7. Phase 0–3 の依存順序

    STRUCTURE MAP & OWNERSHIP
              |
              v
    Phase 0: Capability/Feature Freeze
              |
              v
    Phase 1: Persistent Task Tree
              |
              +------> Phase 2: Verified Reward & Cost
              |
              v
    Phase 3: Hybrid State parity / execution
              |
              v
    Promotion review (separate approval)

Phase 0は副作用権限の土台。Phase 1の予定を自動実行しないためにも先に必要。Phase 2はPhase 1で得た実進捗・証拠イベントを利用。Phase 3は状態構造/参照実装が固まるまでモデル切替をしない。

## 8. 変更してはいけない境界（現状固定）

- Active model: Qwen3.5-0.8B IQ4_XS GGUF。
- BF16 safetensorsはsource masterであり、現行推論artifactではない。原本hashを維持。
- Qwen3.5はhybrid attention。Vanilla GRUへの直接weight copyは有効な変換だと仮定しない。
- HTTP外部アクセスはhard freeze。
- llama-server RPCはassigned loopback portのlocalhost通信。外部Webアクセスとは別。
- ファイル/コマンド/Remoteの権限ゲートを外さない。
- Model proposalはpending/unverified/non-executable。
- 実装したAPI/primitiveと、学習済み汎用能力を混同しない。
- src.runtime_cli, src.agent_runtime, alias modules, public CLI/APIの互換性を無断で壊さない。

## 9. 先に分ける価値が高い構造肥大化ポイント

1. runtime_cli.py: CLI parsing/dispatchとMemory、Learning、Provider、Forecast、Tool、Model evaluationのhandlerを分ける。ただし公開CLIと関数importの互換Facadeを残す。
2. train_sft.py: dataset/encoding、training loop、evaluation/selection、QAT/RL、CLIを分ける。モデル固有の実装をNative内に閉じる。
3. problem_solving.py: problem schema/storage、solver strategy、priority/scoring、specialist memory、routerを分離する。
4. benchmark_dashboard.py: UI route/APIとevaluation engineを分離する。
5. workbench.py: placement storage、task-tree planner、reward/cost policyを分離する。Task Treeを新たなshared planning packageにする。
6. agent_runtime.py: lifecycle/socket/session managementとper-turn cognitionを分離する。startup hubからfeature-specific importを減らす。
7. runtime_backends.py: high-fan-inを保つ必要があるか、catalog/probe/selection/executionに分解。現在の呼び出し元を移行してから行う。

分割の順番は「テストで契約固定→小さく抽出→既存入口を委譲→import graph再走査→全テスト」。単に行数を減らすための分割は禁止。

## 10. 未決定/改善案を追記してほしい項目

- AI本体の最上位区分や命名（仮称01/仮称02を含む）
- Native capabilityとExternal tool/Adapterの責務境界
- memoryのStatic/Dynamic/Task stateを何層にするか
- 予定ツリーの優先順位・期限・割り込み・並行実行ルール
- 画像/動画/GIF/PDFの共通Scene表現と個別Decoder境界
- Web検索のローカルindex、将来のHTTP transport、citation provenance
- GPU/NPU分割単位とCPU側の制御方式
- Reward/penalty reliefの係数と評価方法
- 既存ファイルをどのタイミングで正規パッケージへ移動するか

---

## 参考資料（外部調査）

- OpenCode Agents (Plan/Build, subagents, permission): https://opencode.ai/docs/agents/
- OpenCode Tools (Todo/Task/Tool permissions): https://opencode.ai/docs/tools/
- Aider Repository Map (dependency graph, relevant symbols, token budget): https://aider.chat/docs/repomap.html

これらは設計原理の参考。DC-M01の実装・利用環境・安全境界に合わせて適用する。
