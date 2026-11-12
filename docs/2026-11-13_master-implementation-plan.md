# DC-M 全体実装計画・統合予定表 (2026-11-13)

## 0. この文書の役割と優先順位

本書をDC-Mプロジェクト全体の**唯一の実装順序・完了判定の正本**とする。個別研究・実装トラックの詳細は既存文書に残すが、各文書に書かれたP0/P1等の番号はそのトラック内の順序であり、プロジェクト全体の優先度を上書きしない。

資料の役割は次の通り。

1. `docs/core_design_philosophy.md` / `docs/TERMINAL_GOALS_memory-world-checklist-hyai.md`: 意図・設計思想・終盤目標・仮説。
2. **本書**: 現在の実装順、依存関係、採否、完了ゲート。
3. `docs/2026-11-13_design-implementation-reconciliation.md`: 実装と設計の乖離監査。
4. `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`: Native GRU・視覚モデルの詳細設計。
5. `docs/2026-11-13_effective-neuron-system-plan.md` / `docs/2026-11-13_effective-neuron-research-plan.md`: Effective Neuron研究・実装詳細。
6. `docs/2026-11-09_memory-first-implementation-roadmap.md`: メモリ・デバイス常駐・演算経路の実装履歴と測定。
7. `docs/ACTIVE_PATH.md`: 現在の実行入口とActive/Experimental境界。

古い予定表は設計意図・過去の判断・実験記録として保存する。優先順が本書と異なる場合は本書を優先し、古い文書に「履歴/トラック固有」と明記する。過去の記述を一括削除しない。

## 1. 固定するアーキテクチャ判断

### 1.1 Native model

- 正式なモデル/設計思想名は **DC-M**。`TinyCharGRU` は現在の開発実装・checkpoint lineage名。
- Nativeの主モデルは**一つの共有GRU**。テキスト・コード・視覚パッチは入力アダプターから同じGRUへ入る。出力ヘッドはタスク別でもよいが、第2のGRUや別の常駐言語モデルを主線として増やさない。
- `ByteTokenizer` は多言語・コードを扱う表現経路であり、コード理解能力の証明ではない。
- Qwen3.5/llama.cpp/SmolLM2は外部推論・教師・比較・データ取得の任意経路。Qwenの内部forward/KV/GDNをNative DC-Mへ変換することを必須条件にしない。現在のサービス設定で`qwen35-memory`が選択されている事実と、Nativeの最終アーキテクチャを混同しない。

### 1.2 Memory / Effective Neuron

- `MemoryWorkbench`は型付きFACT/INTENT/HYPOTHETICAL、evidence、reference、予算、proposalを保持するメモリ基盤。
- `TaskTree`をworkflow lifecycleの正本とする。`MemoryReasoningCore`はWorkbench TASK/stage/checklistの重複生成・更新を廃止し、TaskTreeだけを更新する。WorkbenchにはFACT/INTENT/evidence/proposalを残す。Workbenchのmodel contextにはTaskTreeから派生した小さなread-only workflow summaryだけを渡す。
- `EffectiveNeuronRuntime`はSoA/CSR上の状態グラフを処理するCPU参照実行器。現段階ではNative GRU hidden state・モデル自身の認知・自律的なメモリ操作と同一ではない。
- 論理IDと物理配置を分離する。既存の`ResidentMemoryStore` / `TieredCognitiveMemory` / `ComputePlacementPlanner`を先に再利用し、同じ役割の独自buffer managerを増やさない。
- メモリ上に置くこと自体は演算を発生させない。実行器・データ移動・同期・帯域・局所性を別々に計測する。

### 1.3 Specialization / backends

- `LatentExpertPool` / MoEは必須構造にしない。既存実装を削除せず、Dense / Effective Neuron / MoE / 併用の比較対象として保持する。
- CPUを常に正解の基準実装とする。GPU/NPUは実カーネル・転送・同期込みのend-to-end優位を確認できた場合だけ採用。
- PIM/CAM/専用neuromorphicは実機または再現可能なsimulatorがあるまで研究候補。現行Termuxで動く前提を置かない。
- sandbox profileの要求値保存と、OSが強制する隔離・CPU/RAM/ストレージquotaは別物。PRootや設定ファイルをセキュリティ境界と表現しない。

## 2. 計画を整理した際の置換・保留判断

| 旧案・重複 | 統合判断 | 理由 |
|---|---|---|
| Qwen/SmolLM2をNative主モデルへ変換する優先順 | 外部teacher/referenceへ降格 | Nativeの単一共有GRU方針と衝突し、Qwen内部stateの所有権も外部runner側にある |
| Qwen vision encoder → SceneGraphをNativeの主視覚経路にする案 | Nativeではvisual patch → 同じGRU → structured targetを採用。外部encoderは教師/比較のみ | 別モデル依存を増やさず、目標の同一GRUを維持 |
| 画像をRGB再構成するだけの学習を最終目標にする案 | RGB再構成は補助課題。主教師はcontour/region/layer/palette/relationship | アーティストの作画構造を学習対象にするGRU計画と整合 |
| MoEを必須化または早期削除 | optional baselineとして維持 | 専門家パラメータと動的ニューロン状態は異なる機能 |
| TaskTreeとWorkbenchの両方でtask lifecycleを管理 | TaskTreeを唯一のlifecycle正本、Workbenchをmemory/evidence/proposalへ | MemoryReasoningCoreでの重複task生成・更新は除去済み。Workbench汎用task APIとlegacy ID aliasは互換用に残す |
| Effective Neuron専用の新しいdevice buffer managerを作る | 既存ResidentMemoryStoreを調査・再利用し、足りないledgerだけを追加 | 既存のlogical ID/backend handle所有権を再利用し重複実装を避ける |
| SFTを今すぐ全面streaming化 | dataset規模が増えるまでは既存経路を維持。大規模JSONL投入前にbounded streaming化 | 現在の`data/*.jsonl`は各数KB程度で、全面変更の費用が現時点の効果を上回る。学習履歴等の大規模化時に再評価 |
| PIM/NPUを先に主経路へ | CPU reference・placement contract・実機probeの後段 | 現在の実行環境でNPU dispatchやPIM実機を検証できない |

## 3. 全体実装順序

### P0 — 正本・共通認知/操作基盤を固定する

**目的:** モデルを強化する前に、観測・状態・計画・操作・検証・履歴を一貫して追跡できるようにする。

実装項目:

1. 本書と`ACTIVE_PATH.md`を唯一の優先順入口にする。旧ロードマップの衝突箇所を履歴化。
2. `TaskTree`をworkflow lifecycle正本とし、`MemoryReasoningCore`のWorkbench task/checklist重複を除去済み。WorkbenchのFACT/INTENT/evidence/proposalsは維持。
3. モデル/ホスト間のtyped action contractを固定する。tool name、typed arguments、read/write scope、approval、result/evidence、refusalを区別。
4. Native GRUのAction Decoderは、まずread-only/低リスクな操作のstructured proposalから接続。ホスト側validator/allowlist/approvalを迂回させない。
5. 実行前request・実行結果・検証結果・resource costを再現可能なtraceとして保存し、trace→training sample変換とholdout evaluationを整備。
6. web accessは既存の狭いread-only検索境界を維持。任意HTTP・リンク先巡回・JS実行・フォーム操作は独立した安全審査なしに開けない。

現状: typed memory / safe calculator / host tool gateway / readonly web search、`SafeAgentActionGateway`のstrict JSON Schema proposal parser/validator/audit ID、および`VerifiedToolTraceStore`のappend-only trace/verified-only JSONL exportは存在する。Trace storeはまだmodel/provider execution loopへ自動接続されていない。2026-11-13に`MemoryReasoningCore`の二重lifecycleを解消し、TaskTreeを唯一のworkflow正本へ変更した。Native model自身のtool selectionは未接続。trace学習データの品質・holdout評価は未完了。

完了条件: task lifecycleが一つの正本から再構築でき、action proposalがschema検証され、拒否・承認・実行・検証の全経路がtraceで追跡できる。モデルが未検証結果を事実として記録できない。

### P1 — Native language/code learningを再現可能にする

**目的:** 小さなGRUを、まず言語・コードの構造を学習・評価できる状態へ進める。

実装項目:

1. ByteTokenizerを標準候補にし、character checkpointとの互換を保つ。
2. SFTデータにsource/license/hash/version/split/task-familyを記録。
3. verified tool tracesと小さな合成課題を、通常の文章SFTと分けたtask familyとして統合。
4. Python syntax/API/control-flow/debuggingの実行可能課題、compile/test結果を含む評価セットを作る。
5. train/valid/test leakage、seed再現性、checkpoint lineage、loss/accuracy/exact matchを記録。
6. 大規模データ取得へ移る段階で、`IterableDataset`等によるbounded streaming・bounded shuffle・streaming fingerprint/evalへ移行。小規模dataに先行して複雑なstreamingを導入しない。

現状: ByteTokenizer、SFT pipeline、checkpoint save/loadは存在。コード能力の一般化は未証明。現在のdatasetは小規模で、全件list読み込みを直ちに全面置換する必要性は低い。

完了条件: 未見のコード課題で構文・API・制御フロー・修正能力がベースラインを上回り、テスト結果で検証される。単なるByteTokenizer導入を理解達成と扱わない。

### P2 — Visual structured learningを同じGRUへ接続する

**目的:** 画像を文章に置換するだけでなく、contour / region / layer / palette / spatial relationを同一GRUで予測できるようにする。

実装項目:

1. SceneGraph schema v2: LAYER / PALETTE / CONTOUR / REGIONと参照整合性、z-order、visibility、opacityを保持。
2. 決定的SVG rendererと旧schema v1 reader。
3. 固定seedのsynthetic scene generator、正確なregion/contour/layer/palette labels、dataset fingerprint。
4. RGB rasterizerとcompact structured target encoder。
5. `TinyCharGRU.forward_image_tokens`: visual patch adapter → **同じGRU** → 共有text vocabulary head。
6. visual structure training stepを既存GRUへ接続し、structured target lossで勾配がGRUと共有output headへ戻ることを検証。
7. train/validのseed分離、scene complexity別評価、image→structure→rendererのcycle consistencyを測る。
8. 後段でflat/line/shadow/highlight、複数物体、遮蔽、隣接/包含、自然な輪郭へ拡張。

現状: 2026-11-13に1〜6の実装経路とunit smoke testsを追加。12 train / 4 validationの別seedによる3 epoch micro-smokeでvalidation lossは5.5602→4.7147へ低下した（`reports/visual_structured_smoke_20261113.json`）。これは小さな合成分布上の学習経路確認であり、広いholdout品質・再描画評価は未完了。旧TinyCharGRU checkpointは上書きしない。

完了条件: 未見seedの画像から領域/輪郭/レイヤーを一定品質で予測し、再描画の構造一致を評価できる。単発のgradient smoke testを視覚理解達成としない。

### P3 — Effective NeuronをNative modelの状態経路へ統合する

**目的:** 独立CPUプロトタイプを、モデルが読み書きできる検証可能なメモリ状態へ進める。

実装項目:

1. CPU SoA/CSR referenceとDense parityを維持。
2. topology fingerprint付きsnapshotとfull-model manifestを区別。GRU weights / tokenizer / optimizer / Workbench / TaskTree / Effective Neuron stateの復元順序を定義。
3. Native GRU hidden stateとlogical neuron stateを混同せず、adapter/typed memory operationで明示的に接続。
4. model-generated memory proposalはread-onlyから開始し、host validation後にactivate/suppress/connect/reweightを実行。
5. memory read/write前後のversion、evidence、budget、rollbackを追跡。
6. promptへ記憶を文字列挿入する経路とnative-state memory経路を同一taskで比較。

現状: CPU reference・event/dense/auto・snapshot persistenceは存在するが、GRU hidden state/自律memory action loopへの接続は未実装。

完了条件: 同一入力・同一seedでdense baselineと比較でき、記憶の更新・復元・rollback・再開が再現可能。品質を維持しながら状態参照やデータ移動の実測削減を示す。

### P4 — Dynamic activation / topology learning / MoE ablation

**目的:** 活性率・接続・専門性を動的に制御し、必要な計算だけを選ぶ。

実装項目:

1. quality-aware threshold calibration。層/チャネル/タスクごとの閾値を評価。
2. structured sparsity / RigL系を小規模hidden graphで検証し、dense referenceとの品質差を測る。
3. MoEはoptional expert parameter bankとして保持。routing load balance・expert specialization・capacity・latencyを測る。
4. Dense / Effective Neuron / MoE / MoE+Effective Neuronを同一seed・データ・compute budgetで比較。
5. event schedulerとdense fallbackのcutoverを端末・graph規模別に測定し、固定の普遍閾値を主張しない。

現状: `LatentExpertPool`はNative GRUへ接続されるが実験的。Effective Neuronの動的topology学習は未実装。

完了条件: task quality・active density・edge visits・wall p50/p95・CPU time・memory traffic・energy/thermalを揃えた比較結果がある。

### P5 — Placement / backend execution / real isolation

**目的:** 論理メモリと実際のCPU/GPU/NPU bufferを結び、実測に基づいて最適な実行器を選ぶ。

実装項目:

1. `ResidentMemoryStore` / `TieredCognitiveMemory` / `ComputePlacementPlanner`の責務を固定し、必要なgeneration/version/dirty-range/transfer ledgerだけを追加。
2. canonical ownerとdevice mirrorを区別し、実際のupload/download/sync完了後にだけmirror versionを更新。
3. GPUはpersistent/tiled recurrent kernel、structured block sparseを候補にする。llvmpipeはGPU性能根拠にしない。
4. NPUはAndroid app/native boundaryでQAIRT/HTP等の実API・shared buffer・permissionを検証。NNAPI reference CPUをNPU実行と呼ばない。
5. backendごとにstartup / compute / transfer / sync / end-to-end / CPU time / memory / power / thermalを測る。
6. sandboxはPRootやprofile値ではなく、Android isolatedProcess/別UIDまたは外部rootless container等のOS-enforced boundaryで設計。resource limitsとbroker allowlistを実測する。

現状: CPU reference、Vulkan/llvmpipe probe、OpenCL probe、resident buffer API、batch/fused primitivesは一部実装。物理NPU dispatch・OS-enforced sandboxは未完了。

完了条件: 実backend dispatchが確認され、transfer/sync込みのend-to-endでCPU baselineに対する優位または必要性がある。隔離境界の外から越えられないことをテストする。

### P6 — Integrated evaluation / release gate

- 全task familyの固定holdout・regression suiteを用意。
- model checkpoint / tokenizer / dataset / tool traces / memory snapshots / config / code revisionのlineageを記録。
- quality・latency・resource・securityを別指標として評価。
- active pathとexperimental pathを区分し、未検証を実装済みと表現しない。
- 旧checkpoint/provider/scene schemaからのmigrationとrollbackを検証。

## 4. 依存関係

```text
P0 Common cognition / tools / traces
 ├── P1 Native language & code learning
 └── P2 Visual structured learning
       └── P3 Effective Neuron ↔ Native state bridge
             ├── P4 Dynamic activation / MoE ablation
             └── P5 Physical placement / backend / isolation
                   └── P6 Integrated evaluation / release
```

P2のSceneGraph・synthetic curriculumはP0の全項目完了を待たずに並行開発できる。一方、モデル自律tool executionやmemory mutationはP0のtyped contract・approval・traceが整うまで有効化しない。

## 5. 現時点の進捗と今回の差分 (2026-11-13)

### 完了/検証済みの足場

- Native single-GRU方針、ByteTokenizer、SFT、既存checkpoint lineage。
- SceneGraph schema v2、旧v1読み込み、layer/palette/contour/region validation、決定的SVG出力。
- seed固定synthetic scene generator、atomic JSONL writer、SHA-256 fingerprint。
- RGB rasterizer、contour/region/hierarchy/layer/palette structured target encoder。
- `forward_image_tokens`が既存の同一GRUと共有text output headを使う経路、およびvisual batch training step。
- visual training smokeでGRUとshared output headの双方に勾配更新が起きることを確認。さらに12/4件・別seedの3 epoch micro-runでvalidation loss低下を確認（品質一般化の証明ではない）。
- Effective Neuron CPU reference / state snapshot / topology validation。
- `VerifiedToolTraceStore` validates typed proposal, host decision, explicit verification and resource metrics; only accepted+executed+PASS+evidence traces become JSONL training samples. No live action trace is being collected yet.
- TaskTree is now the sole MemoryReasoningCore workflow lifecycle. Workbench remains typed memory/evidence/proposal storage; its workflow summary and completion drive are derived read-only from TaskTree. `workbench_task_id` is retained as a deprecated alias to the TaskTree root for caller compatibility.

### 未完了・未検証

- Native Action Decoderのmodel-owned tool selection、traceからの学習、holdout evaluation。
- visual structured learningのmeaningful-scale training、広い未見seed評価、image→structure→render cycle consistency。3 epoch micro-smokeは実施済み。
- Effective NeuronとNative GRU hidden stateの接続、full checkpoint manifest。
- Placement ledger、実GPU/NPU dispatch、OS-enforced sandbox。
- MoE対Effective Neuronの同条件ablation。

### 変更ファイル (今回)

- `src/foundations/graphics/scene_graph.py`
- `src/foundations/graphics/synthetic_dataset.py`
- `src/ai/native/model.py`
- `src/ai/native/visual_training.py`
- `src/foundations/memory/reasoning.py`
- `src/foundations/memory/workbench.py`
- `src/ai/external/dcm_memory_runtime.py`
- `src/foundations/execution/actions.py`
- `src/foundations/execution/trace_store.py`
- `tests/test_scene_graph.py`
- `tests/test_synthetic_scene_dataset.py`
- `tests/test_native_visual_training.py`
- `tests/test_memory_reasoning.py`
- `tests/test_qwen35_memory_runtime.py`
- `tests/test_agent_actions.py`
- `tests/test_execution_trace_store.py`
- `docs/ACTIVE_PATH.md` と各track/master計画・監査文書
- `reports/visual_structured_smoke_20261113.json`

変更前のソース・文書・テストは`backups/20261113-pre-schedule-consolidation/project-source-before.tar.gz`へ保存済み。

## 6. 次に実装する順

1. P0: 既存`SafeAgentActionGateway`のJSON Schema proposal contractへ将来のNative Action Decoderを接続し、host validation・approval・traceを通す。モデル自身に実行権限を与えない。
2. P0/P1: verified tool tracesのtask family・holdout evaluatorを作り、既存SFTへ統合。
3. P1: Python/code task familyを追加し、ByteTokenizerでの学習・評価を行う。
4. P2: visual structured taskを複数epoch学習し、未見seedとcycle consistencyで評価。
5. P3: Effective Neuron typed memory adapterとfull checkpoint manifest。
6. P5: 既存ResidentMemoryStoreを使ったplacement ledgerと実backend dispatch。

各段階でテスト・既存provider・checkpoint互換を検証してから次へ進む。GPU/NPU/PIM・自律実行・自己改変は、実行環境と安全ゲートが満たされるまで設定だけで有効化しない。
