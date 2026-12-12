# DC-M 全体実装計画・統合予定表 (2026-11-13)

## 0. この文書の役割と優先順位

本書をDC-Mプロジェクト全体の**唯一の実装順序・完了判定の正本**とする。個別研究・実装トラックの詳細は既存文書に残すが、各文書に書かれたP0/P1等の番号はそのトラック内の順序であり、プロジェクト全体の優先度を上書きしない。

資料の役割は次の通り。

1. `docs/core_design_philosophy.md` / `docs/TERMINAL_GOALS_memory-world-checklist-hyai.md`: 意図・設計思想・終盤目標・仮説の正本。
2. **本書**: 全体の実装順、依存関係、採否、完了ゲート、永続化・成果物所有権の正本。
3. `docs/ACTIVE_PATH.md`: 現在の実行入口・設定・Active/Experimental境界の運用インベントリ。全体計画の優先順は決めない。
4. `docs/EXECUTION_QUEUE.md`: 短期の作業キューと時点付き作業記録。古いキュー項目は現行順序の根拠にしない。
5. `docs/2026-11-13_design-implementation-reconciliation.md` / `docs/2026-11-15_training-pipeline-audit.md` / `docs/2026-11-15_p1-p6-training-research-and-p0-plan.md`: 時点付きの乖離・学習経路監査。後続の更新節と本書で現在状態を補う。
6. `docs/2026-12-09_hmdlm-integration.md`: HMDLMの階層ラベル・masked diffusion・二段階reverse denoisingの現行正本。旧NCM文書は履歴。
7. `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`: Native共有GRU・視覚モデルの詳細設計。
8. `docs/2026-11-13_effective-neuron-system-plan.md` / `docs/2026-11-13_effective-neuron-research-plan.md`: Effective Neuron研究・実装詳細。
9. `docs/2026-11-09_memory-first-implementation-roadmap.md`: メモリ・デバイス常駐・演算経路の実装履歴と測定。
10. `learning/README.md`: 学習データ・チェックポイント・候補・診断の保存先と資格境界。
11. `docs/2026-11-28_resource-budget-autonomy-track.md`: ResourceBudgetVector、model-facing ResourceState、自律的負荷調整、progressive occupancy cost、StarPU/DARTS・Burn・QATの統合詳細。
12. `docs/2026-11-28_embedding-representation-and-cuvs-track.md`: CCE / FBTT-Embeddingの第一候補探査、cuVS独立高優先度のベクトル互換レイヤー（RobustiQ/VBLQを含む）、次元拡張時の能力保持・低次元初期学習の研究詳細。
13. `docs/2026-11-28_crosscutting-replacement-audit.md`: GitHub mainの実装経路・既存機構・置換候補・モデル向けfeature・事前計算・互換性区分をまとめた横断コード監査。計画の詳細資料であり、P5→v1.0→P6 gateを変更しない。
14. `docs/2026-11-28_research-sources-index.md`: 現行実装・候補runtime・研究予定で参照した論文、公式docs、upstream codeのsource index。ライセンス・対象platform・証拠限界を個別に確認する。
15. `docs/2026-11-29_integrated-runtime-reasoning-architecture.md`: Burn × StarPU/DARTS × Effective Neuron、H-Net × Mamba-3 × HMDLM、LRT/DiffuPlan/CID、labelled snapshot retrieval、計算/コード委託の横断統合設計。既存phase gateと責務所有権は変更しない。
16. `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`: H-Netの構造的chunkingと生成経路の履歴設計。HMDLMとの現行接続条件はHMDLM統合計画を優先。
17. `docs/2026-11-29_burn-first-native-execution-plan.md`: StarPU比較を前提にせず、Burn CPU基盤→Native演算→共有GRU→device backendを段階構築する先行実行計画。
18. `docs/2026-12-02_unified-learning-and-runtime-roadmap.md`: BSQ/LGQ/LFQ research history, model-controlled r policy, HMDLM hierarchy, terminal prediction reuse, Fast BLT/BLT-S k=16, GraphPlan + LLMCompiler + P-ReAct, write barrier and candidate learning-source registry. This is the current integrated route detail; current decisions are mirrored in this master plan.
19. `docs/2026-12-08_knowledge-boundary-and-calibration-plan.md`: CRaFT / DTA / CaRL / KARL research candidates, K/E/C boundary separation, calibration and selective-decision design.
20. `docs/2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md`: adaptive reasoning budgets, Decision/Output separation, Plen plan-first pause/resume, Neuralese translation, isolated evaluator, approval-gated sandbox, credential aliases and AVA reward validation.

古い予定表・監査スナップショットは、固有の根拠・判断履歴を持つ場合は削除せず「履歴/置換済み」と明示する。現行の判断は正本から参照し、古い内容が実行順や現在状態を上書きしないようにする。

## 0.1 2026-12-09 hierarchy-generation replacement decision

**Current authority:** P1-HMDLM replaces the former P1-NCM Residual-VQ codec/generator path and the HDLM / HC-DLM / H-CDLM architecture sweep. Do not implement those former mechanisms or compose them with HMDLM. The sole active hierarchical masked-diffusion plan is `docs/2026-12-09_hmdlm-integration.md`.

H-Net remains an independent optional structural chunking track; it is not the HMDLM hierarchy. GraphPlan remains the hard dependency/execution-state owner. Older NCM/HDLM sections and dated audit notes below are historical decision records and are superseded wherever they conflict with this section, P1-HMDLM or the HMDLM integration document.

The existing `NCMInferencePath` was only a deterministic prompt-refinement heuristic. It has been renamed to `IterativeRefinementPlanner`; this separate refinement utility is not the learned architecture being replaced and is not an HMDLM implementation.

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
- CPUを常に正解の基準実装とする。GPU/NPU実装は能力・数値parity・転送/同期を検証したworker capabilityとして登録し、CPU/GPU/NPUを同時利用できる実行資源群として扱う。モデル向けの単一backend選択を基本制御にしない。
- PIM/CAM/専用neuromorphicは実機または再現可能なsimulatorがあるまで研究候補。現行Termuxで動く前提を置かない。
- sandbox profileの要求値保存と、OSが強制する隔離・CPU/RAM/ストレージquotaは別物。PRootや設定ファイルをセキュリティ境界と表現しない。

### 1.4 Resource-driven runtime policy

- 通常の保守・整理・再配置・キャッシュ圧縮・学習キュー制御は、経過時間ではなく実測された占有量、増分データ量、待ち行列、RAM/ストレージ余裕、CPU/GPU/NPU負荷、I/O圧迫、温度/電力余裕、品質劣化を主な判断材料にする。
- 時刻・経過時間は履歴順、計測値、外部期限、明示的に設定されたTTL、最小再試行間隔、ハング検出、ホストが強制する上限など、意味上必要な箇所に限定する。時間だけを理由に価値ある記憶を失効・削除・昇格させない。
- 負荷の高いときは保守処理を延期または小分けにし、メモリ/ストレージの危機時だけCPU負荷を考慮した小さな緊急整理を許す。未知の計測値は0扱いせず`unavailable`として扱う。
- 自動整理は可逆な圧縮/アーカイブを優先し、不可逆削除は別の明示的ポリシーと検証を必要とする。
- 閾値は端末/実行経路/実測履歴に応じて調整可能にし、固定値は安全上限・初期fallbackとしてのみ使う。
- 計算資源はCPU/GPU/NPU・各memory・transfer/I/O等のResourceBudgetVectorとして独立管理し、soft budget / hard ceiling / burst reserve / actual usage / headroom / confidenceを分ける。system-wide pressureとmodel-attributable occupancyを混同しない。
- Hostはhard ceiling・権限・実在能力・thermal safetyを強制する。モデルは提示されたsoft budget内で処理分割・並列度・精度・cache/prefetch・常駐・延期/停止を自律的に調整する。単一backendを選ぶ判断をモデル向け契約の必須項目にしない。
- 継続占有コストは帰属可能な使用量×継続時間とscarcity/contentionを基礎に緩やかに増やし、利用低下時は回復させる。長時間という理由だけで罰せず、欠測/外部processの使用量をモデル自身の占有として課金しない。詳細はResource Budget Autonomy trackを正本とする。

### 1.5 Internal representation / output projection

- DC-Mの共有基盤は、内部状態と外部表示を分離する。事実・意図・仮説・観測・予測・検証・証拠・依存関係・状態遷移は、型付きcanonical stateと参照関係として保持する。
- H-Netは可変解像度の系列表現・階層圧縮の参考とする。細部→局所チャンク→意味/作業フレーム→全体状態の抽象度を扱うが、H-Netのtoken/byte chunkingをTaskTree・証拠グラフ・ツール権限へそのまま適用しない。
- Markdown / JSON / tool-call schema / CLI / dashboardはcanonical stateから生成するprojectionとする。projectionや要約は元情報を上書きせず、source / evidence / uncertainty / verification / versionを追跡可能にする。
- 画像・音声・幾何等のpayloadは各modality adapterで保持し、すべてをtext/byte列へ変換することを目的化しない。Native H-Netの潜在系列圧縮と、外部provider向けのprompt/context圧縮は別レイヤーとする。
- Tool permission、host approval、quota、TaskTreeの状態遷移、integrity、restore/rollbackは明示的なhost contractとして残す。学習済みの抽象表現・表示層で安全境界を代替しない。
- MemoryWorkbench / TaskTree / model-contract等の既存typed stateを再利用し、同じ状態を持つ並行の第二メモリ/第二workflowを増やさない。

### 1.6 Learning Signal IR / reward-control semantics

- 報酬・罰・進捗・効率・資源コストを単一の累積スカラーへ早期統合せず、typed Learning Signal IRとして記録し、目的別consumerで適用する。
- Signal種別はユーザー指定の7区分を保持する: PENALTY（検証済み純粋失敗/非想定動作）、PENALTY_AMPLIFIER（同一原因の反復失敗）、REWARD_DECAY（効率/負荷/占有率に応じた局所的な報酬・保持優先度の減衰）、NEUTRAL_DEMO（明示的なデモ/教師学習区間のみ無報酬・無罰）、PENALTY_DECAY（理想動作の反復による局所的な罰の影響軽減）、REWARD_AMPLIFIER（基準を超える検証済み効率改善）、REWARD（純粋成功/重要節目/大規模作業完了）。
- すべてのsignalにsource/evaluator、verification/evidence、task-family/task-id/error-signature、target、strength、floor/cap、lifecycle/decay、recovery/reset条件、適用先を持たせる。記録された評価事実と、consumerへ適用した制御量を区別する。
- 不明・未検証・計測不能は中立とし、失敗として罰しない。同一原因の連続失敗のみを罰増強し、新しい仮説や異なる探索失敗を同一エラーにまとめない。
- 罰減衰はscope-localに適用し、記録を消さず将来の影響だけを弱める。報酬減衰/占有コストは該当する効率・保持・追加処理に限定し、正確性/成功の価値を消さない。各制御にfloor/capと回復条件を設け、実行不能化を防ぐ。
- 経過時間だけで罰を増やさない。長時間でも実行中・進捗中の作業は継続可能にする。アイドル/停滞は資源消費と観測可能な進捗・状態変化を組み合わせて判定する。明示的deadlineやhost timeoutは別のhard limit。
- 通常の継続的resource occupancyは検証済み失敗ではない。帰属可能な占有costはREWARD_DECAY/resource-cost consumerへscope-localに接続し、PENALTYはOOM・timeout・実際のquota violation等の検証済み失敗に限定する。quality correctness rewardを資源costで上書きしない。
- 報酬履歴で将来の資源費用を値引きしない。success/milestone reward、progress shaping、efficiency bonus、resource/occupancy cost、policy penaltyを別軸で保持する。
- Evaluatorとhard limitはhost-ownedとし、モデル自己申告で正解/成功を発行したり、評価器・上限を書き換えたりできない。既存reward ledger/WorkspaceEconomics等をこの契約に対応付け、二重台帳を作らない。

## 2. 計画を整理した際の置換・保留判断

| 旧案・重複 | 統合判断 | 理由 |
|---|---|---|
| Qwen/SmolLM2をNative主モデルへ変換する優先順 | 外部teacher/referenceへ降格 | Nativeの単一共有GRU方針と衝突し、Qwen内部stateの所有権も外部runner側にある |
| Qwen vision encoder → SceneGraphをNativeの主視覚経路にする案 | Nativeではvisual patch → 同じGRU → structured targetを採用。外部encoderは教師/比較のみ | 別モデル依存を増やさず、目標の同一GRUを維持 |
| 画像をRGB再構成するだけの学習を最終目標にする案 | RGB再構成は補助課題。主教師はcontour/region/layer/palette/relationship | アーティストの作画構造を学習対象にするGRU計画と整合 |
| MoEを必須化または早期削除 | optional baselineとして維持 | 専門家パラメータと動的ニューロン状態は異なる機能 |
| `docs/architecture_plan.md` / `docs/implementation_status_2026-10-29.md` / `docs/agent_training_plan_2026-10-30.md` の初期アーキテクチャ・status | historical snapshotとして保持し、current authorityから除外 | 数値checkpoint・CLI・初期Phase順は現在のNative/Memory/Provider設計と一致しない。固有の測定・判断履歴は残す |
| `docs/elite_rl_design.md` / `docs/qat_context_memory_design_2026-10-29.md` / `docs/reward_learning_research_2026-10-29.md` | dated research/design referenceとして保持 | 現行の報酬signal契約・学習経路・QAT有効条件は本書と現行source/configで再確認する |
| TaskTreeとWorkbenchの両方でtask lifecycleを管理 | TaskTreeを唯一のlifecycle正本、Workbenchをmemory/evidence/proposalへ | MemoryReasoningCoreでの重複task生成・更新は除去済み。Workbench汎用task APIとlegacy ID aliasは互換用に残す |
| Effective Neuron専用の新しいdevice buffer managerを作る | 既存ResidentMemoryStoreを調査・再利用し、足りないledgerだけを追加 | 既存のlogical ID/backend handle所有権を再利用し重複実装を避ける |
| SFTを今すぐ全面streaming化 | dataset規模が増えるまでは既存経路を維持。大規模JSONL投入前にbounded streaming化 | 現在の`data/*.jsonl`は各数KB程度で、全面変更の費用が現時点の効果を上回る。学習履歴等の大規模化時に再評価 |
| PIM/NPUを先に主経路へ | CPU reference・placement contract・実機probeの後段 | 現在の実行環境でNPU dispatchやPIM実機を検証できない |

## 3. 全体実装順序

### P0 — 認知操作契約・論理隔離・教育用Virtual Linux

**目的:** Nativeモデルが行動を提案できるようにしつつ、実行権限とOS境界をhost側に保持する。最初は読み取り専用Web検索と限定コマンド計画だけを許可する。

実装項目:

1. TaskTreeをworkflow lifecycleの正本とし、WorkbenchのFACT/INTENT/evidence/proposalとの責務境界を維持する。
2. Native Action DecoderはSafeAgentActionGatewayのproposal schemaへ接続し、model output → strict JSON parse → schema/allowlist validation → pending approval traceまでを通す。モデル自身から実行・承認・PASS付与をできないようにする。
3. VerifiedToolTraceStoreへrequest / proposal / host decision / result / verifier / evidence / resource costを追記する。学習にはaccepted + executed + PASS + evidenceのみを使う。
4. VirtualLinuxPolicyStoreでコマンド台帳、workspace policy、allowlist/denylist modeを管理する。既定はallowlist。denylistへ切り替えても既知コマンドregistry外は拒否し、history / host path / shell interpreter / privilege escalation / destructive command等はhard denyの対象にする。
5. 教育用の入力言語registryはC / C++ / Rust / Shell / Python / Java / JavaScript / TypeScript / WebGPU/WGSL / mcaddon。mcaddonはAPI参照が多い応用課題として後段へ回す。
6. 初回の外部能力は既存web_searchのread-only queryだけ。リンク先fetch、任意HTTP、download、JS実行、フォーム入力は追加審査なしに開けない。
7. Virtual Linuxの実プロセス実行は、OS-enforced filesystem/process/resource isolationが実証され、blind code benchmarkの各主要task familyで90%以上の精度に達した後に段階的に解禁する。片方だけでは解禁しない。

現状: NativeActionDecoderをproviderの明示的propose_action入口へ接続し、未承認proposalをpending traceへ保存する。status上のmodel_tool_selection_connectedはfalseのまま（通常chat loopによる自律選択はまだ未接続）。実測した両checkpoint（dc_m01_tiny.pt / dc_m01_tiny_best.pt）は語彙数26でJSON必須文字を欠くため、現在はdecoderがfail-closedとなる。通常chat/tool selectionや実proposal生成は未接続。VirtualLinuxPolicyStoreとproviderのvirtual_linux_plan / virtual_linux_policyを接続し、policy判定とallowlist/denylist切替ができる。execution_enabled=false、os_sandbox_status=unverifiedをpolicy store側でも固定する。

隔離上の制約: 現環境はAndroid/PRoot。bwrap/nsjailはこの実行層で確認できず、Landlock syscallの存在だけでは隔離成功と認定できなかった。PRoot内での試験は許可workspace外のファイル読取を防げなかったため、PRootを安全境界として扱わない。P0ではlogical command broker / isolated workspace policyまでとし、未検証の任意コード実行を提供しない。

完了条件: proposalの生成・拒否・pending traceとhost承認/検証が追跡可能。Virtual Linuxのpolicy toggleと拒否動作がテストされる。実行機能は後段のOS隔離合格まで無効のまま。

### P1 — Native language/code learning（Stage A〜D）

**目的:** Python / Java / Rustの初期混合から開始し、段階的な未知ラベル・難関課題・言語識別を通じて、特定ラベルや易しい問題への過学習ではない汎化を検証する。

#### Stage A — Python + Java + Rustの初期混合

1. Python / Java / Rustを初回から同時混合する。
2. 各fragmentについて言語予測とUTF-8 byte proportionをcompletionに含める。問題解決・code reading・syntax/API/control flowを同時に学ぶ。
3. Stage Aの終了は、各言語について独立holdout上でtask correctnessと言語label accuracyの両方が90%以上、各言語100件以上、source/problem/templateが重複しない独立評価windowを2回連続で通過した場合のみ。

#### Stage B — C/C++の追加と回転式unknownラベル

1. Python / Java / Rust / C / C++を混合する。C++は全期間で常にvisible labelを与えずunknownとする。
2. それに加えてPython / Java / Rust / Cのうち**一つをmask roundごとに入れ替えてunknownにする**。順序はPython → Java → Rust → C → Python…の循環。その他の言語ラベルは表示する。
3. A〜Cでは各fragmentにlanguage_label metadataを入力として与える。Stage BではC++とそのroundのmask対象だけをunknownに置換し、コード自体は維持する。C++の真値とmask round・mask languageはevaluation sidecarに隔離する。Stage A〜Cのlabel accuracyは提示されたmetadataの保持/unknown処理を測り、コードだけから言語を識別する真のblind language identificationはStage Dで測定する。
4. Stage Bの昇格には、5言語それぞれのtask correctness / visible label correctnessに加え、4種類のmask roundすべてで「その言語をunknownにされたholdout」のtask correctnessと言語label unknown accuracyの両方が90%以上であることを要求。C++もunknown label accuracy 90%以上を必須とする。各言語・各mask fold・C++ holdoutを100件以上、独立holdout windowを2回連続で通過する。
5. このstageの主目的はC++ labelを隠すだけでなく、既知の4言語のラベルを順番に伏せてもコード内容の理解と問題解決が維持できるかの検証である。

#### Stage C — C++ラベル解禁と難関課題への昇格

1. Stage Bのblind gate通過後にのみC++ラベルを追加し、Python / Java / Rust / C / C++全てをvisibleにする。
2. Stage Cの通常課題を継続し、5言語それぞれでtask correctnessと言語label accuracyが**95%以上**、各言語100件以上の独立holdout windowを**3回連続**で通過した場合のみ、難関課題の比率を本格的に上げる。難関教材生成APIも単なるbooleanを受け取らず、evaluate_stage_c_stability()の合格レポートを検証し、その証拠をevaluation sidecarへ保存する。
3. Stage Cの成功条件は、学習済みの同一問題・同一テンプレートを繰り返し解くことではない。未見API、異なるアルゴリズム、境界値、複数概念、debugging/refactoring等で正答し続けること。
4. 一度95%を超えただけでは昇格させず、連続windowのいずれかで条件を割った場合はhard promotionを保留して評価を続ける。

#### Stage D — 無ラベル入力 + JavaScript / TypeScript + 難関課題

1. Python / Java / Rust / C / C++にJavaScript / TypeScriptを加える。
2. 入力prompt・code fragmentから言語ラベルを全て除去する。モデルには言語名をヒントとして渡さない。
3. 同時に二種類を学習する:
   - language_prediction: コード片ごとの言語を当て、言語種類とUTF-8 byte proportionを予測する独立問題。
   - hard_code_challenge: 言語ラベルのない複数fragmentの識別・割合推定を行いながら、難関コード課題を解く複合問題。
4. Stage Dの問題はすべてhard difficultyを要求し、言語予測だけを解いてコード課題を無視できないように評価を分離する。
5. Stage Dの評価は7言語ごとにcode task accuracy / language identification accuracyを報告し、JS/TSも含め独立holdout windowを2回以上通過させる。次の段階へ進む場合にも言語予測だけでなく難関問題の正答を要件にする。

#### 全Stage共通の品質条件

- Stage A/B/Dは各言語のtask correctnessと言語label accuracyが90%以上、各言語100件以上、独立holdout window 2つを要求。Stage Cのhard昇格だけは95% / 100件以上 / 3連続windowに引き上げる。
- holdoutは問題ID・template family・source/repository単位で分離する。翻訳・言い換え・同一testの異なる包装をtrain/valid/testへ跨がせない。
- コード正答とlabel予測は別メトリクス。per-language accuracy、macro-F1、unknown accuracy、task correctness、confidence/calibration、誤り分類を記録する。
- UTF-8 byte proportionは現行ByteTokenizerでの初期proxy。tokenizer移行後は実token数でも割合を記録し、byte比率とtoken比率のどちらが学習に有効かを比較する。
- Web教材候補はExercism・公式仕様・MultiPL-E等。取得前に個別license / usage policy / source hashを確認し、benchmark正解やhidden testをtrainへ混ぜない。
- code taskの実行評価はP6のOS隔離runnerが使えるまで任意生成コードを実行せず、静的判定・host/teacher評価に限定する。

現状: src/ai/native/language_curriculum.pyにStage A〜D、Stage Bの4方向ローテーションmask、Stage Cの95%・3連続window hard gateとレポート検証付きhard-record生成、Stage A/B/Dの独立window gate、Stage Dのlanguage_prediction / hard_code_challenge、UTF-8 proportions、ground-truth sidecar、atomic train/valid/test writerを追加済み。実教材収集・学習・汎化達成は未実施。

完了条件: 各Stageの昇格gateが未見課題・複数言語・複数windowで通過し、コード正答と言語予測の両方が再現可能。Stage Dはhard challengeとunlabeled language predictionの両タスクを評価し、未知のAPI/形式・prompt variationにも汎化すること。

### P1-HMDLM — Hierarchical Masked Diffusion Language Model

**位置づけ:** 旧P1-NCMのResidual-VQ codec / frozen-codec generator / discrete corruption controllerを実装せず、HMDLMのjoint token+hierarchy maskingとtwo-stage reverse denoisingへ直接置換する。旧HDLM / HC-DLM / H-CDLM比較も現行候補から除外する。

- **実装正本:** `docs/2026-12-09_hmdlm-integration.md`。階層ラベル契約、forward corruption、hierarchy-head → token-headのreverse順序、backbone境界、GraphPlan連携、H-Netとの分離、評価gateを定義する。
- **共通前提:** P1 source/license/provenance、family-disjoint split、independent holdout、manifest/hash、deterministic replay、resume/restore/rollback、resource preflightを先に満たす。
- **モデル構造:** token positionごとのtask-specific priority labelをtoken stateと同時にmaskする。共有denoiser representationからhierarchy headとtoken headを分岐し、各reverse stepでhierarchyを先に更新してから、その更新済みhierarchyを条件にtokenを復元する。
- **Backbone:** full-context masked denoisingに適合するbidirectional backboneを使う。最初に小型bidirectional Transformer referenceを再現し、その後bidirectional Mamba / DiffuMamba-Hを同一objectiveで置換比較する。causal GRUを等価と仮定しない。HMDLM candidateはresident mainlineへ自動追加しない。
- **Hierarchy labels:** language frequency / rarity、structured-task readiness、明示的なGraphPlan dependency metadata等、task familyごとに決定的なlabelerを分ける。GraphPlanのhard dependencyはHMDLMのsoft reveal priorityに委譲しない。
- **H-Net:** dynamic chunkingは別のStructural Levelとして維持し、HMDLM Priority Levelと混同しない。H-Netとの組合せはplain HMDLM baselineの後の独立ablationとする。
- **比較・採用:** MDLMとByte/BPE token-level SFTを同一data/token/compute/seed条件で比較し、per-level accuracy/calibration、task correctness、PPL、NFE、latency、throughput、peak memory、resume/replayを評価する。複数seed・independent holdoutのgate通過前はcandidate-only。

**状態:** HMDLMモデル・head・corruption・sampler・trainer・checkpointは未実装。これはP1の置換計画であり、実装完了を意味しない。

### P2 — Visual structured learningを同じGRUへ接続する

**目的:** contour / region / layer / palette / spatial relationを同一GRUで予測する。

実装項目:

1. SceneGraph schema v2: LAYER / PALETTE / CONTOUR / REGIONと参照整合性、z-order、visibility、opacity。
2. deterministic SVG rendererとschema v1 reader。
3. 固定seed synthetic scene generator、正確なlabels、atomic JSONL writer、fingerprint。
4. RGB rasterizerとstructured target encoder。
5. TinyCharGRU.forward_image_tokens: visual patch adapter → **同じGRU** → shared text vocabulary head。
6. visual structured training step。勾配がGRUとshared output headへ戻ることを検証。
7. PADを除いたtoken accuracy、per-sample exact sequence accuracy、複雑度/seed別holdoutを測る。evaluationはoptimizer updateを行わず、開始時のtrain/eval modeを復元する。
8. image→structure→render cycle consistencyを追加し、複数物体・遮蔽・隣接/包含・自然輪郭へ段階拡張する。

現状: SceneGraph v2〜共有GRU training pathと小規模12/4・3 epoch micro-smokeは実装済み。validation loss 5.5602→4.7147は小規模合成分布のsmokeに限られる。evaluate_visual_batch()のmasked token/exact sequence metricsを追加したが、meaningful-scale training・広い未見seed評価・再描画cycle consistencyは未完了。checkpointは昇格していない。

完了条件: 十分なholdout seed/shape/occlusionで構造出力と再描画を評価できる。単発のgradient/mini-batch smokeを視覚理解達成としない。

### P3 — Effective NeuronをNative modelの状態経路へ統合する

**目的:** 独立CPU prototypeを、モデルが読み書きできる検証可能なメモリ状態へ進める。

実装項目:

1. CPU SoA/CSR referenceとDense parityを維持。
2. topology fingerprint付きsnapshotとfull-model manifestを区別。GRU weights / tokenizer / optimizer / Workbench / TaskTree / Effective Neuron stateの復元順序を定義。
3. Native GRU hidden stateとlogical neuron stateを混同せず、adapter/typed memory operationで接続。
4. model-generated memory proposalはread-onlyから開始し、host validation後にactivate/suppress/connect/reweightを実行。
5. memory read/write前後のversion、evidence、budget、rollbackを追跡。
6. promptへ記憶を文字列挿入する経路とnative-state memory経路を同一taskで比較。

現状: CPU reference・event/dense/auto・snapshot persistenceは存在するが、GRU hidden state/自律memory action loopへの接続は未実装。

完了条件: 同一入力・同一seedでDense baselineと比較でき、記憶の更新・復元・rollback・再開が再現可能。

**2026-11-29 addition:** after the P3 full-state bridge, evaluate low-resolution labelled snapshot search as a candidate-discovery index, not a canonical state store. Similarity alone never triggers restore; full model/checkpoint, schema, topology, conditioning, evidence lineage and integrity must pass before state reuse. Keep retention/importance, reuse validity and refresh scope as separate decisions.

### P4 — Language understanding / utterance / semantic decomposition / demo learning

**目的:** コードだけでなく自然言語の意図・意味構造・発話を獲得し、デモされた行動過程を再利用可能な記憶へ圧縮する。

言語能力:

1. utterance generation、質問理解、意図/制約抽出、意味単位への分解、曖昧性と前提の検知、要約/説明/応答構成を学習。
2. Web検索で取得した文章を、支持あり / 反証あり / 情報不足 / 複数ソース不一致 / 時点依存に区分。出典・具体的根拠・発行/更新日・確信度・保留を同時に出力する。文章の断定口調だけを真偽ラベルの根拠にしない。
3. 一次情報と二次情報、複数独立ソース、矛盾、古い情報、誘導文・prompt injectionを含む未見資料で汎化を評価。Web本文はuntrusted dataとして扱う。
4. 課題取得→反復解答→外部評価→誤り分類→少し難しい課題、の順に進める。学習素材とblind holdoutのsource/claimを分離する。

Learning Signal IRはP4横断契約として、host-evaluated outcome / evidence / task scopeを保持し、SFT・RL・memory/workspace・resource policyで共有する。現行reward/economy実装の責務表を作り、同一信号の二重加算・異なるscopeの相殺・未検証成功の混入をテストで防ぐ。

Demo learning / process snapshot:

1. 最初はhost/teacherが与える一回の検証済みデモtrace（P0のread-only searchまたはP6の隔離runner内の行動）を提示し、goal / action / observation / result / evidence / state deltaを記録する。隠れたchain-of-thoughtを保存するのではなく、観測可能な操作列・状態変化・根拠を記録する。
2. デモを見たモデルが初回snapshot captureを自発提案できるよう、snapshot proposalを学習候補に追加する。最初の取得はhostがschema・容量・対象scopeを検証し、モデルだけでsnapshot権限を拡張できない。
3. snapshotは全token/全iterationではなく、開始時・重要な判断点・state delta・成功/失敗境界などのeventで取得する。重複snapshotはhash/content/topologyでdeduplicateする。
4. 回答が安定するまでの暫定snapshotを保持し、独立した複数のholdout windowで成功率・再現率・回帰が安定したら、重複状態をconsolidateし有用な少数snapshotを残す。
5. 取得数だけに報酬を与えない。検証済み品質改善をR_qualityとし、予算超過snapshotに R_k = R_quality * exp(-lambda * max(0, k - k_target)) - beta * redundancy - gamma * storage_cost の減衰/費用を適用。実際のlambda/beta/gammaはablationで決め、snapshotがholdoutの改善またはrollback安全性を示した場合だけ正の報酬を与える。
6. 初回snapshotの自発取得はmodel proposalとhost approvalの組で評価し、過剰取得・重複・低情報snapshot・holdout劣化を負の事例として学習する。
7. low-resolution cacheとlabelled snapshot indexによる類似状態の候補探索を比較する。importance axesと条件付き用途を保持し、低頻度だけで削除・統合しない。近似indexはsnapshot/evidenceの正本を上書きしない。
8. **CHSR (Conversation History Snapshot Retrieval)** を会話履歴専用の別サブトラックとして追加する。KVとは別の観測可能な会話/判断/ツールイベントツリーを対象に、既存MarkdownHistoryCache・共有Retriever・SQLite FTS5を拡張し、必要ならRustで候補ツリー比較を加速する。検索は内容/構造/意味の近似一致で行い、snapshot/tree IDは候補参照専用とする。文字数・UTF-8 bytes・実トークナイザー版付きtoken countを別々に保持する。隠れたchain-of-thoughtは保存/取得できると仮定せず、明示された構造化フレーム・tool trace・根拠のみを記録する。候補はread-onlyヒントで提示し、ツール再実行・権限再利用は行わない。詳細・評価ゲート: `docs/2026-12-08_conversation-history-snapshot-retrieval.md`。

現状: demo snapshot retention/utility reward、自然言語能力、web evidence truth/suspicion benchmarkは計画段階。P3のNative state bridgeとP0 traceが揃った後に実装する。

完了条件: 未見のWeb資料で根拠付き判断・保留を行い、デモtraceから再現可能な行動手順を生成し、snapshotのutility/retention/rewardが数値で評価できる。

#### P4 parallel research track — H-Net Byte/BPE segmentation and HMDLM structural interoperability

P1-HMDLMのplain masked-diffusion baselineとP1 common gatesを先に確立する。H-Netは独立したdynamic structural segmentationとしてByte/BPE上で評価し、HMDLMのposition-priority hierarchyとは別軸に保つ。

1. H-Netのdynamic segmentationをByteとbyte-level BPEで独立評価する。
2. Plain HMDLMを基準に、H-Net encoder/chunk/dechunk pathを接続した場合の境界安定性、可変長batch、denoising-stepごとのstate invalidation、再構成品質を測る。
3. H-Net structural depthをHMDLM priority labelへ直接コピーしない。必要ならGraphPlan等の独立labelerを使う。
4. Replacement / composition / independent useを比較し、同一task/data/computeで品質・計算・memory上の相補的改善がある場合だけ組み合わせる。
5. GraphPlanのhard prerequisitesとHost permissionはそのまま維持する。HMDLMのsoft scheduleを実行可能性の判定に使わない。

完了証拠: Byte/BPE baseline、H-Net採用機構、HMDLMとのtyped interface、denoising時のchunk/state整合性、matched ablationの結果。H-Net/HMDLM完全互換を前提にしない。

### P5 — Dynamic activation / topology learning / MoE ablation

**目的:** 活性率・接続・専門性を動的に制御し、必要な計算だけを選ぶ。

実装項目:

1. quality-aware threshold calibration。層/チャネル/タスクごとの閾値を評価。
2. structured sparsity / RigL系を小規模hidden graphで検証し、dense referenceとの品質差を測る。
3. MoEはoptional expert parameter bankとして保持。routing load balance・expert specialization・capacity・latencyを測る。
4. Dense / Effective Neuron / MoE / MoE+Effective Neuronを同一seed・データ・compute budgetで比較。
5. event schedulerとdense fallbackのcutoverを端末・graph規模別に測定し、固定の普遍閾値を主張しない。
6. logical activation/placement proposalとcoarse neuron-group/subgraph task mappingを定義し、固定seed/state/telemetry fixtureで論理判断をreplay可能にする。Host hard limitsとcanonical state ownershipは維持する。

現状: LatentExpertPoolは実験的。Effective Neuronの動的topology学習は未実装。

完了条件: task quality・active density・edge visits・wall p50/p95・CPU time・memory traffic・energy/thermalを揃えた比較結果がある。

### P5完了後 — DC-M v1.0の全体構造整理・最終検証（P6進入前の一度目の完成）

P3 / P4 / P5の本格実装が完了した後、P6の実装を始める前に一度全体を完成候補として固定し、以下を行う。

- **Architecture / ownership map:** package・moduleのcanonical owner、compatibility facade、CLI/subprocess entry、benchmark、experimentalを分類し、import fan-in/outと実際のruntime call pathを照合する。既存RepositoryMapを再利用し、別の重複indexを作らない。
1. **Active Path固定:** 主provider・単一GRU・memory state bridge・tool/trace・training/evaluationの必須経路を短く文書化する。開発/実験入口はexperimentalと明記し、本番経路と混同しない。
2. **構造整備:** 実際の差し替え・保守・検証を妨げている重複、古い実験、責務の曖昧さだけを整理する。巨大ファイルや多数依存hubの分割・大規模再配置は影響範囲を監査し、仕様を崩す変更は実施しない。公開symbol、CLI/config、dynamic import、外部呼出、persisted schema、checkpoint lineage、Android配布、testsを含むimpact planとrollbackを先に作り、巨大hubの分割は個別承認後に行う。
3. **状態/lineage固定:** model / tokenizer / dataset / curriculum stage / tool traces / Effective Neuron topology+state / Workbench+TaskTree / config / code revisionを一意に追跡できるmanifestを用意。rollback・restore順序を実証する。
4. **比較baseline固定:** Dense・Effective Neuron・MoE・併用、SFT・補助目的・demo snapshotの採用構成を記録し、P6前の既知baselineとする。
5. **最終回帰:** full test・Ruff・compile・seed固定benchmark・言語別/視覚/意味/行動評価・復元/rollback・resource profileをまとめて実施。未達・未測定を残課題として明記する。
6. **完成判定:** 必須経路のテストと再現性が成立した場合のみDC-M v1.0 baselineをタグ/manifestで固定する。これはP6前の機能・研究baseline完成であり、GPU/NPU/OS隔離・placementを完了したという意味ではない。

この一度目の全体構造整理・検証が終わるまでは、P6の配置/backend実装へ先行しない。

### P6進入準備 — 学習方法比較資料

P3〜P5の実装と並行して、docs/2026-11-13_p6-learning-method-review.mdを更新し、現行SFT/curriculumが既存手法より優れているかを比較する。候補はraw-code next-token warmup、CodeT5型span/identifier objectives、hybrid/adaptive difficulty、過去言語replay、unit-test execution feedback、language-ID auxiliary objective、tokenizer variant。P6前のv1 baselineを同条件で測定し、改善が実証された方式だけをactive pathへ採用する。

同じ横断研究にcontext retrieval/compressionも含め、現行lexical overlap/paragraph trim/token budgetとSQLite FTS5/BM25、MMR、sentence-level extractive selection、token-cost-aware selection、LLMLingua-2/LongLLMLingua/RECOMPを比較する。検索・圧縮の前処理時間を含むend-to-end quality/latency/resource評価を必須とし、改善が立証されるまでは現行の保護条件とfallbackを維持する。詳細はdocs/2026-11-15_architecture-and-context-replacement-audit.md。

### P6 — Placement / backend execution / OS-enforced isolation

**目的:** P5後のDC-M v1.0 baselineを基準に、論理メモリとCPU/GPU/NPU bufferを結び、実測に基づいて実行器を選ぶ。P0の論理隔離を実OS境界へ置き換える。学習方法はP6前の比較資料・ablation結果から、resource profileに照らして採否を決める。

実装項目:

1. ResidentMemoryStore / TieredCognitiveMemory / ComputePlacementPlannerを再利用し、必要なgeneration/version/dirty-range/transfer ledgerだけ追加。
2. canonical ownerとdevice mirrorを区別し、upload/download/sync完了後にのみmirror versionを更新。
3. GPUはpersistent/tiled recurrent kernel、structured block sparseを候補にする。llvmpipeはGPU性能根拠にしない。
4. NPUはAndroid app/native boundaryでQAIRT/HTP等の実API・shared buffer・permissionを検証。NNAPI reference CPUをNPU実行と呼ばない。
5. backendごとにstartup / compute / transfer / sync / end-to-end / CPU time / memory / power / thermalを測る。
6. sandbox候補はAndroid isolatedProcess Service（別isolated UID・権限を持たないprocess、broker IPC）か、Linux namespaces + seccomp + rlimits/cgroupsを組み合わせたnsjail/bubblewrap等。環境が提供するkernel capability/権限を先に検査し、単一機能の存在だけで安全認定しない。
7. workspace外へのread/write、symlink/path traversal、network、child process、fork bomb、CPU/RAM/time/output/file quota、signal/group cleanup、環境変数漏洩を攻撃テストする。
8. StarPU / DARTSはP6の候補runtimeとして段階評価する。まずDARTSのdata-locality/out-of-core schedulingを、既存WorkloadAwareScheduler・PlacementLedger・ResidentMemoryStore・BackendExecutionRouterと責務比較する。既存logical ID/generation/quality gate/ResourceGovernorはDC-M側に保持し、StarPUのdata handles・replica/coherency・task DAG・transfer schedulingはadapter経由で利用する。既存executorはcodelet候補として個別適格性・parityを確認し、NPU/Android対応を仮定しない。P5後のv1.0 gateを越えるまでは研究・prototypeのみで、default runtime置換は禁止。比較はcompute/transfer/sync/end-to-end latency、transfer bytes、peak memory、throughput、P50/P95/P99、parity/fallbackを含む。

**2026-11-29 combined candidate:** Burn is the tensor/kernel execution candidate; StarPU/DARTS is the coarse task/data scheduler; Effective Neuron remains the logical activation/state owner. Respect RB-5/RB-6 order: first benchmark StarPU/DARTS independently, then verify Burn CPU/stateful-GRU parity, then test a StarPU CPU codelet invoking a Burn CPU operation, and only afterward supported device-buffer/queue interop. Avoid per-token/per-neuron tasks; preserve recurrent dependencies and map coarse groups/subgraphs. QAT and Android/Qualcomm support remain version/platform-specific gates.

完了条件: 実backend dispatchが確認されるか、OS隔離外から越えられないこととquotaを実証する。P0の90% code benchmark gateも満たすまで教育用VMの実行権限を開放しない。

### P7 — Integrated evaluation / release gate

- 全task familyの固定holdout・regression suiteを用意。
- model checkpoint / tokenizer / dataset / tool traces / memory snapshots / config / code revisionのlineageを記録。
- quality・latency・resource・securityを別指標として評価。
- active pathとexperimental pathを区分し、未検証を実装済みと表現しない。
- 旧checkpoint/provider/scene schemaからのmigrationとrollbackを検証。

## 3.1 Cross-cutting integrated architecture track (2026-11-29)

The detailed candidate architecture is in `docs/2026-11-29_integrated-runtime-reasoning-architecture.md`. Its integration order is constrained by the existing P0–P7 phases:

- **P1 / P1-HMDLM:** reproduce the HMDLM joint token/hierarchy masking and two-stage reverse denoising objective after the P1 data, provenance, holdout and reproducibility gate. Start with a small bidirectional Transformer reference, then compare bidirectional Mamba / DiffuMamba-H denoisers under the same objective. H-Net structural chunking remains an independent P4 ablation. Preserve current active checkpoints and keep candidates non-resident until promotion gates pass.
- **P3 → P4:** low-resolution labelled cache and snapshot similarity recall are designable early, but persistent state reuse waits for full snapshot identity, restore and rollback. Similarity produces a candidate, not automatic restoration.
- **P4 / P0 trace:** LRT latent refinement, DiffuPlan selective plan revision and CID phase-1 asynchronous read-only tool access are staged separately before composition. Compare LRT against the existing Coconut / LaRA / Latent ECoT latent-reasoning branch as alternatives rather than stacking every refiner. Tool intents remain typed proposals through TaskTree/Host/VerifiedToolTraceStore; no permission bypass.
- **P0/P0.5/P6:** safe calculation/read-only compute may use approved adapters and workers. Arbitrary code execution requires the P6 OS-enforced isolation and blind-code gates. Delegation/fallback evidence uses the existing verified learning path only under its eligibility rules.
- **P3/P5 → P6:** Effective Neuron owns logical activation/state; Burn executes eligible kernels; StarPU/DARTS schedules coarse task/data movement within ResourceBudget. Physical placement/default runtime replacement remains after P5→v1.0 and the relevant parity, performance and rollback gates.

Do not introduce another cache manager, scheduler/governor, task lifecycle, evidence store or persistent agent to implement this composition. Evaluate candidates by ablation; keep components separate when composition adds overhead or causes state/quality loss.

## 4. 依存関係

~~~text
P0 Common action contract / trace / logical Virtual Linux policy
 └── P0.5 peer-slot runtime foundation / occupancy / typed inbox / Notebook / Timer / immutable snapshot
      ├── P1 shared data / holdout / reproducible training prerequisites
      │    ├── P1 Code curriculum (Stage A–D)
      │    └── P1-HMDLM joint token+hierarchy masking → hierarchy head → token head → reverse sampler
      │          └── model-controlled corruption / scale policy (candidate)
      └── P2 Visual structured learning (shared GRU)
           └── P3 Effective Neuron ↔ Native state bridge
                 └── P4 Natural language / semantic decomposition / demo snapshots
                       └── P5 Dynamic activation / MoE ablation
                             └── DC-M v1.0 whole-project completion gate
                                   └── P6 Physical placement / backend / OS isolation
                                         └── P7 Integrated evaluation / release

P1-HMDLM is the hierarchical masked-diffusion candidate; only an adopted, versioned model may be consumed by P4. H-Net structural segmentation and H-Net↔HMDLM interoperability are non-blocking P4 research subtracks, not prerequisites for P5 or the overall phase chain.
~~~

P2のSceneGraph・synthetic curriculumはP0/P1の完了を待たず並行開発できる。P1-HMDLMはP1共通のdata/holdout/reproducibility gateを満たした後にcandidate学習する。P4のsemantic pathは採用済みHMDLM hierarchy labeler/modelを任意に利用できるが、未通過のcandidateを必須依存にしない。P4のsnapshot learningはP3のstate bridgeとP0のverified traceを依存とする。P0の論理Virtual Linux policyと実際の任意コード実行は別段階であり、後者はP6のOS isolationと90% benchmarkの両方に依存する。

## 5. 現時点の進捗と今回の差分 (2026-11-13)

### 実装・検証済みの足場

- Git: local main branchでsource-only管理。backups/、native build、caches、logs、memory history、checkpoints、model/database filesは.gitignore対象。remoteは未設定。
- Native single-GRU方針、ByteTokenizer、SFT、既存checkpoint lineage。
- P0: NativeActionDecoderをproviderの明示的propose_action経路へ接続。strict schema validation後にpending traceだけを記録する。モデルの自動tool selection・executionはfalse。
- P0: VirtualLinuxPolicyStoreとprovider route virtual_linux_plan / virtual_linux_policyを追加。allowlist defaultとdenylist toggle、unknown/hard-denied/history/path traversal拒否をテスト。executionは常にfalse。
- P0: input language registry = C / C++ / Rust / Shell / Python / Java / JavaScript / TypeScript / WebGPU/WGSL / mcaddon。初回network capabilityはreadonly search only。
- P1: Stage A〜D curriculum。A〜Cは入力language_label metadata付きで、label accuracyはmetadata保持/unknown処理。BはC++固定unknown + Python/Java/Rust/Cのrotating unknown、Cは95%/3 independent windowsでhard昇格、Dは全labelなしでJS/TSを加えたblind language prediction + hard challenge。Problem/template lineageでsplit/window leakageも検査する。
- P2: SceneGraph schema v2、旧v1 reader、seeded generator、RGB rasterizer、structured target encoder、同一GRU/shared text headのvisual training、masked token/exact sequence evaluation API。
- P2 visual 12 train / 4 validation・3 epoch micro-smoke: validation loss 5.5602→4.7147。小さな合成分布のsmokeであり、広い理解性能の証明ではない。
- Effective Neuron CPU reference / state snapshot / topology validation。
- VerifiedToolTraceStore: only accepted+executed+PASS+evidence traces become training samples。
- TaskTree is the sole MemoryReasoningCore workflow lifecycle; Workbench remains typed memory/evidence/proposal store.

### 未完了・未検証

- Native Action Decoderの通常chat loopからの自律選択。両現行checkpointはvocab26でJSON記号がなくproposal生成不可。単一GRUを保ったtokenizer/output-head拡張と再学習、承認済みaction execution/verification、実trace学習。
- P1: 外部問題dataset収集、実SFT、A〜Dのholdout gate実測、Stage B rotating-mask/C++ unknown汎化、Stage C hard gate、Stage D blind language ID/JS/TS hard challenge。
- P2: meaningful-scale visual training、広い未見seed評価、image→structure→render cycle consistency。
- P3: Effective NeuronとNative GRU hidden stateの接続、full checkpoint manifest。
- P4: Natural language understanding/utterance/semantic decomposition、Web truth/suspicion benchmark、demo process snapshot learning。
- P5: MoE対Effective Neuronの同条件ablation。
- P6: workload-local placement / multidimensional measurement / placement ledger primitivesを実装し、単体・全体テストで検証。WorkloadAwareSchedulerはComputePlacementPlannerの任意host経路へ統合済みだが、active provider/model action経路へは未接続。実ハードウェアGPU/NPU dispatch、OS-enforced sandbox/virtual Linux execution、P0 >=90% blind code gate、P5/DC-M v1.0 prerequisitesは未完了。AndroidではRLIMIT_ASによるPython 3.14再exec hangを再現したため、同制限を無効化しmemory_rlimit=falseを返す。
- P7: integrated evaluation/release.

### 2026-11-13今回の主な変更ファイル

- .gitignore
- src/ai/native/action_decoder.py
- src/ai/native/provider.py
- src/ai/native/language_curriculum.py
- src/ai/native/visual_training.py
- src/foundations/execution/virtual_linux.py
- configs/virtual_linux_policy.json
- tests/test_native_action_decoder.py
- tests/test_native_action_provider.py
- tests/test_language_curriculum.py
- tests/test_virtual_linux_policy.py
- tests/test_virtual_linux_provider.py
- tests/test_native_visual_training.py
- docs/2026-11-13_language-virtual-linux-demo-learning-plan.md
- docs/ACTIVE_PATH.md
- master plan and reconciliation update

## 6. 次に実装する順

1. P0: 現vocab26 checkpointに対してByteTokenizer/embedding-output-head拡張と再学習を設計。proposal precision / schema-valid rate / rejection reasonを計測。既存checkpointはcandidate移行と比較が終わるまで保持する。
2. **P0.5 peer-slot基盤を先行構築:** 同格slot・baseline pool 2・最低idle 2・動的追加/縮退・占有率/typed inbox・cost accounting・Toggle Notebook/Timer/immutable snapshotを実装し、資源/thermal/復旧を検証。
3. P1共通前提: Stage-A等の既存データとbaselineを凍結し、source/license・family split・独立test manifest・token budget・中断再開/restoreの検証を揃える。未確認の再開機能を実装済みと仮定しない。
4. P1 code: Stage Aのmixed SFT baselineとblind generalization windowを確立し、その後Stage B rotating unknown labels、Stage C stability gate、Stage D JS/TS hard challengeと言語予測へ進む。
5. P1-NCM: Byte基準とBPE比較でmultiscale codecをcandidate学習し、codec holdout/再構成を通過後freeze、single shared-GRUで階層code generatorを学習する。固定corruptionから開始し、traceを蓄積してからモデル主導Noise Policy Controllerを段階的に学習・評価する。各runのdata/code/config/checkpoint lineageを残し、active modelへ自動反映しない。
6. P2: meaningful-scale visual holdout/cycle evaluation。
7. P3: Effective Neuron typed memory adapterとfull state manifest。
8. P4: semantic decomposition・evidence-based support/contradiction/insufficient/source-conflict・demo snapshot proposal/retention/reward decay。H-Net Byte/BPEとNCM接続は独立baseline確立後の並行researchに限定する。
9. P5: dynamic activation / topology / MoE ablation。
10. P5完了後: DC-M v1.0全体構造整備・統合回帰・restore/rollback・再現性の一度目の完成判定。
11. P6: P6学習方法レビューとP5後baselineを参照し、placement/backend/OS isolationを比較・実装。
12. P7: 統合benchmark / security / migration / final release gate。

P3〜P5を完了する前に大規模な構造再配置を先行させない。P6の実装もP5後のv1.0完成ゲート後に開始する。


## 7. P3–P5実装進捗追記 (2026-11-13)

### P3 — Native state bridge / checkpoint lineage

- `src/ai/native/effective_neuron_bridge.py` を追加。GRU hidden state (torch tensor) とEffective Neuron SoA/CSR logical memoryを別state domainとして保持する。
- `TinyCharGRU.generate_cached()` に任意のstate observerを追加し、通常のGRU cached generationがprefix/各token後のhidden stateをbridgeへ通知できる。出力生成の経路は従来と同じで、observer有無の生成一致テストを追加。
- Native provider CPU routeでbridgeを生成し、statusへ状態domain/dispatch検証状態を公開。attention I/O経路は未対応としてbridgeを接続しない。
- Memory proposalはread / activate / suppress / unsuppress / connect / reweightを型検証。mutationはhost approval token、neuron budget、topology/state versionの再確認後のみ実行。stale/改変proposalは拒否し、runtime snapshotをrollback材料にする。
- bridge snapshotはGRU hiddenとEffective Neuron stateを別々に保存し、model architecture signatureとrestore orderを検査。
- `src/ai/native/checkpoint_manifest.py` を追加。model checkpoint / tokenizer / optimizer / Workbench / TaskTree / Effective Neuron state / config / dataset / tool tracesをhashで追跡し、復元順序を定義。未取得artifactを明示し、full state gateでは全artifactが存在しない限り拒否する。実際の全artifact一括checkpoint/restoreは未接続。

### P4 — Semantic/evidence/demo learning primitives

- `semantic_evidence.py`: intent/constraint/assumption/ambiguity/unknown/response planの厳密frameとSFT record builder。
- Claim judgementは明示的support/refute relationとindependence groupで評価し、2 independent groups未満はinsufficient、両方向の証拠はconflicting、時点依存で証拠が古い場合はtime_sensitiveとする。文体/断定口調は根拠にしない。
- `demo_snapshots.py`: accepted+executed+PASS+evidence付きVerifiedToolTraceだけをsnapshot化。観測可能なgoal/action/observation/result/evidence/state deltaのみ保存し、hidden chain-of-thoughtは対象外。content dedup、quality/冗長性/storage費用のutility reward、3つの独立holdout windowによるretention gate、証拠を再検査するconsolidation manifestを実装。
- これらはhost-side learning/data primitivesであり、自然言語能力・Web truth judgement・demo reproductionの学習済み性能を示さない。外部教材/claim corpus収集、SFT、blind holdoutは未実施。

### P5 — Dynamic activation/topology/MoE comparison primitives

- `effective_neuron_learning.py`: channel別quality guard付きthreshold calibration、per-source top-K prune/grow、Dense / Effective Neuron / MoE / combinedの同一dataset/seed/update budget比較schemaを追加。
- 実モデルへのtopology optimizer接続、RigL相当のgradient-based growth、実タスクでの4-way ablation/energy/thermal計測は未実施。比較関数は結果を集計するだけで勝者を自動断定しない。

### Completion gate status

P3–P5の決定論的実装基盤と単体テストは追加されたが、各phaseの完了条件（full checkpoint restore、trained semantic/demo performance、実モデル4-way ablation）は未達。DC-M v1.0 whole-project gateは未達。ユーザー指示によりP6のcompute-side primitivesを先行実装したが、P6全体・P7の完了判定には進まない。

### 2026-11-13 P3 restore transaction follow-up

`NativeCheckpointRestoreCoordinator` now provides a transactional orchestration API: verify all artifact hashes/completeness and optional revision/architecture constraints before mutation; require exact callbacks for every present component; snapshot all live targets; restore in the declared order; rollback in reverse order on failure, including the component whose loader may have partially mutated state. Three new tests cover ordered full restore, rollback after an injected loader failure, and revision mismatch before mutation. This closes the generic orchestration primitive only. Component-specific production codecs and an end-to-end DC-M restart/restore test remain open, so P3 is not marked complete.

### 2026-11-13 P3 bridge persistence follow-up

`NativeMemoryStateBridge` now atomically saves and loads its recurrent hidden state and Effective Neuron mutable runtime state in a non-pickle NPZ archive. Topology remains an independently restored/fingerprinted prerequisite; model weights, tokenizer and optimizer remain separate manifest components. Round-trip and corrupted-archive tests pass. This makes bridge-state persistence concrete but does not close the full multi-component restart test.

### 2026-11-13 P4 semantic dataset export follow-up

Semantic SFT records can now carry required source/license/hash and problem/template/split lineage. `write_semantic_splits()` validates target/evaluator consistency and cross-split problem/template isolation, then writes SFT-compatible train/valid/test files with target frames and source provenance isolated in evaluator sidecars. This closes a missing dataset-export primitive only; no corpus has been collected and no semantic SFT or holdout result is claimed.

### 2026-11-13 P5 scheduler measurement smoke

A deterministic 256-neuron / 507-edge CPU graph was measured with event/dense/auto schedulers (2 warmups, 7 interleaved repeats). All three passed output-state parity. This single run recorded event p50 4.492 ms, dense 6.976 ms, auto 6.608 ms; mean neuron scans 41 / 6,656 / 41. Raw report: `reports/experiments/p5_effective_neuron_scheduler_smoke_20261113.json`. This is scheduler-level CPU evidence only; it does not satisfy the four-architecture model ablation or energy/thermal/device-backend gates.

### 2026-11-13 P2 expanded visual training smoke

Ran 20 epochs with the shared TinyCharGRU visual route: 32 synthetic train scenes (seed 31001), 8 independent-seed validation scenes (seed 42002), ByteTokenizer, patch size 8, batch 4, hidden size 12. Mean train loss decreased from 5.401 to 3.115; validation token accuracy was 16.49% (219/1,328) and exact-sequence accuracy 0/8 (train exact 0/32). The implementation is executable and learns some token statistics, but has not achieved usable scene decoding. Full report: `reports/experiments/p2_visual_shared_gru_smoke_20261113.json`. This is not a P2 generalization pass.

### 2026-11-13 P1 Stage-A code corpus follow-up

Added a streaming GitHub-CC0 shard reader and Stage-A code-continuation builder. It scanned 592,590 source rows from 8 shards and emitted 200 train + 100 valid + 100 test examples per language (Python/Java/Rust), with repository-disjoint splits, 30-file per-repository cap, source hashes, and evaluator-only sidecars. Repository counts per split: Python 129/43/44, Java 21/7/7, Rust 35/11/13. Exact code hashes repeated under different language labels are excluded. Dataset publisher claims source repositories are CC0 or Unlicense; individual LICENSE files were not verified. Provenance: `reports/experiments/stage_a_code_dataset_manifest_20261113.json`.

Added explicit CharTokenizer→ByteTokenizer checkpoint transfer. The existing checkpoint migration smoke reused 15 special/ASCII rows and left 245 target byte rows newly initialized; 11 multi-byte source tokens were explicitly reported as unmapped. Candidate SFT config is `configs/experiments/stage_a_code_warmup.json`.

A 2-epoch, 600-row on-device training attempt was stopped before the first epoch checkpoint after sustained CPU load raised device thermal sensors to ~49–50 °C. Multiple identical jobs had been started after a blocking Remote timeout; duplicates and the remaining job were terminated. No candidate checkpoint was created, and the active checkpoint was untouched. The full SFT run requires a separate host/CI or a reduced low-load smoke. P1 training and both 100-per-language independent holdout gates remain unverified.

### 2026-11-13 P1 ByteTokenizer training smoke

A reduced Stage-A smoke (30 train / 15 valid; 10/5 per Python, Java, Rust) completed one epoch, batch 4, using the active 26-token checkpoint migrated to ByteTokenizer. Initial/final train loss 13.2993→10.9008; valid loss 13.5813→8.7119; exact validation completion 0/15; no elite selected. Candidate is isolated under `checkpoints/experiments/stage_a_code_smoke_byte/`, with no active checkpoint promotion. Report: `reports/experiments/p1_stage_a_training_smoke_20261113.json`. This verifies only the training path; Stage-A quality and required independent holdout gates remain unpassed/unmeasured.

### 2026-11-13 tokenizer comparison smoke

On the same 30/15 Stage-A subset, one epoch, batch 4 and seed, extended CharTokenizer (vocab139; 26 retained + 113 new) reduced train/valid loss 13.3903→11.5003 / 13.6294→9.2970, exact 0/15. ByteTokenizer (vocab260; 15 retained + 245 new) reduced 13.2993→10.9008 / 13.5813→8.7119, exact 0/15. Neither candidate achieved an exact validation completion; no tokenizer winner or model competence is claimed. Report: `reports/experiments/p1_stage_a_training_smoke_20261113.json`.


### 2026-11-13 P6 compute-side placement implementation (early slice)

- `src/foundations/compute/workload.py`: typed workload descriptors and execution measurements. Complexity/volume/type/dtype/shape/layout/sparsity/subgraph are kept in each local workload profile. Device-only counters remain unknown unless a backend telemetry callback supplies them; output equivalence must be explicitly checked. Completion, thrown-execution failure, and parity-verified success are tracked separately.
- `src/foundations/compute/adaptive_scheduler.py`: workload-local scheduler, persistent multidimensional measurement ledger, five objective policies, hard resource limits, minimum three parity-verified samples and 80% completion, model-proposed backend validation, capability/feature-freeze checks, dispatch and CPU fallback. It can choose different backends for different subgraphs. The TinyCharGRU action output is not yet connected to produce `model_choice`; this is a host-facing interface, not autonomous model behavior.
- `src/foundations/compute/placement_ledger.py`: canonical owner, generation, mirror version, dirty ranges, sync transaction, stale completion and transfer accounting. `ResidentMemoryStore` optionally records successful host-to-device uploads with explicit element width.
- Tests cover local choice, capability/freeze enforcement, parity rejection, resource limits, execution failure fallback, ledger generations and resident upload synchronization.
- Environment probe: wgpu selected llvmpipe (software CPU adapter), not hardware GPU. `bwrap`/`nsjail` absent. User/network/PID namespace creation and Landlock ABI 6 are individually available, but a combined Landlock/seccomp child prototype failed target exec with `EACCES`; no OS-enforced sandbox proof. A Termux/Android Python 3.14 re-exec hang was traced to `RLIMIT_AS`, so the child bootstrap now skips that limit on Android and reports it as unenforced. NPU dispatch remains unavailable.
- This early slice does not satisfy P6 completion: P5/DC-M v1.0 prerequisite gates, real hardware GPU/NPU dispatch, real adapter scratch/commit/rollback integration and device fault injection, OS isolation/quota/adversarial tests, and P0 >=90% blind code benchmark remain open. See `docs/2026-11-13_p6-local-placement-runtime.md`.

### P3追加 — SFT前処理・padding wasteの削減

- build_exampleのCPU tokenization/tensor化をtokenizer単位のLRU cacheへ移行。row内容が変わればinvalidateし、64 MiB上限を設ける。
- 新experimentではlength_bucket_multiplier=8を使用。サンプルの重複/欠落なし。
- 800-row実測: tokenization 0.5967s → cached 0.0034s (このsub-operationのみ173.21x)、padding-only positions 11,280 → 1,940。total recurrent positionsは1.397%減、batch-max attention proxyは2.763%減。
- これはmicrobenchmarkであり、epoch全体の高速化率ではない。end-to-end training benchmarkは学習jobで測定する。

### Trimming監査結果 (2026-11-15)

- 静的import未参照候補10件はCLI entry / subprocess entry / dynamic route / compatibility alias / benchmark / experimental catalogに該当するため削除しない。
- 1,086 Python source filesをAST parseし、parse error 0。最大ファイルと責務分割候補は別紙に記録。
- 未使用import 2件を削除し、4箇所に重複していたstreaming SHA-256実装を共通integrity helperへ統合。workbench/search/repository-mapの小さな型安全問題も修正。
- 詳細: docs/2026-11-15_trim-audit.md

## 17. モデル主導パラメーター管理 (2026-11-21)

### 17.1 基本方針

安全境界・外部実行権限・ホスト保護に関係しないパラメーターは、可能な限りモデル自身が評価・変更できる設計へ移す。固定値を既定の正解として扱わず、固定されている理由と変更可能性を明示する。これはモデルへ無制限の設定変更権限を与えることではなく、**モデルの能力・挙動を決める調整可能領域の所有権を、ホストからモデル側へ段階的に移す**方針である。

### 17.2 パラメーターの分類

各パラメーターを少なくとも次の区分へ分類する。

- **HOST_IMMUTABLE**: 認可、sandbox/隔離、外部作用の許可、評価器の正本、quota・hard limit、停止・復旧・integrity等。モデル自身による変更は禁止。
- **MODEL_ADJUSTABLE**: 安全境界に影響しない推論・学習・内部表現・探索・資源配分等の調整値。モデルが候補生成・評価・採用を行える。
- **CONTRACT_BOUNDED**: ホストが許容範囲・型・更新頻度等を定義し、その範囲内でモデルが値を選ぶ共有領域。
- **EXPERIMENTAL**: 変更可能性や副作用が未確認の値。まず隔離した実験で影響を測り、採用までは通常経路へ反映しない。

現状固定されている値は一括解除しない。固定理由、依存先、破壊時の影響、復元方法を調査し、上記分類を付与して順次見直す。単に現在コード上で定数であることを、ホスト固定が必要な根拠とはみなさない。

### 17.3 変更ライフサイクル

1. モデルが変更候補と目的・予測効果・対象範囲を提示する。
2. 候補値をactive値から分離して保存し、現在値・モデル/optimizer/checkpoint版・データ条件を記録する。
3. host-owned evaluatorと独立holdoutで正確性、汎化、資源費用、既存能力への回帰を測る。
4. 合格した候補だけを段階的にactive化する。失敗・品質低下・計測不能時は検証済み値へ戻す。
5. 変更理由、差分、評価証拠、採用/棄却、復元先を追跡可能にする。

モデルは自分の評価器、合格条件、hard limit、権限、監査記録を変更して合格扱いにできない。自己変更が可能なパラメーターと、変更結果を判定する独立基準を分離する。

### 17.4 実装・検証順

- 既存設定・定数・学習ハイパーパラメーター・推論制御値を棚卸しし、所有者と固定理由を明記する。
- MODEL_ADJUSTABLE候補から、可逆で影響範囲が小さく、測定可能な値を選び、モデル提案→host評価→採用/rollbackの経路を先に実装する。
- 次に複数パラメーター間の依存・相互作用を記録し、単独変更と組合せ変更を分離して評価する。
- HOST_IMMUTABLEはモデルが読み取り・理由を理解できても、変更APIを公開しない。
- 「モデルが変更できる」ことと「モデルが有効な変更を学習できた」ことを別々に判定する。

これは全体設計方針・研究計画であり、既存の固定値がすでにモデル自律変更可能になったことを意味しない。

## 18. 永続化・正本・ソース所有権の規則 (2026-11-21)

この節は、設計判断・実装ソース・実験データ・学習成果物・実行履歴を、失われたり別の意味へ混ざったりしない形で保存するための全体契約とする。

### 18.1 何をどこへ永続化するか

| 情報 | 正本/保存先 | 扱い |
|---|---|---|
| 長期設計思想・不変境界 | `docs/core_design_philosophy.md` と終盤目標文書 | 決定と未実装目標を区別。履歴の再話ではなく現在も有効な原則を保持 |
| 全体実行順・依存・採用ゲート | 本書 | 競合時の唯一の全体優先順 |
| 現在の実行経路・実装状態 | `docs/ACTIVE_PATH.md` とソース/config/test | 説明文は実コード・実設定に追従し、未確認能力をActiveと書かない |
| 次の短期作業 | `docs/EXECUTION_QUEUE.md` | 日付付きで更新。完了・置換済み項目は履歴へ移し、全体順を複製しない |
| 研究/機能の詳細設計 | 各track plan。HMDLMは `docs/2026-12-09_hmdlm-integration.md` | 代表仕様を一箇所に置き、他文書はリンクと要約に留める |
| 実装契約・再利用可能な挙動 | Git管理のsource、schema、test、versioned config | 実行可能な仕様を文章だけに閉じ込めない。public contractとmigration testを同時に保持 |
| 入力データと由来 | 原本/取得元を保持し、curated train/valid/testとmanifestを分離 | license、source/version、hash、変換処理、family split、隠し評価ラベルを記録 |
| 学習済み重み・codebook・optimizer/進捗状態 | run単位のcheckpoint/artifact store | Gitへ巨大binaryを混在させず、immutable run IDとmanifest/hashでsource/config/dataに結び付ける。重要candidateは同一端末外のbackupを別途確保 |
| 中間状態・policy trace・評価結果 | run単位のexperiment trace/artifact | 再生に必要なseed、状態参照、operation、判断、evaluator、resource costを残す。大きなtensorは重複保存せずcontent-addressed referenceを使う |
| キャッシュ・一時tensor・再生成可能なindex | local cache/temp | 正本にしない。消えてもsource/config/manifestから再生成できるようにする |

### 18.2 HMDLMに固有の永続化契約

HMDLMではbase tokenizer identity、denoiser/backbone、hierarchy head、token head、task-specific labeler/version、per-position label contract、joint corruption/reveal schedule、resolved experiment config、dataset split fingerprints、code revision、optimizer/RNG/sampler state、checkpoint lineageを一つのmanifestで結び付ける。tokenizer・labeler・schedule・backboneのいずれかが異なる状態を同一checkpointとして扱わない。

operation traceは、initial state/seed、corruption type・distribution・strength、affected scope/unit size、level transition、iteration、intermediate-state reference、stop/continue/rollback reason、host evaluator outcome、resource costを分けて保持する。予測・観測・評価者だけが持つ正解は混在させない。全iterationの巨大tensorを無条件保存せず、deterministic replayに必要な情報と、評価上意味のある中間checkpointを選択保存する。

### 18.3 履歴整理と削除

- 現行正本と競合する古い実装順・現在状態は、現行正本への参照を追加し「historical snapshot / superseded」と明示する。
- 古いファイルを削除するのは、唯一の根拠・固有仕様・再現手順・source lineageを持たず、現行正本への参照も不要と確認できた場合に限る。
- 旧データやcheckpointを消す前に、参照元、rollback用途、再生成可能性、backup/hashを調べる。置換判断を文書に残す。
- 文章の重複は正本へ集約し、他文書はリンクへ縮退する。意味・根拠・未解決点を移さずに短縮しない。

この節は保存契約の定義であり、backup system・HMDLM artifact store・新しいsource moduleを実装したという意味ではない。

## 19. モデル主導の同一モデルslot拡張・占有経済 (2026-11-21)

### 19.1 同格slotと占有率
- foreground/backgroundの固定役割を廃止し、同一ロード済みモデルの同格inference slotとして扱う。役割はtaskごとに決まり、slotの恒久属性にしない。
- 基準poolは2 slot、最低待機数はactive task未割当のidle slot 2枠。active数が増えた際は必要な総slot数も増える。追加・縮退はhost resource bound内でモデルが選択する。ready/idle/active/drainingを区別し、待機余力をready総数で代用しない。
- モデルはslot数、slot別占有率・context/KV予算、taskの分割/統合、割当、情報投入先を調整できる。占有率はhost定義の下限/上限内に制限し、極端に空けて能力を失う操作と過密化を防ぐ。
- 1 slotに集約した方が得なtaskは分散しない。追加slotは実際のKV/cache・thread・memory・scheduler資源を消費し、設定値だけ増やした仮想並列を実体として数えない。

### 19.2 コストと失敗罰
- 2 slotを基準に、追加slotの常駐コストは加算型の所持報酬低減として扱う。成功/正確性報酬を直接減らさず、slot保持に対応する別eventで計上する。
- 追加slot利用に帰属する検証済み失敗の罰だけ、基準罰に微小乗算係数**1.05**を適用する。失敗がなければ失敗罰を発生させない。既存PENALTY_AMPLIFIER/PENALTY_DECAYとの二重計上を避けるため、同一原因・scopeのevent attributionを行う。
- 常駐コストはslot数・保持時間・実測resource footprintに対応させ、初期係数は小さく設定し、実測で校正する。成功報酬、常駐コスト、失敗罰、resource telemetryは別々に保存する。
- 占有率下限と最低待機2 slotはhost contractで保護し、モデルが報酬を避けるために待機余力を破壊できないようにする。

### 19.3 slot間の情報投入
- モデルは追加slotを作るだけでなく、元入力・部分状態・仮説・未解決点・検証依頼・結果schema・制約から必要な情報を選び、任意のpeer slotへ投入できる。
- typed inbox/envelopeにはsource/target slot、parent task、provenance、信頼区分（FACT/OBSERVATION/HYPOTHESIS/INSTRUCTION）、期限、予算、受信/処理/返却状態を持たせる。未検証情報を事実へ昇格させない。
- 固定的なbackground情報置場は作らない。後で使う情報はtyped inbox/queued contextとして保持し、各slot/モデルが必要性・期限・信頼度を判断して取得する。

### 19.4 構築順と学習順を分ける
**構築 (build track) — 最初に実装する経路**
1. slot identity/state、baseline 2・minimum ready 2、bounded dynamic add/remove、drain/cancel/recovery、slot別資源計測。
2. 占有率・context/KV予算制御、typed inbox、重複task/相互待ち/古い情報の誤投入防止。
3. reward ledgerへ追加slotの加算型holding costと失敗時1.05係数を別eventとして接続し、二重計上テスト。
4. Toggle Notebook、Timer、immutable state snapshotを内部primitiveとして実装。
5. 1/2/3+ slot matched workload、race/deadlock/starvation、信頼区分、thermal/resource、復旧を検証。

**学習 (learning track)**
1. build側のtrace schema/evaluator/data splitができたら、固定2 slotのbaseline traceを収集。
2. まずslot数に依存しないtask分割/統合・slot割当・「分散しない」判断をoffline学習する。P1 code/NCMと並行可能。
3. peer-slot APIと占有計測ができた後にslot追加/縮退と占有率選択を個別学習。
4. typed inboxができた後に情報投入/受信/再利用/期限切れ判断を学習。
5. holding costと失敗penalty 1.05を反映したcost-aware policyを学習。
6. 個別制御がholdoutを通過してから統合policyへ進む。

P1 code/NCMと並行可能なのは、共通provenance/holdout/resume/checkpoint lineageを使うoffline trace準備とtask分割/統合学習。slot実体・occupancy accounting・inbox schemaがない間は、slot追加policyをonline runtimeへ接続しない。P4 semantic/evidenceはinboxの信頼区分・観測/仮説分離と基盤を共有するため、schema/evaluatorを並行準備できる。

### 19.5 採用ゲート
- 1 slot集約、2 slot baseline、3+ slot候補をmatched workload/data/model/compute budgetで比較。
- p50/p95 latency、throughput、task quality、failure rate、queue wait、idle ratio、resident memory/KV、thermal/power、holding cost、1.05 penalty attributionを計測。
- 追加slotは品質/遅延/throughput改善が常駐コスト・失敗リスクを上回る場合だけ採用。最低idle 2 slotを保てないresource状態では新規task受入/追加を制限し、安全にdrainする。

これは計画であり、現行DuplexTaskManagerに動的slot追加、minimum ready 2、占有率制御、typed inbox、1.05 penaltyが実装済みという意味ではない。

## 20. Toggle Notebook・Timer・immutable snapshot (2026-11-21)

### 20.1 予定表からON/OFFメモ帳へ
- 内部モデルが持つ予定表を、実行順や期限を必須としない**Toggle Notebook**へ変更する。任意のメモ項目を保持し、各項目を独立してON/OFFできる。
- ONは現在の推論/作業で参照候補にする状態。OFFは参照対象から外すだけで、削除・完了・無効化・TaskTree状態遷移を意味しない。いつでも再度ONにできる。
- 項目はcontent、任意tag、source/provenance、created/updated time、enabled、optional task referenceを持つ。TaskTreeがworkflow lifecycleの唯一の正本で、Notebookはtask status/deadline/schedulerを複製しない。
- 実際に予定として使うとは限らないため、順序・日時・期限を必須化しない。ON/OFF履歴は監査可能にし、OFF項目を勝手に削除しない。

### 20.2 Timer
- 内部モデルが使える基本primitiveとしてelapsed time、deadline、timeout、wait-until、経過時間比較を提供する。
- monotonic clockを使い、wall-clock変更による経過時間の逆行を防ぐ。再起動を跨ぐdeadlineはwall-clock timestampとboot/session identityを併記する。
- Timer自体に外部action起動権限を与えない。待機・期限超過・再評価の判断材料としてモデルが使い、実行はhost scheduler/permissionに従う。

### 20.3 更新されない状態snapshot
- モデルは指定時点のstate snapshotを取得できる。取得後はread-only/immutableで、live stateの更新を反映しない。最新状態が必要なら新しいsnapshotを明示取得する。
- revision、timestamp、component/version、content hash、対象範囲、取得理由を持ち、TaskTree/Workbench/slot/inbox/timer metadata等への参照を束ねる。巨大tensor/binaryはcontent-addressed referenceにする。
- snapshot readでlive stateを変更しない。restoreは別操作・別権限・別検証ゲート。既存TaskTree/Workbench/checkpoint snapshotの責務を置換せず、時点整合したread-only viewを作る薄い層から始める。

### 20.4 実装順
1. Toggle Notebook schema/APIとON/OFF semantics。
2. Timerとmonotonic/restart semantics。
3. immutable composite snapshotとrevision/hash/read-only tests。
4. model contextへ小さな参照を公開し、参照する/しない選択を記録。
5. verified traceからNotebook/Timer/snapshot利用判断を学習。

TaskTreeは実行するworkflow、Toggle Notebookは任意参照メモ、Timerは時間観測、immutable snapshotは状態参照であり、責務を混ぜない。

### P0.5 — モデル主導peer-slot基盤・内部参照primitive（P1学習開始前の優先構築）

P0の認知操作/trace契約を土台に、P1の本格学習へ入る前に次を構築する。P1学習のデータ準備を止めるのではなく、学習中から同格slotを使い、後続の並行学習を実測traceに基づけるための基盤である。

1. foreground/background固定役割をpeer slotへ置換。baseline pool 2、最低idle 2枠（active taskとは別）、bounded add/remove、drain/cancel/recovery。
2. slot占有率・context/KV予算・resource/thermal admissionとtyped inboxを実装。モデルがtask割当と情報投入先を選べるようにする。
3. 常駐holding cost加算と追加slot起因の検証済み失敗penalty x1.05を、成功報酬から分離して既存ledgerへ接続。
4. Toggle Notebook、Timer、immutable state snapshotを内部モデルの基本primitiveとして提供する。TaskTree/Workbenchの責務は複製しない。
5. slot/inbox/occupancy/primitiveのtrace・evaluator・再現性テストを用意し、最低idle 2枠を保ったまま実測する。

P0.5完了前に動的slot拡張policyのonline学習は開始しない。共通trace schema準備、task分割/統合・「分散しない」判断のoffline学習はP1共通data/holdout基盤と並行して先行可能。NCM codec/generatorはP1共通前提成立後に開始し、peer-slot上の実行はP0.5で検証済みの範囲に限る。

## 21. 追加研究トラック統合・全体実行順の再決定 (2026-11-28)

### 21.1 この更新の効力

本節は2026-11-28に追加された独立研究・実装予定8件を、既存の全体計画へ統合した現在の優先順である。旧§6「次に実装する順」と docs/EXECUTION_QUEUE.md の2026-11-21時点のActive項目を、本節の順序で置き換える。

- P0〜P7の全体phaseと既存の完了条件は維持する。新規研究trackのP0/P1等の番号はtrack内の順序であり、DC-M全体のphase番号ではない。
- 単一共有GRU、TaskTree唯一のworkflow lifecycle、Workbenchのtyped memory/evidence、host-owned evaluator・permission・hard limit・rollbackを変更しない。
- 7件はすべて現時点でPLAN ONLY。予定書の追加はコード実装・データ取得・学習・実行・checkpoint昇格の許可や完了を意味しない。
- 各trackの詳細手順・研究根拠・成果物案は個別文書を正本とし、本節では依存関係と全体順だけを定める。

### 21.2 統合対象と役割

| Track | 統合上の役割 | 主な依存 |
|---|---|---|
| [Self-Improvement / Active Learning](2026-11-28_self-improvement-learning-track.md) | Curiosity、Learning Signal、失敗診断、VOC、task curriculumを横断する制御・評価track。独立agent群や第二reward ledgerは作らない | SI-0はsource audit後に開始可能。SI-2はP0 trace、SI-3は安定したholdout probe、SI-5のmodel proposerはP0 protocol readiness |
| [Resource Budget Autonomy](2026-11-28_resource-budget-autonomy-track.md) | 単一backend選択から複数resource budgetとモデル自律的な負荷調整へ移行する横断track。既存Governor/Feedback/Placement/Peer-slot/VOCを再利用する | RB-0/RB-1 auditはSI-0/P6 researchと並行可能。RB-2/RB-3はP0/P0.5契約、RB-4はSI-1/VOC、RB-5はP5→v1.0後 |
| [Coconut](2026-11-28_research-track-coconut-continuous-thought.md) | 同一GRUのcontinuous latent thought feedbackを検証する基本baseline | P1共通data/reproducibility gate、TinyCharGRUのstate/embedding契約 |
| [LaRA-VLA](2026-11-28_research-track-lara-vla-iterative-latent-action.md) | latent stateを離散action proposal前に反復更新するaction-oriented ablation | P0 protocol-capable checkpoint、Action Gateway/trace、Coconut等との共通latent adapter比較 |
| [Latent ECoT](2026-11-28_research-track-latent-ecot-efficiency.md) | explicit reasoningから段階的latentizationへの移行とaction-oriented効率の再現調査 | upstream license/reproducibility audit、Coconut/LaRA baseline。独立moduleを最初から作らない |
| [PEARL](2026-11-28_research-track-pearl-predictive-embedding.md) | 検証済み視覚tool trajectoryの予測表現へのinternalization | P2 visual quality、画像tool trajectory corpus、P0/P1 provenance/evaluator |
| [FlowAgent](2026-11-28_research-track-flowagent-tool-planning.md) | 長期tool taskのstate-conditioned plan prior、引数grounding、replan/stop | P0 protocol/trace、P1 provenance・family split。flow prior前にnon-flow baseline |
| [HMDLM denoising-state reuse](2026-11-15_ncm-semantic-tokenizer-integration.md) §Selective state reuse | dLLM-Cache由来のregion reuse候補管理とSPA-Cache由来の低次元proxy・選択的部分更新を、HMDLMのbidirectional denoising stateへ適応 | P1-HMDLM fixed-schedule baseline後。denoising step・mask pattern・model/tokenizer/labeler revision identityを必須化し、永続cache/restoreはP3 full state bridge後 |
| **ProSeCo — Progressive Self-Correction** | Masked Diffusion Modelにunmaskingと既生成tokenのcorrector学習を追加し、系列全体の反復修正・推論時compute scalingを検証する独立研究候補 | P1共通data/provenance/holdout gate後。通常MDLM・NCMとのmatched comparison。AR backboneやcanonical NCMを置換しない |

### 21.3 重複を避ける統合判断

1. **Self-Improvementは共有制御層として扱う。** LearningRewardLedger、Learning Signal IR、ResourceFeedbackController、CuriosityController、TaskTree、Workbench、VerifiedToolTraceStoreを再利用する。新しいreward ledger、task lifecycle、memory database、resource governorを作らない。ComputeAllowanceは既存の実資源hard limit/telemetryの所有者を確認してから契約化し、報酬残高を実行予算へ読み替えない。
2. **Coconut / LaRA / Latent ECoTは同じlatent-reasoning系の比較群とする。** まずCoconutの最小feedback基線を定義し、LaRAの反復更新をaction proposal課題で比較する。Latent ECoTは段階的latentization・VQ action representationの差分があるかを後から検証する。3方式を同時に積み重ねず、共通adapter・同一GRU・同一holdout・matched computeでablationする。独立した改善が確認できなければ個別moduleは採用しない。
3. **PEARLはlatent thought生成とは別目的。** 既知・閉世界の画像処理だけを対象にし、tool resultの教師はhost/evaluatorが検証したtrajectoryに限定する。最新Web情報・外部DB・曖昧/低信頼/分布外の処理はinternalizeせず、既存tool経路へfallbackする。
4. **FlowAgentはplan priorであり実行権限ではない。** latent planをtool APIへ直結しない。既存Action Gateway、typed proposal、allowlist、host approval、trace、verificationを必ず通す。peer slotで並列subtaskを扱う場合のみP0.5のslot/inbox gateを追加依存とする。初期single-slot評価はP0.5の完了を待つ必要はない。
5. **P1-HMDLMの正本仕様を維持する。** canonical routeはByte/BPE baseline → task-specific priority labeler → joint token/hierarchy corruption → hierarchy-first/token-second reverse sampler → bidirectional denoiser comparisonの順で評価する。BLT-D等の独立byte/diffusion経路は別candidateとして隔離し、HMDLM objectiveと同一視しない。
6. **H-Netの用途を分離する。** BLT-D内のlearned segmentation、P4のByte/BPE segmentation、HMDLMのposition-priority hierarchyを同一機能とみなさない。独立baseline後にのみcomposition/replacementを比較し、情報損失・downstream quality・compute costの改善が確認できた組合せだけを採用する。
7. **ライセンス未確定の外部実装はreference-only。** 特にLatent ECoTとFlowAgentは予定書に記載されたroot licenseの不明/未設定を解消するまでコード・重み・データを取り込まない。PEARL/LaRAのMIT/Apache-2.0表記も、上流vendor・dataset・checkpoint・依存素材を個別確認する。
9. **ProSeCoは独立した修正学習候補として扱う。** ProSeCoはMasked Diffusion Modelのunmasking/correctionを共同学習する方式であり、Medusa型AR speculative decodingやHMDLMのposition-priority masked denoisingと同一視しない。P1共通data/holdout gate後に、HMDLM・通常MDLMと同一task/compute条件で比較する。初期段階は論文・公式実装の再現監査と独立candidate評価に限定し、Native AR/HMDLMへの統合・checkpoint昇格は別途matched ablationを通過した場合のみ。
8. **Resource Budget Autonomyは既存制御層の統合trackとする。** ResourceGovernor/ResourceAwareExecutionController/ResourceFeedbackController/Learning Signal IR/ComputeAllowance/VOC/Peer-slot/PlacementLedger/ResidentMemoryStoreを再利用し、第二のGovernor・reward ledger・placement DBを作らない。ComputeAllowance（task/session total allowance）とResourceBudgetVector（各物理domainの同時利用可能量）を分離する。system-wide pressureとmodel-attributable occupancyを区別し、通常occupancy costはREWARD_DECAYへ局所接続する。model-facing single-backend selectionは目標契約から外すが、低レイヤーのdevice capability/kernel compatibilityは保持する。

### 21.4 更新後の全体クリティカルパス

以下が現在の実行順である。独立trackの調査・データ準備は、明記した依存を満たす範囲で並行できるが、後段の学習・統合を先行させない。

1. **P0 — protocol-capable Native action boundaryを成立させる。**
   - 現行TinyCharGRU checkpointのJSON protocol vocabulary不足を解消するcandidate tokenizer/output-head/checkpoint経路を設計・評価する。
   - schema-valid proposal、Gateway拒否、pending trace、host decision、verification/evidenceの観測可能性を確認する。
   - 通常chat loopの自律tool selection、command、write、Remote実行は別ゲート通過まで凍結する。
2. **P0.5 — peer-slot / internal reference primitivesを構築する。**
   - slot identity/lifecycle、baseline pool 2、active taskとは別のminimum idle 2、bounded add/remove、drain/cancel/recovery。
   - occupancy/context/KV/resource admission、typed inbox、holding costとattributable failure x1.05の分離計上。
   - Toggle Notebook、Timer、immutable composite snapshot。
   - race/deadlock/starvation、stale/trust、restore、thermal/resource、1/2/3+ slot matched-workloadを検証する。
   - P0.5が未完了でも、共通data準備とsingle-slot研究は進められる。動的slot policyのonline学習・並列subtask統合は完了後に限る。
3. **P1共通gate — data/reproducibility foundationを確定する。**
   - source/license/provenance、problem/template/source-family split、independent holdout、manifest/hash、deterministic run identity、interruption/resume equivalence、candidate restore/rollback、resource preflight。
   - 既存dataset/checkpointを上書きせず、候補はrun単位で隔離する。
4. **P1 Code / P1-HMDLM — 比較可能な基線を作る。**
   - Code Stage A baselineとblind generalizationを先に確立し、合格後にB→C→Dへ進む。
   - HMDLMはlabeler→joint corruption→hierarchy head→token head→fixed reverse scheduleの順で段階評価する。
   - BLT-D/H-Net diffusion candidateはcanonical P1-HMDLMとmatched data/computeで比較し、採用/保留/棄却を記録する。いずれもactive checkpointへ自動昇格しない。
   - **NCM selective state reuse（dLLM-Cache × SPA-Cacheの適応研究）**は、上記generatorとfixed-corruption baselineの成立後に開始する。dLLM-Cache由来のconditioning/generated region分離で「何を再利用候補にするか」を管理し、SPA-Cache由来の低次元proxy・level/layer別予算で「どこを更新するか」を決める。Transformer KV cacheをGRU stateへそのまま移植せず、HMDLMのbidirectional masked stateとdenoising-step identityに合わせて再定義する。既存のstate/cache実装を先に監査し、同じbuffer/cache managerを新設しない。
   - 初期段階はrequest/run内のephemeral reuseに限定し、state fingerprint・input/conditioning identity・generation/version・invalidation・full-refresh fallbackを必須にする。永続化・cross-session restoreはP3 full state bridge/restore gateを通過してから。
   - 頻度・recency・意味的重要度は保持/配置優先度に使い、reuse validityとは別スコアにする。proxy判定の計算費用も含め、no-cache/full-refresh/region-cache/proxy-selective-refreshをmatched computeで比較する。
5. **P2 — visual structured learningのmeaningful holdoutを成立させる。**
   - SceneGraph exact/sequence/relationship、未見seed・shape・occlusion、image→structure→render cycleを評価する。
   - PEARLはPEA0のsource/license/task auditを並行可能。PEA1以降のtrajectory corpus・predictor学習はP2 qualityとverified image-tool trajectoryが揃ってから。
6. **P3 — Effective Neuron ↔ Native state bridgeのfull restore/evaluationを閉じる。**
   - typed adapter、version/evidence/rollback、full manifest、component codec、end-to-end restart/restoreを検証する。
7. **P4 — semantic/evidence/demo learningを実証する。**
   - verified source evidence、support/refute/insufficient/conflict/time-sensitive、semantic task holdout、demo snapshot reproductionを評価する。
   - Self-Improvementのfailure lessonはP0 traceとWorkbenchを使って先行prototypeできるが、P4 semantic evidenceとの責務重複を避け、full integrationはこのphaseで行う。
8. **P5 — dynamic activation/topology/MoEをmatched ablationする。**
   - Dense / Effective Neuron / MoE / combinedを同一data/seed/computeで比較し、winnerを自動決定しない。
9. **P5後 — DC-M v1.0 whole-project structure/restore/regression gate。**
   - Active Path固定、ownership map、lineage、rollback、full tests、品質/資源/安全評価。巨大hub分割は個別impact reviewと承認後のみ。
10. **P6 — physical device execution / resource enforcement / OS-enforced isolation。**
    - P5後のv1.0 baselineに対して実CPU/GPU/NPU execution adapter・transfer/sync・ResourceBudgetVector enforcement・OS isolation/quota・adversarial testsを検証する。単一backend選択をモデル向け制御の中心に戻さず、複数resource domainを同時利用できる実行経路を評価する。
    - Resource Budget Autonomy RB-0/RB-1のownership/telemetry auditはSI-0と並行可能。RB-2/RB-3のbudget/model contractはP0/P0.5 APIとの整合後、RB-4のoccupancy costはSI-1 ComputeAllowance/VOC確定後に行う。Burn B0-B2はP1共通gateと並行して先行構築し、GRU統合はP3 state contractに従う。StarPU/DARTS RB-5は必要性が確認された場合のみ後段で扱い、Burnの前提・比較対象にはしない。旧single-backend pathのretirementはRB-7のmatched evaluation/rollback後に限る。
11. **P7 — integrated evaluation/release。**
    - 全task family holdout、quality/latency/resource/security、migration/rollbackを統合評価する。

### 21.5 横断trackの実施順と並行条件

**A. Self-Improvement (SI-0 → SI-6)**
1. SI-0 source-of-truth/reward-path auditを最初に実施する。0:0表示の実consumer、reward/penalty/progress/costのcall path、budgetの実所有者を特定し、既存台帳の意味を変えない。
2. SI-1 ComputeAllowance/VOCはSI-0後。既存host resource manager・telemetry・hard capとの所有境界を確定し、正のVOCなら未消費budgetがあっても進め、負ならbudgetが残っていても止まるpolicyを検証する。
3. SI-2 failure taxonomy/causal diagnosisはP0 verified traceを再利用する。観測事実・仮説・反証test・verified correctionを区別する。
4. SI-3 learnability/LPMはstable probeとfamily-heldoutが確立した後。raw novelty、epistemic/aleatoric uncertainty、learning progress、transfer、costを分離して比較する。
5. SI-4 lesson memoryはWorkbench/specialist memoryを再利用し、SI-2の独立検証を経たlessonのみをFACTまたはtraining candidateへ昇格する。
6. SI-5 Proposer/Guide/Solverはまずoffline candidate generationとhost evaluatorで行う。Native proposer接続はP0 protocol readiness後。自己承認・自己採点のみのPASSは禁止。
7. SI-6は個別ablation・holdout・rollbackが揃った後に統合する。長時間handset trainingやfree-running background workerは前倒ししない。

**B. Latent reasoning / action family**
1. Coconut C0 baseline/state contractとC1 I/O候補をP1共通gate後に実施する。hidden-state continuationだけをCoconutと呼ばない。
2. LaRA LARA0/LARA1のaction contract・explicit baselineはP0後に準備できる。LARA2/LARA3のiterative latent adapterはCoconutと同一GRU/adapter候補を再利用して比較する。
3. Latent ECoT LE0 license/reproducibility auditは先行可能。LE1 task translation以降はCoconut/LaRAの基線後に行い、8-stage curriculum/VQ action tokenizerが追加価値を示す場合だけcandidate化する。
4. No-thought / explicit CoT / Coconut / iterative latent / staged latentを同一holdout・matched computeで比較し、最終task quality・action correctness・latency・memoryを評価する。独立優位がなければ単一の採用経路へ統合または保留する。

**C. PEARL**
1. PEA0 task/license/reproducibility auditと決定的なvisual task選定はP2と並行可能。
2. PEA1 verified expert trajectory corpusは実際のtool operation/result/evaluator/evidenceが存在してから作る。synthetic v3を実trajectoryと偽らない。
3. PEA2 predictor/target・stop-gradient・loss分離・collapse/leakage診断をcandidate-onlyで実装する。
4. PEA3/PEA4はclosed-world visual taskのdownstream qualityが直接改善した場合のみ、対象範囲を限定して採用する。外部freshness依存のtoolは内部化しない。

**D. FlowAgent**
1. FA0 capability/tool/state contract auditはP0と並行できる。
2. FA1 verified trajectory datasetとFA2 direct next-action SFT / retrieval / heuristic / no-tool baselineを先に成立させる。
3. FA3 flow-matching plan priorはFA2 baseline後。短いbounded horizonから開始する。
4. FA4 grounding/execution/replanはAction Gateway・host approval・state revision・verificationを維持して行う。
5. FA5 matched computeのclosed-loop評価後に採用判断する。peer-slot並列化のみP0.5 gateに依存する。

### 21.6 次の短期作業（2026-11-28 source reconciliation後）

1. **P0を最優先で閉じる。** 現行vocab26 checkpointに対するtokenizer/output-head candidate設計、protocol coverage、schema-valid proposal、拒否理由、pending traceを検証する。既存checkpointは保持し、自動昇格しない。
2. **P0.5 buildをP0の契約に接続する。** DuplexTaskManagerをpeer-slotと誤認せず、slot identity/lifecycle・minimum idle 2・typed inbox・occupancy・Notebook/Timer/snapshotの不足を実装単位へ分ける。
3. **SI-0を低負荷で並行実施する。** 0:0表示の実consumer、reward/progress/efficiency/resource cost/budgetの所有者を追跡し、式や台帳を先に変更しない。
4. **P1共通gateを整える。** 現行の数値文字列80/20 task familyからCode/NCMへ飛ばず、source/license/family split/holdout/manifest/resume/restore/resource preflightを先に確立する。
5. **P1-HMDLM比較の正本を確定する。** joint token/hierarchy corruptionとhierarchy-first reverse updateを基準にする。ローカルで作成したBLT-D/H-Net diffusion候補はGitHub mainの対応ファイル・architecture compatibilityを確認するまではlocal experimental扱いとする。
6. **研究trackはauditから開始する。** Coconut/LaRA/Latent ECoT/PEARL/FlowAgentはlicense・task・baseline auditまでを先行可能とし、データ生成・学習・runtime接続は各依存gate後に行う。
7. **P6 task-runtime research（PLAN ONLY）:** StarPU 1.5.0 DARTSのAPI/version/build/licensing/Android portabilityを確認し、DC-M task graph・data locality・ResidentMemoryStore/PlacementLedgerとの統合候補を文書化する。DARTSはdata-aware task ordering/eviction候補であり、ResourceBudgetVectorやmodel autonomyを置き換えない。P5後のv1.0 gate前はdefault-path変更・長時間benchmark・runtime切替を行わない。
8. **Burn段階移行（PLAN ONLY）:** BurnをRust Native MLの長期候補として、既存PyTorch/NumPy/wgpu経路を一括置換せず段階比較する。順序は (a) model/checkpoint/GRU state/数値parity契約の確立、(b) CPU推論の独立prototype、(c) 学習/autodiff/QATの比較、(d) 既存wgpu device/queue共有を含むVulkan経路、(e) attention/MoE/visual等の拡張。各段階で同一weights/data/seedによる品質・再現性・メモリ・速度比較とfallbackを通過した部分だけ昇格する。PyTorchは学習/正解参照として保持し、Burnをdefaultにする前に全対象componentのcheckpoint変換・restore・holdout parityを検証する。
9. **モデル向け実行配置・ResourceState表現（PLAN ONLY）:** model context/decision inputに、論理データIDと実際の所在・実行経路に加えてCPU/GPU/NPU・各memory・transferのResourceBudgetVectorを提示する。device/backendは物理capability/measurementの属性として残すが、モデルに単一backendを選択させるaction fieldを中心にしない。read/write access、size/shape/dtype、resident/pinned状態、generation/version、転送元→先、実測latency/bandwidth、soft budget/hard headroom、burst、confidence/measurement ageをtyped featureとして提示する。モデルはtask分割・並列度・計算粒度・精度・cache/prefetch・常駐/延期等を自律的に決め、Hostは実在性・容量・権限・熱制限・hard ceilingのみを強制する。PlacementLedger/ResidentMemoryStoreを正本として重複台帳を作らない。詳細は[Resource Budget Autonomy](2026-11-28_resource-budget-autonomy-track.md)を参照。
10. **QAT対応の数値表現とbenchmark feedback（PLAN ONLY）:** 現行QAT（chunk-wise staged fake quantization、STE、TQ4 proxy）は浮動小数点のmodel parameterを対象にし、proxy評価は診断用途、現行昇格/配備はfloat master基準であることを維持する。ResourceBudgetVector / telemetry / benchmark数値（RAM/VRAM容量・使用量、transfer latency/bandwidth、compute latency、P50/P95/P99、throughput、quality/error、occupancy cost等）を、単位・scale・range・missing/uncertain状態を明示した正規化/量子化model featureへ変換し、学習時にも同じ境界をfake-quantize + STE等で模擬する。生の計測値・単位・測定条件・標本数・分布は監査用に保持し、丸めた値で正解ラベルやhost hard limitを置換しない。benchmarkは測定済み/推定/未計測を区別し、model-facing compact viewと監査用raw viewを分離する。resource-state feature quantizationはweight/activation QATとは別ablationにする。Burn公式現行docsではQAT未対応とされるため、Burn側で実装・parityが確認できるまでQAT gateを満たした扱いにしない。
11. **推論互換性を満たした後の大規模runtime置換（PLAN ONLY）:** 互換性維持そのものを目的化しない。Qwen系外部モデル（GGUF/IQ4_NL等）の推論経路とNative共有GRUの推論経路が、それぞれ実際にロード・推論・状態復元まで成立し、同一条件の現行経路よりend-to-endで高速かつ品質を維持できるなら、framework / executor / kernel / memory manager / scheduler / backend routerを含む大規模な入れ替えを許容する。既存API・内部データ構造・backend構成への互換shimは、実利用者または移行期間に必要なものだけ残し、互換性のためだけに遅い旧経路を恒久維持しない。
   - Qwen系とGRUは別々に合格判定し、さらに同時常駐・交互実行・並列実行時の干渉も評価する。IQ4_NL等の量子化形式は実際の対象モデル/演算でロードとkernel実行を確認し、形式名だけで対応済みと判断しない。
   - 比較条件はモデル/weights・量子化・入力/context長・batch・出力品質・hardware/backend・warm/cold状態を揃え、startup/load、compute、transfer、sync、end-to-end latency、throughput、P50/P95/P99、peak RAM/VRAM、転送量、電力/thermal sustained behaviorを記録する。転送込みend-to-endの優位を必須とし、kernel単体の速度だけで昇格させない。
   - Qwenは固定評価prompt/holdoutでtask quality・出力破損・長文安定性を、GRUはhidden-state step/cache/full-sequence parity・checkpoint load/restore・holdout qualityを検証する。モデル形式やcheckpointの変換が必要なら変換前後の品質・復元可能性・lineageを確認する。
   - 新経路が品質許容範囲内で一貫して高速、資源効率も改善し、rollback可能なら段階的にdefaultへ昇格できる。条件を満たした範囲では既存実装を広く置換してよく、PyTorch等の旧frameworkをtraining/referenceとして残すことも必須ではない。ただし評価基準・raw benchmark・モデル資産・変換元checkpoint・rollback手段は保持する。
12. **Resource Budget Autonomy（PLAN ONLY）:** [専用track](2026-11-28_resource-budget-autonomy-track.md)に従い、単一backend selectionをCPU/GPU/NPU・memory・transfer等のResourceBudgetVectorへ置き換える。RB-0/RB-1 ownership/attribution auditをSI-0/P6 researchと並行し、RB-2 budget contract、RB-3 model-facing autonomy、RB-4 progressive occupancy cost/VOCをP0/P0.5/SI-1契約に接続する。RB-5 StarPU 1.5 DARTSはP5→v1.0後にdata-locality/out-of-core候補として比較し、モデル予算を上書きしないadapterが成立する場合のみ採用候補にする。RB-6 Burnはstaged migrationへ統合し、公式QAT未対応versionではQAT済みと扱わない。RB-7で新方式のmatched evaluation/rollbackが成立した後だけ旧single-backend selection pathをretireする。すべてPLAN ONLY。

### 21.7 GitHub mainの実装状態照合 (2026-11-28)

以下はGitHub mainの実ファイルとACTIVE_PATH記載を照合したスナップショットであり、ローカルTermux作業ツリーの未同期変更を含むとは限らない。

| 項目 | GitHub mainで確認できた状態 | 判定 |
|---|---|---|
| P0 action protocol | NativeActionDecoderは明示的propose_actionのみ。provider statusはmodel_tool_selection_connected=false、action_execution_enabled=false。現行TinyCharGRU checkpointはvocab26でJSON必須文字が不足しfail-closed | 未完了 |
| Verified trace | VerifiedToolTraceStoreはaccepted + executed + PASS + evidenceを学習適格条件にするが、ACTIVE_PATHではlive model/tool loop未接続・実trace corpus未収集と記録 | 基盤あり、運用未完了 |
| P0.5 peer-slot | DuplexTaskManagerは同一モデルを使うbounded ThreadPoolExecutor。slot identity/state、baseline pool 2 + minimum idle 2、typed inbox、occupancy/KV制御は確認できない | 未完了 |
| P1 data | ACTIVE_PATHの現行active datasetは数値文字列の単一task family（80/20）。外部コードcorpusの採用・独立holdout・本格SFTは未完了 | 共通gate未達 |
| P1-NCM | IterativeRefinementPlannerはgeneric prompt refinement heuristic。HMDLM hierarchy/token heads、joint corruption、reverse samplerはmainに存在しない。HNetLiteは別のbyte-sequence実験 | 未完了 |
| P2 visual | 小規模synthetic smoke/evaluatorは存在するが、meaningful-scale・広いholdout・cycle consistencyは未達 | 未完了 |
| P3 state bridge | CPU cached-generation observerとbridge snapshot primitiveは存在するが、全componentのproduction codecとend-to-end full restore/restartは未完了 | 部分実装 |
| P4 semantic/demo | semantic/evidence/demo primitivesは存在するが、external corpus・SFT・blind holdoutによる性能実証は未完了 | 部分実装 |
| P5 topology | threshold/topology/ablation primitivesは存在するが、実モデル4-way ablationとenergy/thermal評価は未完了 | 部分実装 |
| P6 placement/isolation | compute-side early sliceは存在するが、hardware GPU/NPU dispatch、OS-enforced sandbox、quota/adversarial proofは未完了 | 部分実装 |
| BLT-D/NCM/H-Net diffusion | 直近のローカル作業で作成したとされるファイル群（blt_diffusion.py等）はGitHub mainの指定pathで404。mainへの反映は確認できない | local candidate / main未同期 |

**解釈上の注意:**
- 404はGitHub mainの指定pathにファイルが存在しないことを示す。別branch・別path・Termuxローカル作業ツリーまで不存在と断定しない。
- DuplexTaskManagerのworker数制限やCPUThreadBudget slotはpeer-slot identity/lifecycle/inboxを意味しない。
- IterativeRefinementPlannerの存在をHMDLM model implementationの存在と混同しない。
- この照合は実装・学習の完了を示すものではなく、以後の優先順を誤らないための状態基準である。

**現在の判定:** 6 trackの統合と全体順序の再決定、およびGitHub mainの主要gate状態照合を完了。P0〜P7や各研究trackの実装・学習・昇格を完了したという意味ではない。


---

## 2026-11-28 appendendum — Embedding representation / dimensionality / cuVS

The detailed track is `docs/2026-11-28_embedding-representation-and-cuvs-track.md`.

- **FIRST-CANDIDATE GROUP:** investigate CCE (Clustered Compositional Embeddings) and FBTT-Embedding as distinct embedding-table compression/training candidates. Neither replaces the current dense embedding layer before DC-M-specific quality and resource tests.
- **HIGH PRIORITY / INDEPENDENT TRACK:** investigate NVIDIA cuVS as an optional vector quantization/indexing adapter for compatible NVIDIA CUDA hosts. Its purpose is to provide a model-neutral vector lookup surface across separately versioned representation adapters; it is not an H-Net/HMDLM inference engine and does not make unrelated latent spaces directly comparable.
- **CROSS-CUTTING:** investigate early-capability retention during width expansion, the 2026 Subspace Trap result, low-dimensional readout formation through easy-to-hard curricula, and Nested Dropout / bottleneck methods. Reuse the existing P1-NCM Nested Dropout investigation rather than creating a duplicate.
- These additions are research/scheduling only. Active checkpoints, provider selection, Native model code, H-Net structural path / HMDLM denoising path, and training defaults remain unchanged until their existing promotion gates and the new ablation gates pass.

---

## 2026-11-28 addendum — Representation integrity / collapse / capability-retention gates

**Status: SCHEDULE / RESEARCH PLAN ONLY.** This update adds validation gates to the existing P1-NCM, P1 common learning gate, P4 H-Net interoperability and model-quality evaluation. It does not change active code, runtime/provider selection, tokenizer, checkpoint, training defaults or phase dependencies. Detailed NCM criteria are in `docs/2026-11-15_ncm-semantic-tokenizer-integration.md` §2026-11-28 addendum.

### 21.8.1 (SUPERSEDED) former NCM pre-freeze codec integrity gate

Insert the following gate **between multiscale Residual-VQ codec training and codec freeze**. Codec freeze must not occur until this gate passes.

1. Measure each residual codebook independently: assignment histogram, active-code fraction, dead-code ratio, entropy/perplexity, vector similarity/duplicates, covariance spectrum/effective rank, quantization error, commitment loss, reconstruction error and residual energy.
2. Measure temporal behavior across training and curriculum/data-distribution changes. A healthy aggregate utilization score must not conceal a dead later residual level.
3. Do not enforce uniform code usage by default. Diagnose collapse from under-utilization together with poor feature-space coverage, distortion/reconstruction degradation, effective-rank loss or downstream regression.
4. Establish vanilla nearest-code assignment as the baseline. Compare Wasserstein/optimal-transport distribution matching, EMA/update variants, dead-code reactivation, stochastic-to-deterministic quantization, and whole-codebook/non-stationary update candidates (e.g. SimpleVQ-/NSVQ-/TransVQ-inspired mechanisms) as separate ablations where compatible.
5. Treat each prevention method as a candidate, not a universal guarantee. State theoretical assumptions and finite-sample limitations; compare quality, distortion, stability and resource cost rather than utilization alone.
6. If any residual level fails its predeclared multi-seed/holdout thresholds or shows persistent collapse, keep the codec unfrozen and preserve the failed candidate/report. Do not freeze a known-collapsed codec.
7. Freeze only after per-level health, reconstruction, information retention, deterministic encode/decode replay, version fingerprints and checkpoint restore pass. Record an explicit adopt/reject/defer decision.

This is a gate addition to the canonical route; it does not replace the existing Byte/BPE baseline → codec → freeze → shared-GRU generator → fixed corruption → policy order.

### 21.8.2 (SUPERSEDED) former NCM / P4 — distinguish adjacent collapse modes

Add separate diagnostics; do not collapse them into one “codebook utilization” metric:

- **Codebook collapse:** assignment concentration / dead discrete codes, per residual level.
- **Residual-level collapse:** later levels contribute negligible information or are rarely selected.
- **Representation/dimensional collapse:** nominal width remains but effective rank, covariance spectrum or between-example separability degenerates.
- **H-Net segmentation collapse:** boundary/chunk-length/segmentation-pattern distributions degenerate or harm reconstruction and downstream quality.

For H-Net Byte and byte-level BPE, record boundary rate/entropy, chunk-length distribution, segmentation-pattern frequency, reconstruction fidelity and downstream task quality. Keep Byte/BPE independent baselines before NCM↔H-Net composition. Preserve the existing rule that composition is adopted only when matched ablations show complementary benefit rather than redundant compression or detail loss.

### 21.8.3 P1 common gate — prevent capability forgetting and false promotion

Extend the existing source/license/family split/holdout/manifest/resume/restore gate:

1. Maintain a frozen pre-training reference checkpoint for every continual-training, fine-tuning or distillation candidate.
2. Evaluate **old-capability retention** and **new-capability acquisition** separately on independent task-family/source holdouts. Add unseen-family transfer where relevant.
3. Run the old-capability regression suite before and after every candidate training stage; report per-task/per-family regressions, not only aggregate loss or accuracy.
4. Preserve tokenizer/vocabulary identity, checkpoint lineage, optimizer/RNG state, deterministic resume equivalence, restore and rollback evidence.
5. Rehearsal, mixed-task replay, regularization and distillation constraints are mitigation candidates to ablate, not automatic changes to the canonical curriculum.
6. No promotion from lower validation loss, one aggregate score or one holdout window alone.

### 21.8.4 Quantization — isolate representation loss from training loss

For Qwen and Native candidate checkpoints, retain the full-precision master as the reference and generate each quantized candidate directly from that master. Do not chain lower-precision conversions as the canonical route.

Compare BF16/F16 and each target quantization under matched model, tokenizer, prompts, context, sampling and task sets. Record task correctness, logit divergence/calibration, perplexity where applicable, long-context retention, generation stability, latency, memory and fallback behavior. In particular, IQ4_NL is a lossy execution candidate, not evidence of codebook collapse and not equivalent to the BF16 master. Promotion requires capability-specific quality gates, not file-size or bit-width alone.

### 21.8.5 Memory / retrieval — measure the complete information path

Extend retrieval evaluation to four independently observable stages:

1. canonical source/evidence stored;
2. candidate retrieved and ranked;
3. selected context survives token-budget trimming and is actually injected into the provider;
4. final answer preserves the relevant fact/evidence and its provenance.

Measure recall@k, MRR/nDCG where appropriate, source/evidence coverage, ranking stability, truncation/drop reasons, injected-token coverage and answer/evidence correctness. A stored item missing from retrieval or prompt injection is a retrieval/presentation miss, not model forgetting. Keep Workbench/TaskTree/evidence as canonical state; indexes and compressed context remain derived projections.

### 21.8.6 P3 state restoration — preserve ownership boundaries

Keep provider/runtime state restoration separate from semantic knowledge retention:

- Qwen KV/Gated DeltaNet/convolution state remains owned by llama.cpp unless an explicit supported export/import contract is proven.
- Native GRU hidden state, model weights, tokenizer, optimizer/RNG and Effective Neuron state retain typed/versioned component contracts.
- Adapter existence or a serializable snapshot primitive is not end-to-end restore proof. Require restart/restore tests, state fingerprints, component completeness, output/step parity and rollback.
- Do not transfer Qwen recurrent/KV state directly into Native GRU state or treat a logical placement ledger as physical memory movement.

### 21.8.7 Updated execution order and dependency rules

1. **Now / low-load, before NCM codec training:** add the metrics, manifest fields, per-level reporting and frozen-reference evaluation contract to the P1 candidate configuration/report schema. No active model/checkpoint changes.
2. **P1 common gate:** complete data provenance/family splits/independent holdouts/resume/restore and old-capability regression suite before any substantial NCM or continual-learning run.
3. **P1-NCM codec:** establish Byte and BPE baselines; train candidate codec; run per-level collapse/effective-rank/reconstruction gates; compare prevention ablations; only then freeze.
4. **P1-NCM generator/corruption:** train the shared-GRU-compatible generator against the frozen, integrity-passing codec; evaluate per-level information retention, unseen scales/lengths and fixed-corruption baseline before model-controlled policy.
5. **P4 H-Net interoperability:** independently measure Byte/BPE/H-Net segmentation first; connect to the accepted NCM version only after P1-NCM passes. Keep cross-space alignment explicit.
6. **Quantization:** compare full-precision master and direct quantized candidates independently of codec training; keep IQ4_NL as a measured external-provider format, not the Native master.
7. **Memory/retrieval and P3 restore:** run stored→retrieved→injected→answered coverage tests and provider-specific full restore tests as separate gates; neither is inferred from the other.
8. **Promotion:** every candidate remains isolated and rollbackable. Only promote after multiple seeds/independent holdouts, quality/resource parity and explicit adopt/reject/defer evidence.

### 21.8.8 Completion and evidence boundary

This addendum is complete as a **schedule/documentation update only** when committed. It does not mean the collapse metrics, training gates, quantization comparisons, retrieval coverage tests or full state-restore tests have been implemented or passed. The current Native dense `nn.Embedding` baseline does not itself have a VQ codebook; the new codebook gate applies to the planned Residual-VQ NCM codec and any later codebook-based representation. Existing NCMInferencePath and HNetLite remain separate from a trained NCM codec/generator.


## 22. Unified H-Net × HMDLM / Burn × StarPU-DARTS execution plan (updated 2026-12-09)

Historical H-Net/NCM execution notes: `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md` (superseded for hierarchy generation). Current HMDLM architecture and acceptance: `docs/2026-12-09_hmdlm-integration.md`. Burn/StarPU order remains in its independent execution plan.

### 22.1 H-Net × HMDLM

- H-Net owns dynamic structural segmentation/chunking; HMDLM owns per-position priority labels and masked token denoising. These are distinct axes.
- HMDLM is the direct replacement for the planned NCM learned codec/generator and the former HDLM/HC-DLM/H-CDLM sweep. No Residual-VQ codec or second semantic-cluster hierarchy is retained in the active route.
- Plain HMDLM must pass its own reproduction and data/holdout gates before H-Net composition. H-Net may then wrap or segment the denoiser only as an independently measured ablation.
- H-Net residual/bypass data must not leak target/future tokens into free-generation conditioning. GraphPlan remains the hard dependency owner; HMDLM reveal schedules are soft priorities.
- Detailed acceptance sequence: `docs/2026-12-09_hmdlm-integration.md`.

### 22.2 Burn × StarPU/DARTS replacement boundary

- Burn is a tensor/kernel execution candidate; StarPU/DARTS is a task-DAG/data-locality runtime candidate. They are complementary, not direct substitutes.
- Burn can replace a specific PyTorch/hand-written execution component only after stateful GRU, weight/checkpoint, numerical parity, restore, fallback and matched end-to-end tests.
- StarPU/DARTS can replace or underlay only coarse task/data scheduling after ResourceBudgetVector/model-plan ownership is stable. It must not own Effective Neuron logical IDs, canonical placement state, hard limits or model intent.
- **Burn is constructed first and independently of StarPU:** B0 source/ownership audit immediately; B1 isolated Burn CPU substrate alongside P1 common-data work; B2 operation-level Native ports; B3 shared-GRU state/checkpoint adapter when the P3 state contract is stable; B4 device backends; B5 training/autodiff/quantization; B6 component promotion and rollback. See `docs/2026-11-29_burn-first-native-execution-plan.md`.
- Burn B0-B2 do not require waiting for P5/v1.0/P6 because they do not replace the active runtime, alter checkpoints or enable arbitrary execution. Stateful GRU integration follows its Native state-contract dependency. Default-path replacement, physical placement, OS isolation and unrestricted execution remain behind the applicable P5→v1.0→P6 gates.
- StarPU/DARTS is deferred and optional. No Burn-vs-StarPU comparison is scheduled. Consider StarPU only later if a measured coarse task/data-locality bottleneck remains; it is not a prerequisite for Burn or an owner of model/resource state.

### 22.3 Next actionable work

The current queue's first incomplete gate remains P0 protocol-capable action boundary. Create a separate candidate lineage with required structured-output vocabulary, strict schema/fail-closed tests and pending approval trace; do not mutate current checkpoints or enable execution. After P0 acceptance, implement P0.5 peer-slot foundation, then complete P1 common data/reproducibility gate. SI-0 may proceed in parallel as a low-load source/ownership audit. H-Net composition and Burn/StarPU implementation are not the next task.

This is a schedule/design update only. It does not mean any gate, model, runtime, training run or benchmark is complete.

---

## 23. 2026-12-08 統合学習・表現・推論実行ロードマップ（最新正本更新）

**詳細手順:** `docs/2026-12-02_unified-learning-and-runtime-roadmap.md`。本節は本書の唯一の全体順序・依存ゲートを維持したまま、2026-12-02時点の新しい採否判断を正本へ反映する。これ以前の予定表・個別研究文書に異なる候補や順序が残る場合は、本節と詳細ロードマップを優先し、古い記述は履歴/比較基準として扱う。

### 23.1 表現量子化候補: BSQ / LGQ / LFQ

- P1-NCMのcanonical Residual-VQ baselineを保持し、BSQ / LGQ / LFQを独立したtext-latent quantizer候補として追加する。
- 画像向けの公開結果は候補選定の根拠に限る。画像encoder/decoder重みの移植成功や、少量再学習でのtext品質回復が公開研究で確立したとは扱わない。quantizer moduleの移植とmodality-specific encoder/projection/decoderの適応を分けて検証する。
- 比較はquantizer-only transplant → light adaptation → strong retraining → from-scratchの各条件を分離し、同一text data/model/compute/holdoutで評価する。
- 評価はtext reconstructionだけでなく、semantic/detail retention、UTF-8/Unicode、code/math correctness、NCM downstream quality、per-bit/per-level utilization、effective rank、latency、memory、training costを含める。
- 画像domainの参考: BSQ (ICLR 2025) https://arxiv.org/abs/2406.07548 ; LFQ/MAGVIT-v2 https://arxiv.org/abs/2310.05737 ; LGQ https://arxiv.org/abs/2602.16086 。画像rFID/throughputをtext性能へ外挿しない。

### 23.2 モデル制御compression ratio r

- **default r=16**。対応可能な複数のr値で学習し、モデルが要求/task/品質/資源条件に応じて対応済みrから選択できるpolicyを学習する。
- rの候補値集合はcodec feasibilityとmatched testsで決め、未検証の固定リストを先に規定しない。
- r選択はNCM hierarchy depth/level countとは独立した制御軸とする。rはencode開始前または明示segment境界で選択し、途中変更はrepresentation metadataとstate transitionが定義された場合のみ許す。
- selectorが無い・不確実・unsupported・OODの場合はr=16へfallbackする。学習はverified quality/resource outcomesに基づき、token reductionだけを成功報酬にしない。

### 23.3 階層型DLM候補選定と終端予測の再利用

- Residual-VQ型NCMだけを最終候補と決めず、HDLM / HC-DLM / H-CDLMを含む階層型DLM候補をmatched quality/costで比較する。Residual-VQ codecは比較基準として保持し、採用方式はP1の独立holdout結果で決める。
- 採用後はhierarchy/latent contractをversion固定し、初期runtimeで階層数・latent構造をrequestごとに自由変更しない。必要な可変性は学習・検証済みの範囲に限定する。
- Residual-VQのlevel数、HDLMのsemantic ancestor depth、HC-DLMのcontinuous latent/token feedback、H-CDLMの複数semantic granularityは別の機構であり、同一の「階層数」として扱わない。特にHDLM/HC-DLMがNCMのcoarse-level sequence-length reductionを再現すると仮定せず、各stepのtoken positions/latent lengthと実計算量を測る。
- NCM公式説明のcoarse-to-fine生成は各levelにつきforward evaluationを行うもので、一般的なinput-dependent early-exit controllerが標準搭載されているとは確認できない。
- プロジェクト内の既存終端/十分性予測経路をsource auditし、EOS予測・推論終了予測・追加refinement不要判定のどれかを特定する。EOS headをそのままhierarchy sufficiency predictorとして流用しない。
- 互換性があればenvironment fallbackと接続し、uncertain/OOD/quality failure時は採用済み固定構造へfallbackする。full-step/full-level oracleに対するfalse early-exit、missed improvement、compute saved、tail latencyを測る。

### 23.4 Fast BLT / BLT-S

- Fast Byte Latent Transformerを外部比較候補として追加し、最初のBLT-S実験は**固定k=16**とする。
- 初回評価ではBLT-S k設定・draft/verification policyをfreezeし、model-controlled kやadaptive speculation depthを同時導入しない。
- BLT-Sはlocal decoderでpatch boundaryを越えてdraftし、full BLTでverifyする。greedy decodingでは標準BLT ARと同じ出力を保証する設計。論文ではtask/model別にmemory-bandwidth削減とacceptance rateのtrade-offが報告される。
- BLT-Sは外部byte-level実行候補であり、NCMやNative shared-GRUを自動置換しない。比較はquality・latency・memory bandwidth・rollback・long-contextを揃える。
- Paper: https://arxiv.org/abs/2605.08044

### 23.5 計画・ツール実行: GraphPlan + LLMCompiler + P-ReAct

- GraphPlanを計算器、read-only retrieval/search/file inspection、task dependency、plan、notes/evidence、verification、deferred writesを含む統一plan representationとして採用する。
- LLMCompilerのplanner/task-fetcher/asynchronous parallel executor mechanicsをGraphPlanのexecutorへ移植する。別workflow managerは作らずTaskTree/既存task lifecycleと所有権を整理する。
- rollback/revisionはimmutable revision IDとparent IDを持つversioned tree lineageで表現する。GraphPlan自体はDAG/graphとして保持し、node attempt/evidenceを消さずにrevision treeからrollback/replanする。
- 拡散型のearly dispatchはP-ReActを採用する。standalone serial ReActは実装予定から除去し、必要時のみbenchmark baselineとして残す。CIDは研究参照のみとし、GraphPlan + LLMCompiler + P-ReActを測定した後に具体的な不足が確認された場合だけ再検討する。
- 内部推論中に許可するのは計算・read-only search/retrieval・file inspection・status checks等。file/Git/dataset/checkpoint/runtime等のwrite/mutation toolはhost barrierでblockedとし、plan完了後のcommit boundaryでschema/permission/dependency/budget/approvalを検証してから別phaseとして実行する。
- tool resultはactive denoising token arrayへ直接追記せず、同期境界またはtyped Fact/evidence channelで統合する。
- GraphPlan reference (2026 preprint): https://ssrn.com/abstract=6502119 ; LLMCompiler: https://proceedings.mlr.press/v235/kim24y.html ; P-ReAct: https://arxiv.org/abs/2602.07035

### 23.6 学習データ候補の登録

以下をP1 data provenance/license audit対象へ追加する。リンク登録は採用許可を意味しない。DeepSeek/amenokaku等のmixed licenseはrow/source単位でfilterし、upstream terms・redistribution・commercial useを確認する。NCM datasetsはevaluation assetを含むためholdout contaminationを防ぐ。

- https://huggingface.co/datasets/trjxter/DeepSeek-V4-Flash-0731-Teacher-Distillation-40513x/blob/main/LICENSES.md?code=true
- https://huggingface.co/datasets/Phonsiri/Qwen3.5-Distillation-Dataset/blame/5790602a3778daf547cf15c63ff2846aa907fb79/README.md#1
- https://huggingface.co/datasets/hazyresearch/ncm-datasets
- https://huggingface.co/datasets/HachiML/alpaca_jp_math
- https://openhumanitiesdata.metajnl.com/
- https://huggingface.co/datasets/globis-university/aozorabunko-clean
- https://huggingface.co/datasets/kunishou/amenokaku-code-instruct

### 23.7 ANN index候補: RobustiQ / VBLQ（cuVS独立track）

- RobustiQを既存の独立cuVS/vector-indexing trackへ追加する。これはANN index/search方式であり、P1-NCMのResidual-VQ quantizer候補BSQ/LGQ/LFQとは別軸。NCM codecやresidual-level semanticsを置換しない。
- まずCPU referenceを論文式から構築し、exact search・VLQ・cuVS適合indexと同一vector/recall条件で比較する。memory/evidence等の安定したvector familyを先行対象とし、NCM codebook lookupへの適用はcanonical codec完成後にexact lookupが実測ボトルネックとなった場合だけ検討する。
- VBLQはVQ→LQ→LQの3層indexで、PQ residual encodingとADC query pathを含む。細分化は上位候補選択の誤りを自動回復せず、learned codebook collapseの防止も保証しない。
- GPU最適化はCPU参照とのrecall/結果一致・latency・memory・index build/update/rebuildを測定後に別gateとする。Android/Qualcomm対応を仮定しない。
- 実装難度の暫定推論: CPU reference=中、最適化GPU=高、NCM統合=中〜高（codec/representation identityが安定した後）。詳細は`docs/2026-11-28_embedding-representation-and-cuvs-track.md` §3.1 と `docs/2026-12-02_unified-learning-and-runtime-roadmap.md` §1.5。
- Status: PLAN / RESEARCH CANDIDATE ONLY。コード、training、checkpoint、runtime、active indexは変更しない。

### 23.8 統合手順

1. P0 action boundary/write barrier → P0.5 peer-slot → P1 common data/provenance/holdout/resume/restore gateを維持する。
2. P1でByte/BPE/AR baselineとcanonical NCM residual-VQを確立し、BSQ/LGQ/LFQはResidual-VQ系に限ったquantizer ablationとして比較する。複数rを学習する。
3. HDLM / HC-DLM / H-CDLMを階層型DLM候補として独立比較し、NCM Residual-VQを含む候補群から採用方式を決める。未検証候補を重ねて一つの巨大構成にしない。
4. 採用した固定representation/generator構造とr selectorを学習・評価し、終端/十分性予測はsource audit後に別ablationで接続する。
5. Fast BLT / BLT-S k=16を凍結条件で比較する。H-Net/BLT/NCMの合成は独立ablationとする。
6. GraphPlan + LLMCompiler executor + P-ReAct + revision tree + post-reasoning write phaseを、既存TaskTree/VerifiedToolTraceStore/ResourceBudget/Host Gatewayへ統合する。
7. P2–P7は既存のmaster dependency gatesに従い、品質・resource・restore・rollbackを通過した部品だけを昇格する。

**Status (23.1–23.8):** 正本・予定表の更新のみ。quantizer、r-selector、hierarchy、BLT-S、GraphPlan executor、P-ReAct、モデル重み、checkpoint、active runtime、学習処理は変更・有効化していない。


### 23.9 単一モデルの統合目標と段階的parameter budget（2026-12-08）

**目的:** text/code、自然文理解、小説等の感情・文体表現、画像/動画生成、3Dモデリングを、独立した複数の完成モデルを後段接続する方式ではなく、共通のNative backbone・共有状態・共通latent/representation contractを持つ一つのモデルとして成立させる。モデル間で知識・状態・描画能力が分断される不具合を、後処理で隠すのではなく学習と表現設計の段階で減らす。

- 「単一モデル」は全payloadを一種類のtoken列に押し込む意味ではない。共通backbone/stateを中心に、型付きmodality adapter・decoder/headを同一モデル内に持たせる。adapterは独立した別モデル群として運用せず、共有表現との往復・勾配・checkpoint lineageを検証する。
- **20M初期構築:** text/codeを先行し、コード生成・コード理解・一般文章理解・長文/小説の感情/文体表現の基礎を学習する。まず小規模で学習・再現・評価の成立を確認する段階であり、全機能完成の目標ではない。
- **350M主要到達目標:** 共通backboneの能力を拡張し、2D視覚表現の多様なstyle/domain、リアル調3D、アニメ調3D、幾何/scene/modeling、動画の時間・動き表現を段階的に統合する。各領域は個別品質gateを持つが、同一backboneの相互転移・cross-modal groundingを必須評価に含める。
- **1B上限:** 端末で安定動作することを前提とした総parameter ceiling。1B到達を必須化せず、350M以下で目標を満たすなら拡大しない。上限判定はweightsだけでなくactivation/KV-or-recurrent-state/temporary buffers/modality payload/thermal sustained loadを含む実機peak memory・latency・throughputで行う。training-only modulesとinference-resident modulesのparameter数は別記する。
- 2D/3D/videoの順序は固定せず、データ・codec・decoderの準備状況と共有backboneへの転移利益で決める。ただし2D表現（多様な表現形式）、realistic 3D、anime 3Dを別々の評価familyとして保持し、単一のvisual scoreへ潰さない。
- 色表現をRGB16等の固定3-channel bit depthへ限定しない。linear/nonlinear color encoding、gamut、HDR/range、alpha、色差/輝度、材質/照明の意味を区別し、source fidelityと生成品質を満たす型付き・可変精度表現を比較する。latent widthとpixel/color bit depthは別の設計軸とする。
- 動画は静止画品質の延長として扱わず、時間軸・motion consistency・frame rate/temporal sampling・長時間状態を独立に評価する。3Dはgeometry/topology/material/pose/camera等を混同せず、必要な表現とdecoderを比較する。
- 目標は高速化・軽量化で得た余力を表現/推論品質へ再投資すること。単なるparameter増加ではなく、同一品質時のFLOPs/latency/memoryと同一compute時のqualityを両方測る。

### 23.10 表現幅・潜在次元とモダリティ容量の最適化

- embedding/hidden/latent widthの最適値は他モデルのdimensionをそのままコピーせず、20M/中間規模/350M候補でwidth-depth-head ratioを段階的にsweepし、parameter-matchedとcompute-matchedの両条件で決める。公開モデルの次元数は探索範囲の根拠として参照し、DC-Mの最適値の証拠とはしない。
- nominal dimensionだけで評価せず、effective rank、participation ratio、covariance spectrum、activation/gradient/update per dimension、dimension utilization、cross-modal alignment、old-task retention、新規task gainを記録する。
- 同じ幅でtext/code/2D/3D/video各familyが使う有効部分空間がどう異なるか、共有部分とmodality-specific subspaceの干渉・重複を測る。幅を増やしても新次元が学習されないSubspace Trapと、旧能力が損なわれるcheckpoint-transfer failureを別々に検出する。
- width expansionはfunction-preserving mappingとold-task regression suiteを先に通し、その後に追加次元の学習可能性を検証する。新次元の利用率が低い場合はoptimizer geometry、curriculum、Nested Dropout、readout bottleneck/gradual unfreezingを既存のembedding track内で比較する。
- 受入条件は単一の「最適dimension」ではなく、モデル規模・modality mix・compute budgetごとのPareto領域とする。性能改善が飽和し、memory/latency増加に見合わない幅は採用しない。
- Detailed track: `docs/2026-11-28_embedding-representation-and-cuvs-track.md` §4–5。

**Status:** 2026-12-08時点では設計目標・研究予定のみ。20M/350M/1Bのモデル構築、modality adapter統合、色/動画/3D codec、dimension sweep、checkpoint変更、学習runは本追記では開始していない。


### 23.11 ProSeCo — Progressive Self-Correction candidate (2026-12-08)

**Status: RESEARCH PLAN ONLY.** Add ProSeCo as a separate masked diffusion self-correction candidate. This is not an AR speculative-decoding head, not a replacement for canonical NCM, and not an approved Native runtime change.

- Paper: *Learn from Your Mistakes: Self-Correcting Masked Diffusion Models* (2026): https://arxiv.org/abs/2602.11590
- Official implementation and checkpoints: https://github.com/kuleshov-group/proseco ; project page: https://yair-schiff.github.io/proseco/
- Reproduce the standard MDLM and ProSeCo paths under the P1 common provenance/data/holdout/resume/restore gate. Compare on identical backbone, tokenizer, data exposure, seeds, task families and inference compute.
- Measure correction benefit and correction damage separately: initially correct tokens overwritten incorrectly, initially wrong tokens repaired, final task quality, calibration, diversity, OOD/long-sequence retention, NFE, wall-clock throughput, peak memory and training cost.
- Compare with canonical NCM as a separate architecture family. NCM's residual-VQ levels and parallel coarse-to-fine generation are not ProSeCo-style retroactive token correction. Do not combine them until independent baselines show complementary gains.
- Paper/project reports 8B LLaDA-based SFT results and 2–4× faster sampling regimes versus standard MDM baselines; these are not projections for DC-M's 20M–350M models. Audit upstream license, checkpoint and dataset provenance before importing assets.
- No current model, Native AR path, NCM codec, tokenizer, checkpoint, active runtime or training configuration is changed by this plan.


### 23.12 Knowledge-boundary learning and calibration (2026-12-08)

**Detailed plan:** `docs/2026-12-08_knowledge-boundary-and-calibration-plan.md`.

- Add CRaFT, DTA, CaRL, and KARL as separate research/implementation candidates. They are not active runtime features and do not replace H-Net, NCM, GraphPlan, TaskTree, or existing host controls.
- Keep three boundaries distinct: K = internal knowledge sufficiency; E = evidence sufficiency across memory/history/retrieval; C = current reasoning/tool/compute capability. Do not average them into one confidence score.
- Treat Calibration as a shared probability interface and evaluation requirement, not as another refusal model or a duplicate ledger. Keep answer correctness, evidence sufficiency, and action success as separate targets.
- Reuse SourceReliabilityLedger for verified source reliability, BayesianEvidenceAccumulator for its bounded correlation-aware evidence posterior, VerifiedToolTraceStore/Workbench provenance, TaskTree, and existing checkpoint/evaluation lineage. Relative SFT sample weights and Effective Neuron activation-threshold calibration are not answer-confidence calibration.
- The order is CB-0 schema/ownership audit → CB-1 offline post-hoc calibration baseline → DTA evidence-quadrant evaluation → CRaFT data-flow reproduction → CaRL capability-boundary reproduction → KARL two-stage RL reproduction → later GraphPlan/SRL decision integration. This is a research subtrack and does not reorder global P0–P7 gates.
- No active runtime routing, training, dataset split, reward policy, checkpoint, or model weights are changed by this plan.

**Status:** PLAN ONLY; implementation and empirical benefit remain unverified.


### 23.13 Expanded abstention, peer-prediction and adaptive retrieval research (2026-12-08)

**Detailed plan:** `docs/2026-12-08_knowledge-boundary-and-calibration-plan.md` §§7–8.

- Selected for comparative research: US-Tuning and Abstain-R1. Existing CRaFT, DTA and GRAIT candidates remain selected; reuse the existing K/E/C and calibration plan rather than creating another refusal controller.
- **KnowRL (ACL 2026, `2026.acl-long.1840`) is selected for comparative reproduction**: atomic-fact decomposition and ground-truth verification provide process-level factuality supervision. The separate arXiv 2025 paper *Teaching Language Models to Know What They Know* is not the selected work. Compare KnowRL against KARL/CRaFT without adding a duplicate generic refusal controller.
- TIAR is held as a separate module due overlap with KARL's GRPO abstention training. Retain only as a same-family alternative/ablation for trajectory-informed advantage weighting after reward-contract comparison.
- Truthfulness Despite Weak Supervision is selected as a peer-prediction evaluation/training research track. BTS is selected as a specialized peer-prediction reward candidate within that same track, not a second subsystem. Repeated-expression reduction is an unproven secondary objective; measure it independently rather than attributing it to the BTS paper.
- **SR-RAG is selected for DC-M implementation planning** as the primary multi-source knowledge router: parametric knowledge, H-Net/NCM memory, conversation/history evidence and external retrieval. Reuse existing retrieval, provenance, reliability and resource components; preserve freshness/correlation metadata; allow abstention/clarification when no source is sufficient. This is planned only: no runtime route or network permission is enabled. CONFRAG remains a production/parallel-early-stop comparison candidate; TARG remains a lightweight training-free baseline. Know Before You Fetch remains comparison-only because its latency impact is model-dependent. No duplicate retrieval store or confidence/source ledger is permitted.
- Added `rajpurkar/squad_v2` to `configs/learning_data_sources.json` as candidate-only contextual QA / answerability / abstention data. It is CC BY-SA 4.0 as declared by its Hugging Face card; pin a full immutable revision and audit hashes before acquisition. Validation remains evaluation-only.
- `configs/acquisition_sources.json` remains empty and external `web.http` remains frozen. This catalogue addition does not authorize fetching or training.

**Status:** Research-plan and reference-catalogue updates only. No external dataset was downloaded, no active train/valid/test split changed, no runtime route/permission changed, and no training/checkpoint was modified.


### 23.14 Sequence, memory, inference and model-efficiency candidates (2026-12-09)

**Detailed plan:** `docs/2026-12-09_sequence-memory-inference-candidates.md`.

- **NCM replacement is a real comparison track, not a fixed PHOTON swap.** Preserve canonical Residual-VQ NCM as a reproducible comparator while comparing HDLM first (code-backed discrete semantic hierarchy), HC-DLM (strongest current architecture-fit candidate for shared continuous state/token feedback), and H-CDLM (multi-granularity candidate when reproducible). PHOTON remains a historical adjacent reference/partial-transfer candidate, not the current selected replacement route. H-Net dynamic segmentation remains a distinct axis.
- **Revision-capable and constrained DLM:** add PURL (learned edit/unmask/prediction joint policy), ASRD/Anchor Decoding (one candidate under two names; anchor-guided inference), Rider (rollback-aware KV reuse and rollback filtering), LAVE (CFG lookahead verification for masked intermediate states), and Gram2Token (GPU-native grammar transitions). Evaluate separately before composition; grammar validity is not semantic correctness.
- **RAG/cache/agent systems:** SR-RAG remains the already-selected primary source router (no duplicate registration). Add CacheBlend (selective recomputation for fused document KV), PolyKV (shared asymmetric compressed cache), ForkKV (copy-on-write multi-LoRA KV), thaw (live engine/session snapshot and fork), Launch-Policy (client-side agent admission/checkpoint inheritance), and ELDR (expert-locality decode routing for PD-disaggregated MoE serving). These own different layers and are not one cache subsystem.
- **SSM/memory/continual learning:** add LAMB, HMM, SparseSSM, Inf-SSM, Mamba-CL, Echo (Spectral Koopman associative recall), Raven (sparse-routed memory slots), and DART (decoded attention over recurrent states). Add SASFT as a controllable multilingual code-switching mitigation candidate. Compare HMM/Echo/Raven/DART as distinct memory/recall designs; compare Inf-SSM and Mamba-CL as alternative anti-forgetting methods.
- **Explicit read-write memory:** add Modarressi et al., *MemLLM: Finetuning LLMs to Use An Explicit Read-Write Memory* (TMLR 2025), https://arxiv.org/abs/2404.11672. Treat as a learned memory-access interface reference, not as a replacement for MemoryWorkbench/TaskTree or a synonym for HMM. Reuse existing memory stores and typed provenance; audit the memory API, read/write training traces, write safety and memory lifecycle.
- **Model/toolchain and specialist candidates:** add Axon DSL (portable typed model specification), TENP (structured MoE neuron pruning), NeuronMoE (cross-lingual neuron-guided expert allocation), GS3R (continual task-model merging), and Neural Dual Bounds (certified MAP/JGLP warm starts). Their target layers differ; do not group them as one architecture replacement.
- **Unresolved identifier:** ASSE could not be mapped to a unique SSM/LLM paper or implementation from the acronym alone; hold it until a title, URL, author or repository is supplied.
- **ASSE is unresolved:** no unique matching SSM/LLM paper or repository could be verified from the acronym alone. It is held pending a title, URL, author or repository; no expansion is guessed.
- Reuse existing MemoryWorkbench, TaskTree, ResidentMemoryStore/TieredCognitiveMemory, Context Retrieval, SourceReliabilityLedger, BayesianEvidenceAccumulator, ResourceBudgetVector and checkpoint/restore contracts. No parallel memory manager, retrieval store, resource governor or workflow engine.
- Server-only results (vLLM/PD disaggregation, CUDA, multi-GPU, SSD in-storage processing) do not establish Android/Termux feasibility. Each candidate needs an environment-specific gate.

**Status:** research/implementation planning only. No model architecture, active runtime, checkpoint, weights, training data, permission, or backend was changed.

### 23.15 DiffuMamba-H as an HMDLM denoiser-backbone candidate (2026-12-09)

**Status: RESEARCH PLAN ONLY.** Register DiffuMamba-H as a sequence-denoiser/backbone candidate for HMDLM. It is not a new hierarchy or an active runtime/backend change.

- Paper: *DiffuMamba: High-Throughput Diffusion LMs with Mamba Backbone*, ICML 2026 / PMLR 306: https://proceedings.mlr.press/v306/singh26d.html ; arXiv: https://arxiv.org/abs/2511.15927.
- DiffuMamba-H interleaves bidirectional Mamba and attention layers in a masked-diffusion denoiser. The paper reports up to 4.3× long-sequence inference throughput versus its Transformer diffusion baseline; 8.2× is the separate pure DiffuMamba result. Neither number is a DC-M result.
- First target is **HMDLM + DiffuMamba-H**: preserve HMDLM's task-specific per-position priority labels, joint token/hierarchy corruption, hierarchy-first reverse update, token-conditioned prediction and loss while changing only the denoiser backbone. Compare against HMDLM + bidirectional Transformer and HMDLM + pure bidirectional Mamba.
- DiffuMamba-H supplies the bidirectional denoising backbone; it does not supply the hierarchy labeler or the two prediction heads. Do not assume causal KV reuse or Android/Adreno portability.
- The hybrid attention layers retain attention-dependent sequence costs; record layer ratio, sequence lengths, cache behavior and memory traffic.
- Acceptance: same HMDLM labeler/tokenizer/data/parameter budget/corruption/reveal schedule/denoising steps; compare task quality, per-level calibration, token quality, NFE, wall-clock latency/throughput, peak memory and training cost. Recheck official code availability, license, CUDA dependencies and target-platform operator coverage before importing or porting.
- Current evidence: upstream paper/proceedings only; official implementation repository not confirmed in this audit. No Android/Adreno feasibility or DC-M speedup is established.

### 23.16 HMDLM-first MoE routing and data-mixture candidates (2026-12-09)

**Status: RESEARCH PLAN ONLY.** HMDLM is the planned position-priority masked-diffusion model; MoE routing and corpus selection are evaluated as separate layers.

- Preserve current LatentExpertPool (softmax Top-K + auxiliary load loss) as the native baseline. It is an opt-in TinyCharGRU SFT extension, not the active Qwen dense model and not an HMDLM implementation.
- Add OT-Route (capacity-constrained Sinkhorn assignment), Memory-Aware Routing / MAR (expert-local preference memory), STAR (GHA structure-aware routing subspace), and CoRM (EMA-reference contrastive routing) as independent HMDLM denoiser-MoE gate alternatives. Compare them separately before combinations; track specialization and load balance independently.
- ELDR remains decode-worker/request placement for multi-worker prefill/decode disaggregation, not token-to-expert routing and not a single-device handset optimization.
- DataXman is an offline bilingual data-quality/domain-mixture manager candidate, not a model inference router. Validate its criteria for Japanese/code DC-M data and verify actual artifact releases/terms before use.
- Multi-View MoE remains unresolved because the name is non-unique; do not silently substitute task-specific MVLGeo or another vision MoE paper.
- HMDLM + bidirectional Mamba / DiffuMamba-H is the first architecture path. The generic KVStateCache is not a Transformer K/V cache; HMDLM's changing bidirectional masked states need a separate cache-validity protocol. Mamba/H-Net compatibility is a sequence-mixer interface hypothesis, not proven cache compatibility.
- Source references and unresolved dataset URL are recorded in configs/learning_data_sources.json; details in docs/2026-12-09_sequence-memory-inference-candidates.md.

**No runtime, code, model, checkpoint, data split, acquisition permission or active training route was changed.**

- MobileMoE (arXiv:2605.27358) is a reference for mobile MoE expert granularity/shared experts and smartphone profiling, not a direct HMDLM router. Branch-Train-MiX / BTX (arXiv:2403.07816) is a specialist-expert training/assembly method, not an inference router. Both remain reference-only.

### 23.17 Direct mechanism replacement and OLMo corpus candidates (2026-12-09)

**Status: RESEARCH / ADOPTION PLAN ONLY.** Direct replacement is explicitly permitted and should be considered before additive composition when a better existing mechanism owns the same responsibility.

- Compare same-role mechanisms under matched data, seed, compute and quality/resource constraints. If a candidate passes predeclared quality, latency, memory, stability and portability gates, replace the owning mechanism at its narrow interface; retain the old path only as an isolated comparison/rollback baseline during migration. Do not preserve duplicate active paths or compatibility shims without real callers.
- For HDLM MoE, evaluate CoRM as a direct linear-gate alternative, OT-Route as an assignment/load-balancing replacement, STAR as an alternative structure-aware gate, and MAR as expert-local persistent preference state. Keep them as separate ablations; no composite is assumed superior.
- Register both allenai/olmo-mix-1124 and iliasslasri/tokenized-OLMoE-mix as candidate-only data sources. Their roles, exact declared terms, upstream dependencies, resource requirements and unresolved rights/provenance gates are recorded in configs/learning_data_sources.json and docs/2026-12-09_sequence-memory-inference-candidates.md.
- OLMo-mix-1124 declares ODC-By 1.0 for the collection, lists DCLM-Baseline separately as CC-BY-4.0, and also references Common Crawl Terms of Use. Tokenized-OLMoE-mix shows an Apache-2.0 Hub metadata tag but its card traces contents to upstream OLMoE/Dolma/C4; do not treat that tag as overriding source-specific content rights. Both require immutable revision/hash and attribution/provenance gates before acquisition.
- The 7.48 TB OLMo 2 corpus is a streaming/subset candidate, not a default full download. The 7.38 GB tokenized OLMoE derivative is a small loader/reproduction candidate but has incomplete document-level provenance and a dataset-card scope discrepancy.

**No download, split creation, training, runtime/code integration or acquisition permission was enabled.**

### 23.18 Adaptive thinking, Neuralese translation and evaluator governance (2026-12-12)

**Detailed plan:** `docs/2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md`.

- Add coarse adaptive reasoning budgets: Instant 512/1,024; NoThink 2,048; Short 4,096; Soft Long 16K (automatic default); Hard Long 32K (High Long retained only as a legacy alias); Plen with no fixed logical ceiling but strict host/provider/device ceilings.
- Automatic mode begins at Soft Long and may downshift when sufficient; manual mode exposes the coarse selector. User interruption is authoritative and logged. Separate budget tier, task phase, Decision/Output operation, presentation and execution authority.
- Plen requires an explicit plan and bounded resource contract. Initial targets are 64K/128K; explicit expansions start at 256K and double in stages. Resume intents are scheduler-controlled, cancellable and revalidated; no unbounded self-triggering.
- Neuralese-like internal representation and checkpoint-boundary translation are research/implementation candidates. The translator is independently evaluated for fidelity and evidence linkage; translated explanations are not treated as verbatim hidden reasoning.
- Add a read-only, Decision-only evaluator with isolated reward policy, typed line/range warnings, worst-case analysis and stop/escalation authority. It cannot execute or mutate the work under review.
- Blocking warnings cut side effects. Proposed operations move to a host/OS-enforced sandbox and require explicit approval plus pre-action revalidation.
- API credentials use numbered aliases such as `API-Key015` in model-visible plans/code; a host credential broker resolves secrets at runtime. Actual secrets must not enter prompts, source, traces or logs.
- Validate the AVA-based reward/evaluator branch before activation: placement/arithmetic, success-over-failure ordering, default compatibility, evaluator error costs and reward-gaming resistance.
- This is orthogonal to the existing GraphPlan + LLMCompiler + P-ReAct tool-execution route; do not create a duplicate planner, scheduler, permission system or workflow manager.

**Status: PLAN ONLY.** No adaptive mode, translator, evaluator, sandbox execution, credential injection, reward policy, model weight, active runtime or background scheduler is enabled. Implementation remains subject to existing global P0/P0.5/P1 and host-safety gates.
