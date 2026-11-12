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

### P1 — Native language/code learning

**目的:** Python / Java / Rustを初期から混合して学び、言語・コード構造の汎化を評価した後、C/C++を導入する。

実装項目:

1. Stage AはPython + Java + Rustを初期から同時混合する。各code fragmentを個別に言語識別し、データ全体/入力単位のbyte proportionを予測対象にする。割合はUTF-8 bytesを基準にし、fragment件数だけの割合と混同しない。
2. Stage BではCとC++を同時に混ぜるが、学習に露出するラベルはCのみ。C++はtrain/valid/testのmodel-visible targetではunknownとして扱い、真の言語は別のevaluation sidecarに隔離する。
3. C++ holdoutは最低20件・未見問題で評価し、課題解決精度とunknownラベル判定の両方が90%以上の場合のみStage Cへ進む。Stage Cで初めてC++ラベルを追加する。これはカリキュラムの解禁条件であって、現在90%を達成したという意味ではない。
4. 各課題はsyntax / API / control-flow / debugging / reading / test design / refactoringへ段階的に拡張。言語識別だけでコード理解達成としない。
5. Webからの練習課題候補はExercismの各language trackとproblem-specificationsを最初の索引候補にする。track単位でライセンスが異なるため、実際に取り込むファイルごとにsource URL / license / hash / version / splitを記録し、未確認ライセンスの本文・testをコピーしない。独自作成・適法な派生問題も併用する。
6. train/valid/testは問題ID・原題・類似テンプレート単位で分離し、同じ問題の言い換えがholdoutに漏れないようにする。難易度は解答精度と誤答の種類を基に少しずつ上げる。
7. write_curriculum_splits()でSFT用JSONLとground-truth language sidecarを分離する。現行train_sft.pyのprompt/completion形式を使い、隠すべきC++真値がSFT側に混入しないようにする。

現状: language_curriculum.pyにStage A/B/C、UTF-8 byte比例、C++ unknown withholding、90%/最低20件の昇格判定、provenance、atomic split writerを追加済み。実際の外部課題データの取り込み、モデル学習、90%達成は未実施。

完了条件: 複数task familyのblind holdoutで解答と説明が安定し、Python/Java/Rust混合およびC/C++のlabel withholdingが再現可能。実行コードの評価はP6の隔離済みrunnerが使えるまでは静的/GPT・host評価に限定する。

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

### P4 — Language understanding / utterance / semantic decomposition / demo learning

**目的:** コードだけでなく自然言語の意図・意味構造・発話を獲得し、デモされた行動過程を再利用可能な記憶へ圧縮する。

言語能力:

1. utterance generation、質問理解、意図/制約抽出、意味単位への分解、曖昧性と前提の検知、要約/説明/応答構成を学習。
2. Web検索で取得した文章を、支持あり / 反証あり / 情報不足 / 複数ソース不一致 / 時点依存に区分。出典・具体的根拠・発行/更新日・確信度・保留を同時に出力する。文章の断定口調だけを真偽ラベルの根拠にしない。
3. 一次情報と二次情報、複数独立ソース、矛盾、古い情報、誘導文・prompt injectionを含む未見資料で汎化を評価。Web本文はuntrusted dataとして扱う。
4. 課題取得→反復解答→外部評価→誤り分類→少し難しい課題、の順に進める。学習素材とblind holdoutのsource/claimを分離する。

Demo learning / process snapshot:

1. 最初はhost/teacherが与える一回の検証済みデモtrace（P0のread-only searchまたはP6の隔離runner内の行動）を提示し、goal / action / observation / result / evidence / state deltaを記録する。隠れたchain-of-thoughtを保存するのではなく、観測可能な操作列・状態変化・根拠を記録する。
2. デモを見たモデルが初回snapshot captureを自発提案できるよう、snapshot proposalを学習候補に追加する。最初の取得はhostがschema・容量・対象scopeを検証し、モデルだけでsnapshot権限を拡張できない。
3. snapshotは全token/全iterationではなく、開始時・重要な判断点・state delta・成功/失敗境界などのeventで取得する。重複snapshotはhash/content/topologyでdeduplicateする。
4. 回答が安定するまでの暫定snapshotを保持し、独立した複数のholdout windowで成功率・再現率・回帰が安定したら、重複状態をconsolidateし有用な少数snapshotを残す。
5. 取得数だけに報酬を与えない。検証済み品質改善をR_qualityとし、予算超過snapshotに R_k = R_quality * exp(-lambda * max(0, k - k_target)) - beta * redundancy - gamma * storage_cost の減衰/費用を適用。実際のlambda/beta/gammaはablationで決め、snapshotがholdoutの改善またはrollback安全性を示した場合だけ正の報酬を与える。
6. 初回snapshotの自発取得はmodel proposalとhost approvalの組で評価し、過剰取得・重複・低情報snapshot・holdout劣化を負の事例として学習する。

現状: demo snapshot retention/utility reward、自然言語能力、web evidence truth/suspicion benchmarkは計画段階。P3のNative state bridgeとP0 traceが揃った後に実装する。

完了条件: 未見のWeb資料で根拠付き判断・保留を行い、デモtraceから再現可能な行動手順を生成し、snapshotのutility/retention/rewardが数値で評価できる。

### P5 — Dynamic activation / topology learning / MoE ablation

**目的:** 活性率・接続・専門性を動的に制御し、必要な計算だけを選ぶ。

実装項目:

1. quality-aware threshold calibration。層/チャネル/タスクごとの閾値を評価。
2. structured sparsity / RigL系を小規模hidden graphで検証し、dense referenceとの品質差を測る。
3. MoEはoptional expert parameter bankとして保持。routing load balance・expert specialization・capacity・latencyを測る。
4. Dense / Effective Neuron / MoE / MoE+Effective Neuronを同一seed・データ・compute budgetで比較。
5. event schedulerとdense fallbackのcutoverを端末・graph規模別に測定し、固定の普遍閾値を主張しない。

現状: LatentExpertPoolは実験的。Effective Neuronの動的topology学習は未実装。

完了条件: task quality・active density・edge visits・wall p50/p95・CPU time・memory traffic・energy/thermalを揃えた比較結果がある。

### P6 — Placement / backend execution / OS-enforced isolation

**目的:** 論理メモリとCPU/GPU/NPU bufferを結び、実測に基づいて実行器を選ぶ。P0の論理隔離を実OS境界へ置き換える。

実装項目:

1. ResidentMemoryStore / TieredCognitiveMemory / ComputePlacementPlannerを再利用し、必要なgeneration/version/dirty-range/transfer ledgerだけ追加。
2. canonical ownerとdevice mirrorを区別し、upload/download/sync完了後にのみmirror versionを更新。
3. GPUはpersistent/tiled recurrent kernel、structured block sparseを候補にする。llvmpipeはGPU性能根拠にしない。
4. NPUはAndroid app/native boundaryでQAIRT/HTP等の実API・shared buffer・permissionを検証。NNAPI reference CPUをNPU実行と呼ばない。
5. backendごとにstartup / compute / transfer / sync / end-to-end / CPU time / memory / power / thermalを測る。
6. sandbox候補はAndroid isolatedProcess Service（別isolated UID・権限を持たないprocess、broker IPC）か、Linux namespaces + seccomp + rlimits/cgroupsを組み合わせたnsjail/bubblewrap等。環境が提供するkernel capability/権限を先に検査し、単一機能の存在だけで安全認定しない。
7. workspace外へのread/write、symlink/path traversal、network、child process、fork bomb、CPU/RAM/time/output/file quota、signal/group cleanup、環境変数漏洩を攻撃テストする。

完了条件: 実backend dispatchが確認されるか、OS隔離外から越えられないこととquotaを実証する。P0の90% code benchmark gateも満たすまで教育用VMの実行権限を開放しない。

### P7 — Integrated evaluation / release gate

- 全task familyの固定holdout・regression suiteを用意。
- model checkpoint / tokenizer / dataset / tool traces / memory snapshots / config / code revisionのlineageを記録。
- quality・latency・resource・securityを別指標として評価。
- active pathとexperimental pathを区分し、未検証を実装済みと表現しない。
- 旧checkpoint/provider/scene schemaからのmigrationとrollbackを検証。

## 4. 依存関係

~~~text
P0 Common action contract / trace / logical Virtual Linux policy
 ├── P1 Code curriculum (Python+Java+Rust → C+C++ blind-label stage)
 └── P2 Visual structured learning (shared GRU)
       └── P3 Effective Neuron ↔ Native state bridge
             └── P4 Natural language / semantic decomposition / demo snapshots
                   ├── P5 Dynamic activation / MoE ablation
                   └── P6 Physical placement / backend / OS isolation
                         └── P7 Integrated evaluation / release
~~~

P2のSceneGraph・synthetic curriculumはP0/P1の完了を待たず並行開発できる。P4のsnapshot learningはP3のstate bridgeとP0のverified traceを依存とする。P0の論理Virtual Linux policyと実際の任意コード実行は別段階であり、後者はP6のOS isolationと90% benchmarkの両方に依存する。

## 5. 現時点の進捗と今回の差分 (2026-11-13)

### 実装・検証済みの足場

- Git初期化: local branch main、initial source-only commit 550ccc1。448 tracked files / 約4.34 MiB。backups/、native build、caches、logs、memory history、checkpoints、model/database filesは.gitignore対象。remoteは未設定。
- Native single-GRU方針、ByteTokenizer、SFT、既存checkpoint lineage。
- P0: NativeActionDecoderをproviderの明示的propose_action経路へ接続。strict schema validation後にpending traceだけを記録する。モデルの自動tool selection・executionはfalse。
- P0: VirtualLinuxPolicyStoreとprovider route virtual_linux_plan / virtual_linux_policyを追加。allowlist defaultとdenylist toggle、unknown/hard-denied/history/path traversal拒否をテスト。executionは常にfalse。
- P0: input language registry = C / C++ / Rust / Shell / Python / Java / JavaScript / TypeScript / WebGPU/WGSL / mcaddon。初回network capabilityはreadonly search only。
- P1: Stage A/B/C multilingual curriculum、UTF-8 byte proportion、C++ hidden label、evaluation sidecar separation、atomic train/valid/test writer。
- P2: SceneGraph schema v2、旧v1 reader、seeded generator、RGB rasterizer、structured target encoder、同一GRU/shared text headのvisual training、masked token/exact sequence evaluation API。
- P2 visual 12 train / 4 validation・3 epoch micro-smoke: validation loss 5.5602→4.7147。小さな合成分布のsmokeであり、広い理解性能の証明ではない。
- Effective Neuron CPU reference / state snapshot / topology validation。
- VerifiedToolTraceStore: only accepted+executed+PASS+evidence traces become training samples。
- TaskTree is the sole MemoryReasoningCore workflow lifecycle; Workbench remains typed memory/evidence/proposal store.

### 未完了・未検証

- Native Action Decoderの通常chat loopからの自律選択。両現行checkpointはvocab26でJSON記号がなくproposal生成不可。単一GRUを保ったtokenizer/output-head拡張と再学習、承認済みaction execution/verification、実trace学習。
- P1: 外部問題dataset収集、実SFT、Python/Java/Rustの混合汎化、C/C++ blind evaluation、90%達成。
- P2: meaningful-scale visual training、広い未見seed評価、image→structure→render cycle consistency。
- P3: Effective NeuronとNative GRU hidden stateの接続、full checkpoint manifest。
- P4: Natural language understanding/utterance/semantic decomposition、Web truth/suspicion benchmark、demo process snapshot learning。
- P5: MoE対Effective Neuronの同条件ablation。
- P6: placement ledger、実GPU/NPU dispatch、OS-enforced sandbox/virtual Linux execution。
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

1. P0: 実測済みのvocab26 checkpointに対し、単一GRUを維持したByteTokenizer/embedding-output-head拡張と再学習を設計・比較。tokenizer migration後にproposal precision / schema-valid rate / rejection reasonを評価してからautomatic model selectionを検討。
2. P1: Exercism等のlicense/provenanceを確認した課題を少量収集し、Stage A mixed datasetをtrain/valid/testに分離してbaseline学習・評価。次にStage B C/C++ blind-label datasetを作る。
3. P2: evaluate_visual_batch()を使用し、seed/shape complexityを増やしたheldout evaluationを実施。cycle consistencyを追加。
4. P0/P6: OS-isolation backend候補をAndroid isolatedProcess / nsjail / bubblewrapで比較し、実環境で外部read/write・network・resource quota・child process containmentを検証できるまでcode executionは無効のまま。
5. P3: Effective Neuron typed memory adapterとfull checkpoint manifest。
6. P4: semantic decomposition・evidence-based truth/suspicion・demo snapshot proposal/retention/reward decay。
7. P5: dynamic activation / topology / MoE ablation。
8. P6: physical placement / backend and OS-enforced execution.
9. P7: integrated benchmark / security / migration / release gate。

各段階でテスト・既存provider・checkpoint互換を検証してから次へ進む。GPU/NPU/PIM・自律実行・自己改変は、実行環境と安全ゲートが満たされるまで設定だけで有効化しない。
