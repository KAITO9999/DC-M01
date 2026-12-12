# DC-M横断・置換候補監査（2026-11-28）

> Status: **SOURCE AUDIT / PLAN ONLY**。GitHub mainのコード・設定・予定表を横断し、既存方式への置換候補とモデルへの情報提示／実行側の固定化候補を整理した。runtime・checkpoint・学習設定・provider・backendは変更していない。実測性能は既存記録と外部資料の報告を区別し、本書で新規benchmarkを実施したとは扱わない。

## 0. この文書の役割

- 現在の実装経路・状態所有者・固定費・既存予定をソースコードで照合し、置換先候補と期待効果を一つの監査資料へまとめる。
- 「モデルに渡せば判断が改善する情報」と「実行側が事前計算・固定化すべき情報」を分離する。
- 既存研究を、直接実装候補／機構だけを転用する候補／現在のDC-Mとは互換しない候補に分ける。
- 出典と論文・実装URLは `docs/2026-11-28_research-sources-index.md` に別管理する。

本書はmaster planを自動的に上書きしない。P6 backend/placement作業は既存のP5→v1.0 gateに従う。低負荷のsource audit・独立prototype設計は先行可能だが、default runtime切替や長時間計測を意味しない。

## 1. 調査範囲・証拠の扱い

GitHub mainのrepository treeは640 files、約7.5 MiB。内訳は `src/` 200 files、tests 212 files、docs 91 files。主に次のActive Pathと高依存基盤を重点監査した。

- provider/runtime: `src/agent_runtime.py`, `src/core_runtime/providers.py`, `src/core_runtime/supervisor.py`, `src/ai/external/provider.py`, `src/ai/external/llama_server.py`, `src/ai/external/dcm_memory_runtime.py`, `src/ai/native/provider.py`
- Native inference: `src/ai/native/model.py`, `src/ai/native/numpy_infer.py`, `src/vulkan_gru_backend.py`, `src/vulkan_gru_batch_backend.py`, `native/vulkan_gru_infer.cpp`, `native/vulkan_gru_batch_infer.cpp`
- placement/execution: `src/foundations/compute/workload.py`, `adaptive_scheduler.py`, `placement.py`, `placement_ledger.py`, `resident_memory.py`, `executor.py`, `src/rust_wgpu_executor.py`, `native/dc_m01_core/src/wgpu_backend.rs`, `src/foundations/execution/resource_governor.py`, `resource_runtime.py`
- memory/workflow: `src/foundations/memory/context_retrieval.py`, `context_selection.py`, `workbench.py`, `src/foundations/planning/task_tree.py`, `src/foundations/runtime/context_budget.py`
- design & plans: `docs/ACTIVE_PATH.md`, `BACKEND_EXECUTION_MATRIX.md`, master plan, P6 learning review, architecture audit, resource-budget track, embedding/cuVS track, Coconut/LaRA/Latent ECoT/PEARL/FlowAgent/Self-Improvement tracks.

**証拠区分**
- **コード確認:** GitHub mainの実際の呼び出し・処理・データ構造から確認したこと。
- **研究・公式仕様:** 外部論文・公式docs・upstream実装の説明。DC-M上の実測結果ではない。
- **提案:** 上記を元にした候補。benchmark・parity・端末対応確認の前に実装済みとは扱わない。

ローカルTermuxにだけ存在する未同期変更は、このGitHub main snapshotには含まれない。全640ファイルの全行を逐語的に再監査したという意味ではなく、全体tree・src module inventoryと実際のActive Path／関連高依存経路を追跡した横断監査である。

## 2. 現在の実行経路と責務境界

### 2.1 Qwen外部推論

`configs/runtime.json` は `qwen35-memory` providerを選び、model profileはQwen3.5 0.8B IQ4_NL GGUFとF16 mmprojを指定する。Qwenの実推論は `LlamaServerRunner` が起動する常駐 `llama-server` processをloopback HTTPで呼び出す。モデルロードを通常の各turnでやり直す経路ではない。

server側にはparallel slots、slot state保存、prompt cache、continuous batching、MTP型 speculative decoding等の機能がある。したがって、Qwenの第一候補は独自にGGUF runtimeを作ることではなく、実際のbuild/deviceが持つ既存backend・cache・batch経路を測定して有効利用すること。

QwenのGated DeltaNet/recurrent stateとKV stateは、active external providerではllama.cpp側の内部slot stateとして所有される。DC-Mには既に `src/ai/native/hybrid_state_adapter.py` があり、HuggingFace互換のQwen3.5 cache objectを受けて、layer別conv/recurrent/KV stateをsource dtypeのraw binary + fingerprint/shape/hash manifestとして保存し、MemoryWorkbenchへtyped placement metadataを登録できる。これは実在するstate capture/restoreの足場であり、単なる計画ではない。

ただし、`src/ai/external/provider.py` はこのadapterをimportせず、active `LlamaServerRunner` はloopback HTTP / slot save+restoreを使用する。adapterが受け取るのは互換cache objectであり、llama.cpp内部slot stateを直接取り出して渡す標準接続は確認できない。またWorkbench placementは保存ファイル・metadataの登録であり、PlacementLedger/ResidentMemoryStoreが物理RAM/VRAM/NPU間に状態を移動することと同じではない。したがって次の候補は「Qwen state adapterを新設」ではなく、既存adapterのschema/restore契約をllama.cpp slot-state境界へ接続可能か調査すること。Qwen stateをNative GRU hidden stateと同一視したり、そのままコピー可能と扱わない。

### 2.2 Qwenのmemory/context構築

`DCM01MemoryRuntime.respond()` はprompt、観測画像、過去会話、demonstration、cold memory、WorkBench/TaskTree情報をhost側で集約・選択し、必要ならtool loopやrefinement passを実行してからQwenへ渡す。モデルがDC-Mのメモリ・TaskTree・tool権限そのものを所有している構造ではない。

現状の主要なコスト候補:
1. promptを組み立てた後、token上限に収まるmemory byte budgetを求めるため最大9回のbinary searchを行う。exact tokenizerが有効な場合、候補ごとにtokenizer endpointへ問い合わせる。
2. llama-serverの `count_chat_tokens()` は `/apply-template` と `/tokenize` を別々に呼び出す。したがって、9回の候補検査は最大18 HTTP requests相当のtoken count workになり、base/full countも追加される。
3. memory recallの一部はlexical overlapを使い、Markdown history cache側にはFTS5/BM25 + MMRが別に存在する。用途が同じretrieval段階では共通interfaceと一貫したrank evidenceを検討するが、typed memory・demonstration・workflow stateを単なる全文検索へ置換しない。
4. complexity heuristicが複数passを選ぶと、同じモデルにcoarse/structure/detail/verificationのpromptを渡して追加推論する。多段階化は品質に有効な時だけ使い、pass数の増加自体を品質向上と見なさない。

profileではWorkbench context/outputが無効な設定も確認された。モデルに与える内容は有効なprofileとruntime pathごとに異なる。常にWorkbench全体がQwenへ渡ると仮定しない。

### 2.3 Native shared GRU

`TinyCharGRU` はEmbedding + 単一共有PyTorch GRU + readoutを主軸とし、optionalなattention、visual adapter、MoE等を持つ。通常のGRU-only `generate_cached()` はprefixを一度通してhidden stateを保持し、生成中はtokenごとにEmbedding、GRU step、readoutを呼ぶ。

attention有効時は別のcached attention pathへ分岐する。このpathはGRU hidden state自体を逐次更新する一方、過去の全GRU stateを保持し、各tokenのreadoutにhistory attentionを計算する。したがってGRU-only pathと同じコスト・同じstate semanticsとして扱わない。古いarchitecture auditにある「attention時は毎token prefix全体を再計算」という記述は、現在の `model.py` の実装に対してそのまま現在事実としては使えない。現行pathではstateを逐次更新するが、history attentionの計算が残る。

### 2.4 Native Vulkan GRU

`src/vulkan_gru_backend.py` はcheckpoint fingerprintを基にweightsのderived cacheを更新する。**weight exportが毎回行われるわけではない**。ただし、推論呼出ごとに外部 `vulkan_gru_infer` processを起動する。

`native/vulkan_gru_infer.cpp` は各processの中でVulkan instance/device/queue、weights/hidden/output buffer、descriptor、shader module、compute pipeline、command poolを作成し、推論後に全て破棄する。さらにtoken/prefix処理・generationそれぞれのdispatchでcommand bufferをallocateし、queue submit後に`vkQueueWaitIdle`してから解放する。

これはGPU計算量だけでなく、process launch・device/pipeline初期化・host-visible memory・dispatchごとの同期を含む固定費が発生する根拠である。特に小さなGRUでは、単にGPU kernelを速くするだけでは改善幅が限定される可能性がある。

batch backendも存在するが、1 batch requestごとの外部process起動とVulkan初期化は残る。独立したrequest間のbatchingには価値があるが、同じGRU系列のstepはrecurrent dependencyがあるため、同一sequence内tokenを無条件に並列化できない。

### 2.6 Qwen hybrid state adapterの既存足場

`src/ai/native/hybrid_state_adapter.py` は単なるQwen state計算primitiveではない。cache objectのlayer種別に応じてlinear-attention layerのconv/recurrent state、full-attention layerのkey/value cacheを抽出し、dtype・shape・backend・byte size・SHA-256をmanifestへ記録する。保存はatomic staging directory経由で、restore時にmodel fingerprint・layer layout・各segmentのintegrity・live cacheのshape/dtypeを検証する。各segmentはMemoryWorkbenchへ `QWEN35_STATE_SEGMENT` typed placementとして登録される。

これは状態を**保存・復元・記述**する足場であり、状態をGPUからCPUへ物理移動するdevice schedulerではない。また現在のexternal provider / LlamaServerRunnerがこのcache objectを渡す接続は見つからない。llama.cpp側slot snapshotはversion/model/context/slotに結びつくopaque snapshotであり、両形式の間に直接互換性があるとは仮定しない。接続候補は、llama.cppのslot save/restoreを主経路に残したまま、外部state manifestと整合するmetadata・ownership・recovery transactionを共通化できるか、という範囲から始める。

### 2.5 NumPy CPU GRU

`src/ai/native/numpy_infer.py` はPyTorch checkpointから非pickle NPZへexportし、checkpoint SHAでstale exportを検出する。load時に語彙全体の `embedding × W_ih^T + b_ih` を事前計算し、token stepでは事前計算済みinput gateとhidden projectionを使う。現行sourceにPyTorchとの生成一致/logit差を検査するverify commandもある。

これは既に存在する最適化候補だが、provider標準のCPU inference routeと同一ではない。CPU referenceとしての速度・品質・model config対応範囲を比較し、必要ならNative providerのCPU fallback候補に昇格する。Attention/MoEや拡張parameter等の非対応条件を黙って落とさない。

### 2.6 placement / compute / resource管理

- `WorkloadAwareScheduler.choose()` と `ComputePlacementPlanner.plan()` はworkloadに対して一つのbackendを選ぶ。
- `WorkloadDescriptor` はoperation、FLOPs、input/output bytes、scratch、parallelism、dtype、shape、layout、sparsity、dependency depth、subgraph ID等を持つ。
- しかしデータ個別の場所・read/write access・reuse・lifetime・range等を明示する独立したDataAccessDescriptorは不足している。
- `PlacementLedger` はcanonical owner、generation、dirty ranges、backend version、transfer/sync結果を記録するが、**物理メモリを移動させない**。
- `ResidentMemoryStore` はexecutorのresident bufferを実際に確保・upload・releaseできるが、現状はlogical cognitive memoryのvector bufferが中心で、Qwen KV/GDN stateやNative GRU全モデルstateを汎用的に所有するものではない。
- `ResourceGovernor` はsystem/SoC全体のload・thermal制御を担当する。system usageとDC-M attributable usageは異なる。モデルが提案するresource planとは別にhost hard limitの権限を持たせる。
- `OpenCLExecutor.vector_binary()` はOpenCL context/program/kernelを再利用する一方、各operationごとにinput×2/outputの3 buffersを作成し、upload/readback後に解放する。これはvector math経路の改善候補であり、現状のQwen/GRU neural inference kernelとは別物。
- `rust_wgpu_executor` はpersistent WGPU device/queue・resident vector buffers・vector operation batchingを備えるが、Native GRUの全推論経路を置き換えるものではない。

## 3. 置換・高速化候補（効果順の仮説）

### R0 — Native Vulkan GRUをpersistent inference serviceへ変更

**現状の起因:** per-request subprocess + per-process Vulkan instance/device/buffers/pipeline + per-dispatch command buffer creation + queueWaitIdle。weights cacheは更新時のみのため、主な改善対象は推論プロセスの固定費・同期回数・buffer再利用。

**比較候補:**
1. 最小変更: persistent subprocess/IPC serviceとしてVulkan device/pipeline/weights bufferを保持し、request間で再利用する。
2. 次段階: host-visible mapped bufferを再利用し、token ID・hidden state・logitsの更新箇所だけ転送する。
3. command bufferを再利用または複数dispatchを記録し、token recurrenceに必要なdependency barrierのみを残す。CPUがlogitsを読み次tokenを選ぶ構造はGPU内samplerへ移すか別検討とし、queue idle削除だけで正しい同期が保たれると仮定しない。
4. batch pathでは独立requestを同じdevice/pipelineで並列またはまとめて処理する。batchごとにcontext/KV/hidden stateの分離を保持する。

**良くなる可能性:** launch/initialization overhead、alloc/free、descriptor setup、host synchronization、buffer copyの削減。短いprompt/少token、連続した小requestで特に有効な可能性。

**ゲート:** 同じcheckpoint/weights/tokenizer/greedy settingsでPyTorch CPU・NumPy CPU・現行Vulkan・persistent Vulkan・batch Vulkanを比較。logits・token完全一致、EOS/cycle guard、state isolation、連続request、異常終了時cleanup、cold/warm latency、P50/P95/P99、CPU time、GPU busy time、peak RAM/VRAM、transfer bytes、thermal持続性を測る。実GPU実行が確認できない場合はGPU高速化の結果として扱わない。

### R1 — Qwen IQ4_NLのAdreno OpenCL経路を実測して既存llama.cppを活用

**根拠:** 現在のllama.cpp OpenCL backend documentationはAdreno 840とIQ4_NLをsupport対象としている。これはtarget GPUと量子化typeの組合せが既存backendに存在するという候補根拠である。

**注意:** 文書上のGPU/quant supportとQwen3.5全体の実行可能性は別。Gated DeltaNet、causal conv、full attention、mmproj、sampling、MTP/slot stateが実際にGPUへ配置できるか、CPU fallback混在で転送が増えないかを確認する。

**手順候補:**
1. 使用中のllama.cpp buildのcompile flags・backend一覧・device一覧を記録。
2. IQ4_NL model onlyでtext promptをsmoke testし、実backendとoffloaded layers/operationsを記録。
3. Qwen3.5 hybrid recurrent pathの長短prompt、生成、slot save/restore、mmprojを順に追加。
4. CPU-only / OpenCL / mixed executionを、同じQwen weight・quant・context・samplingで比較。
5. profileで有効な `draft-mtp` も別条件として測り、plain decodingより速いことを確認する。2026-11-22のupstream issueはQwen3.5 hybrid GDNで別方式のdraft-model speculationにstate save/restore・replay負荷が生じた報告であり、DC-MのMTPと同一方式・同一結果とは扱わないが、推測decodeを常に有利と仮定しない根拠になる。
6. 速度が悪い場合はbackendを強制せずAUTO/CPUへ戻す。

**良くなる可能性:** 既存GGUF IQ4_NL資産を変換せず、Adreno GPUで一部/多くの演算を高速化。新しいmodel runtimeへの移行リスクを減らす。

### R2 — NumPyの事前計算GRUをCPU fallback候補として比較

**現状の起因:** NumPy routeはinput projectionを語彙全体で一度だけ計算し、stepごとの再計算を省く。PyTorch routeはtokenごとにembeddingとGRUをdispatchする。

**置換候補:** exact checkpoint export/restoreとlogit parityを通すNumPy routeを、CPU-only fallback / lightweight runnerとして計測する。更にC/C++/Rust fused GRUCellやExecuTorch XNNPACK CPUとmatched benchmarkする。

**良くなる可能性:** Python/PyTorch op dispatchの削減、Torch runtime依存の削減、固定小規模モデルの軽量実行。逆にNumPy BLAS/thread overheadやattention modeでは遅くなる可能性があるため、無条件の置換ではない。

### R3 — Qwen context selectionのtoken count再計算を削減

**現状の起因:** memory byte budgetのbinary searchで、candidate promptを何度も組み立て正確tokenizeしている。tokenizer callはtemplate適用とtokenize endpointを伴う。

**改善案:**
1. immutable system prompt、Workbench static schema、memory record、demonstrationのsource hash別にbyte・概算token metadataをcacheする。
2. 候補選定の初期段階ではbyte/estimated token costでbudgetへ近似fitさせる。
3. 完成promptを一度exact tokenizeし、上限超過時だけ低優先度candidateを削り再countするbounded correctionに変える。
4. prompt template・tokenizer revision・special tokens・image count/vision reserveが変わったらcacheをinvalidateする。
5. chunk個別token countの単純和をexact countとして扱わない。token境界mergeとchat templateがあるため、最終完成promptのexact verificationを残す。

**良くなる可能性:** tokenization HTTP round-trips、prompt再構築、host-side Python workを削減。出典・優先度・安全制約のあるmemory選定は維持する。

### R4 — Retrieval方式の用途別統一

既存のSQLite FTS5/BM25 + MMRはMarkdown history indexで使われている。一方、Qwenの会話メモリ・cold memory・demonstration・Workbench lookupは異なるscorer/schemaを利用する。

**改善案:** shared Retriever interfaceの下に用途別retrieverを実装し、FTS5/BM25・lexical overlap・MMR・demonstration scoreを同じ評価contractで比較する。短い対話履歴では現在のbounded exact scanが安い可能性があるため、大規模indexを先に追加しない。typed evidence、verification、source references、TaskTree lifecycleをfull-text indexへ押し込まない。

**良くなる可能性:** 重複実装とretrieval driftの低減、長期履歴の検索精度・latency測定の統一、source-aware recall。データが少ない段階のSQLite/vector DB全面導入はむしろ固定費が増える。

### R5 — ExecuTorchをAndroid Native GRU deployment候補として評価

**根拠:** Android向けXNNPACK CPU、Vulkan GPU、Qualcomm AI Engine等のbackendと、tensor lifetime/shape/device-aware memory planningが公開されている。model exportで固定memory arenaを計画し、CPUとdevice memoryを分けられる。

**DC-Mでの用途:** Native shared GRUを `.pte` にexportし、XNNPACK CPUをbaselineとして、Vulkan/Qualcomm delegateへのGRUCell/GRU step mappingを調べる。operator partition、hidden state IO、token embedding/readout、visual adapters、checkpoint conversionを個別検証する。各backendで同じgraphにdelegateできない場合は、CPU/GPU間の分割が転送費用に勝つかも測る。

**良くなる可能性:** hand-written Vulkan executable、memory allocation、device dispatchを既存production runtimeに置き換え、model tensor lifetimeに基づくmemory reuseと複数backend deploymentを利用できる可能性。

**互換性リスク:** Android backendがあることはGRU operatorの各delegate対応を証明しない。export/decomposition/backend partitionが通るかを先にprobeする。Qwen GGUF/IQ4_NLをExecuTorchへそのまま移す案とは分ける。

### R6 — Burn / CandleをNative Rust inference候補として比較

- **Burn:** Rust tensor/autodiff/ML framework。現在の公開GRU moduleはunidirectional stateless GRUで、DC-Mの外部hidden-state step APIと直接同じではない。Stateful adapterまたはGRUCell loopが必要。公開quantization docsではQAT非対応、PTQ中心とされるため、現行QAT pipelineの直接代替にしない。
- **Candle:** `GRUState`、`RNN::step`、`seq_init`等のstateful APIがあり、DC-MのGRU hidden-state contractとの比較には適する。ただし同一weight conversion・数値parity・Android Vulkan/Qualcomm deploymentを別途検証する。Burn Candle backendという古い統合案と現在の独立Candle crateを混同しない。

**良くなる可能性:** Python runtimeからRust inference pathへの移行、CPU kernel/allocatorやnative integrationの比較、将来のQwen/Native backend境界の共通化。実行速度やQAT/Android backendの優位を先に仮定しない。

### R7 — model-facing placement/data access featureを拡張

既存 `WorkloadDescriptor` とresource awarenessはモデルに実行状況を見せる基盤である。一方、`PlacementLedger`はlogical stateのtrackingで、物理配置を制御しない。今後のmodel-facing contextは次のように分ける。

**Model-readable state**
- object/data logical IDとmodel/checkpoint/representation version
- actual location: CPU RAM / GPU VRAM / NPU memory / shared-unified memory / SSD backing
- backend/device class、size/shape/dtype、resident/pinned/evictable
- access: read/write/read-write、byte range、reuse count、expected lifetime
- transfer path: source→destination、measured bytes/latency/bandwidth、queue/sync wait
- compute: estimated FLOPs/ops, dependency depth, parallelism, batch size, kernel availability
- per-resource capacity/headroom、soft budget、burst reserve、measurement age/confidence、measured/estimated/unknown/unavailable
- task/subgraph/dependency IDと別taskとのsharing関係

**Model proposals**
- retain / prefetch / evict / pin / move / materialize / tile / batch / split / defer / reuseの候補
- 同時に実行するsubgraph、data localityを優先するtask order、compute/transfer costを比較したplan

**Host-only state**
- hard memory quota、thermal/permission/isolation ceiling、unavailable device、path/FD/handle/secret IDs、host approval、actual allocation/transfer、quality gate。
- modelはproposalのみを出し、Host/ResourceGovernorが存在デバイス・capacity・permission・thermal・generationを再確認してdispatchする。
- 未計測値は0ではなくunknown。Soft budgetとhard limitを同じ数値に丸めて学習させない。

**追加する最小contract候補:** `DataAccessDescriptor` (object ID, read/write/range, size/shape/dtype, reuse, lifetime, sharing, owner version)を既存WorkloadDescriptorに関連付ける。PlacementLedger/ResidentMemoryStoreを正本にし、第二のmemory/placement ledgerを作らない。

### R8 — static memory planning / arenas / fixed-shape preallocation

ExecuTorch memory planner等はtensor shape/lifetimeから必要領域をcompile timeに計画し、固定arenaを再利用する。これはモデルへ毎回「どのbufferに置くか」を判断させるのとは逆の高速化である。

- 固定されたGRU shape・weight・hidden/activation extent・output bufferはmodel versionごとに事前計算/allocateする。
- Qwen GGUF weights・mmproj・quant kernels・llama server processのresident stateを再利用し、idle slot cache・prompt prefix cacheを測る。
- runtimeでは可変部分（input length、batch、slot state、available headroom）のみ更新する。
- shape upper bounds、sequence capacity、batch limit変更時は新しいmemory plan versionを生成し、旧bufferを安全にretireする。

**良くなる可能性:** allocator churn、fragmentation、repeated upload、CPU/device memory copy、startup overheadの削減。モデルが判断する必要がない固定値をpromptへ追加しない。

### R9 — OpenCL/WGPU vector runtimeのbuffer reuse

OpenCL `vector_binary()` はoperation毎に3 buffer確保・upload/readback/releaseを行う。頻度が高いsame-shape vector pipelineにはpersistent buffer/command queue/fused opsを比較する。WGPU Rust executorは既にpersistent device/queue/bufferとbatchingを持つため、まずOpenCLの同目的経路と差分を比べる。

**境界:** これはvector primitiveの改善候補。neural GRUやQwen GGUFに直接転用できるとは限らない。少量FFIでは既存Android auditでRust normal list FFIが遅くなる例もあり、zero-copy/in-place条件で採否を決める。

### R10 — StarPU / DARTSをtask DAGのデータ局所性用に評価

StarPUはtask dependency、heterogeneous scheduling、data transfer/replicationを扱い、DARTSはdata-aware reactive scheduling / out-of-coreを狙う。大きなNative multimodal subgraph、複数device、out-of-core embedding/memory operationsに候補となる。

一方、GRUの1 token stepは前step hidden stateに依存する細粒度taskで、task runtime scheduling overheadが演算量を超えやすい。DARTSをtoken-by-token GRU dispatchやQwen llama-server内部taskへ直接適用する案は保留する。まずsubgraph単位でcompute granularityが十分大きい箇所に限る。

### R11 — Multi-resource allocationはmodel proposal、hard governanceはHost

DRF/Gavelは複数resource種別のfairness/heterogeneous cluster allocationを扱う。DC-MへはCPU/GPU/NPU/RAM/VRAM/transfer/I/O/thermalの独立値を提示する概念として転用可能だが、single handsetの全てをcluster schedulerへ置換するものではない。

現在のResourceGovernorはaggregate utilizationとthermal制御のpolicy ownerとして保持する。modelはsoft budget配分を提案し、resource attribution・hard limits・safety・OS quotaはHostに残す。DRFの単一 dominant share値で質の異なるresourceを全て丸めない。

## 4. モデルに渡すべきもの／実行側で固定すべきもの

| 項目 | モデルへ渡す | 実行側で事前計算・固定 | 理由 |
|---|---|---|---|
| RAM/VRAM/NPU容量 | available/soft budget/unknown/confidence | hard quota・allocation validation | モデルは候補比較、Hostは安全上限 |
| 実メモリ配置 | object ID・location class・generation・residency | buffer handles・actual copy/sync | modelは場所を知るがpointerを直接操作しない |
| Transfer cost | direction/bytes/latency/bandwidth | link/device probingと実測履歴 | modelは移動コスト予測、Hostは実行 |
| Workload | shape/operation/dependency/parallelism/reuse/lifetime | kernel availability・dispatch schema | planと低レイヤ呼び出しを分離 |
| GRU fixed weights | model signature/shape/precision | input projection・packed weights・pipeline | weightが変わらない間は毎token再計算しない |
| GRU hidden state | opaque logical state ID/version・shape | actual tensor/buffer | state continuityはruntimeの正本 |
| Qwen KV/GDN state | context/slot pressure等の要約 | llama.cpp内部state/cache | 外部runtimeが所有するstateを二重管理しない |
| Context budget | token budget/importance/cost | exact tokenizer count・cache invalidate | exact syntaxはruntimeが検証 |
| Multi-pass/refinement | expected value/uncertainty/resource cost | host max passes/deadline | modelは必要性を提案、Hostはbounded |
| Retrieval | query intent/relevance uncertainty | FTS/BM25 index、exact source hash | index保守・source provenanceはHost |
| GPU/NPU capability | capability snapshot/available headroom | backend probe・kernel registry | modelに未存在backendを選ばせない |
| Safety/permission | actionable capability names only | hard deny/approval/isolation/quota | 安全境界を学習表現で代替しない |

**基本原則:** modelに全hardware telemetryを生ログで与えない。単位・range・measurement age・uncertainty付きの compact stateと、監査用raw metricsを別にする。推定値はmeasured値と明確に区別する。モデル向け数値表現の量子化はQAT candidateとして比較するが、hard ceilingや成功ラベルを丸めない。

## 5. 既存研究の互換性区分

### A. 直接的なruntime候補として調査可能

- **llama.cpp OpenCL:** 現行Qwen GGUF/IQ4_NL pathを保ったGPU backend候補。target architectureの全operator coverageを実機で確認。
- **ExecuTorch:** Android Native GRU runner / memory planner candidate。stateful GRU export/delegate supportを先にprobe。
- **Candle:** stateful GRU CPU candidate。checkpoint/weight conversion parityを確認。
- **Burn:** Rust Native inference candidate。stateful adapterとQAT非対応を明記して比較。
- **IREE:** graph compiler/runtimeの比較候補。DC-M GRU export・stateful execution・Android Vulkan deploymentを実証するまでoptional。
- **StarPU/DARTS:** coarse-grained task DAG / multi-device / out-of-core候補。token stepのscheduler置換にはしない。

### B. 研究の機構だけを転用する候補

- **Coconut:** GRU hidden stateを反復更新するlatent thought idea。実装を丸ごと移植せず、同じGRU上のstate feedback候補として評価。P1-NCM codec/generatorを置き換えない。
- **PEARL:** deterministic known visual tasksのtool trajectoryをpredictive embeddingへ内部化する候補。crop/box/SceneGraph等のclosed-world処理から。新鮮なWeb情報・曖昧な外部状態・安全上のactionを内部予測で代用しない。
- **FlowAgent:** verified tool trajectory上のplan prior/stop候補。latent vectorを直接tool APIへ渡さず、既存typed action proposalとhost approvalを維持。
- **LaRA-VLA:** iterative latent action reasoningの評価概念だけを転用。robot DiT action head、continuous coordinate、二重VLM encoderはDC-Mと直接互換しない。
- **Latent ECoT:** staged latentizationとaction-oriented benchmark手順を参照する。MiniVLA/OpenVLA/VQ robot action tokenizerをshared GRUへ一式移植しない。上流repoのroot license未設定とREADME作者報告値の独立性を区別する。
- **Self-Improvement / VOC / learning progress:** modelへcompute追加・探索・stopの判断材料を渡す方向は適合。reward・budget・evaluator所有権の置換にはしない。

### C. 現在のDC-M / target platformと直接互換しない・採用を限定

- **NVIDIA cuVS:** CUDA/NVIDIA向けvector index/quantization。Adreno/AndroidのNative inference backendや汎用embedding space converterではない。将来のNVIDIA PC adapterとして分離。
- **FBTT-Embedding:** 大規模sparse recommendation embedding table向けTensor Train/CUDA extension。小さい現在語彙の `nn.Embedding` 置換やAndroid実装に直結しない。
- **CCE:** Clustered Compositional Embeddingsはlarge categorical embedding tableのcompression/trainability用。現状byte vocabulary（260 base entries、旧active checkpointは26）ではlookup/decompression overheadが利益を上回る可能性。NCM/H-Net codebookが大きくなってから再評価。
- **Robot continuous action interfaces / LIBERO robot trajectories:** 現行DC-M tool schema・host executionとは単位、状態空間、実行環境が違う。task translation前に直接学習/実装しない。
- **Qwen GDN/KV stateをNative GRU hidden stateへ直接転送:** architecture/state math/shape/semanticが違う。representation distillationやpaired adapterを別設計せず、同じstateとして扱えない。
- **Qwen GGUF IQ4_NLをBurn/ExecuTorch等で直接load:** 対象format、quant kernels、hybrid GDN、mmprojを全て対応する保証なし。format conversion後のquality/lineage検証を必要とする別プロジェクトとして扱う。
- **Workbench/TaskTreeをANN/vector databaseで全面置換:** typed evidence/provenance/workflow lifecycleと類似度indexは異なる責務。ANNを導入してもcanonical stateは置換しない。

## 6. 既存予定表への統合方針

1. **P0 / P1 parallel low-load:** Qwen token-budget call count・Native Vulkan startup/sync・NumPy GRU parity・llama.cpp build capabilityのsource/test audit。runtime default変更なし。
2. **P1/P2/P3:** shared GRU checkpoint/state contract、visual input, memory, tool stateのownershipを維持。Qwen hidden stateとGRU hidden stateの直結を行わない。
3. **P5→v1.0後 / P6:** R0 Vulkan persistent runner、R1 Qwen OpenCL、R5 ExecuTorch、R6 Burn/Candleのmatched benchmark。全て同時に置き換えず、Qwen・GRU・memory vector・visual subgraphを分けて評価。
4. **model-facing resource work:** `docs/2026-11-28_resource-budget-autonomy-track.md` のRB-0→RB-7に、DataAccessDescriptor・actual residence・transfer latency・reuse lifetimeを明示的に結びつける。
5. **research source index:** R候補と互換性区分ごとに source ID / URL / evidence limit / license noteを別資料に保持する。

## 7. Benchmark acceptance contract

全候補で最低限、次をrecordする。
- model/checkpoint/tokenizer/quantization/compiler/runtime/device/build revision
- prompt/context length、output length、batch/slot、warm/cold、cache-hit条件
- load/startup、prefill、decode、transfer、sync、end-to-end latency
- throughput、P50/P95/P99、CPU time、GPU/NPU actual dispatch、queue wait
- peak RAM/VRAM/NPU memory、resident bytes、transferred bytes、allocations
- power/energy/thermal sustain、fallback reason、operator partition
- output quality / exact match / logit error / hidden-state parity / restore / repeated-run determinism

Kernelだけの速さでは採用しない。外部providerとNative GRUはモデル目的が違うので無理に同じtaskで比較せず、各モデルの固定holdoutを維持したままruntime単体とend-to-endを分ける。

## 8. 監査で確認した主な既存資産

- Qwen: persistent llama-server, GGUF IQ4_NL, MTP option, prompt cache, parallel slots, opaque slot save/restore, mmproj path, plus separate Qwen35HybridStateAdapter for compatible cache objects (not wired to the llama.cpp provider).
- Native GRU: shared PyTorch GRU, explicit hidden-state `forward_step`, `generate_cached`, NumPy export/input-projection precompute, standalone Vulkan inference, Vulkan batch inference, generation state cache.
- Memory: MemoryWorkbench, TaskTree, FTS5SessionIndex, BM25, MMR, cold history, demonstration store, context budget and compression helpers.
- Compute: WorkloadDescriptor, WorkloadAwareScheduler, WorkloadPerformanceLedger, ComputePlacementPlanner, PlacementLedger, ResidentMemoryStore, ResourceGovernor, resource awareness, OpenCL vector executor, Rust WGPU resident vector executor.
- Learning/research: IterativeRefinementPlanner heuristic, candidate Coconut/LaRA/Latent ECoT/PEARL/FlowAgent, resource budget/VOC, embedding/CCE/FBTT/cuVS plans.

## 9. 未実施・未確認

- Native Vulkan persistent service / command buffer reuse / queue wait reduction: 未実装・未測定。
- Qwen OpenCL on current target build and full Qwen3.5 IQ4_NL + GDN + mmproj dispatch: 未確認。
- NumPy inference as provider CPU fallback / sustained benchmark: 未確認。
- ExecuTorch export of actual TinyCharGRU and XNNPACK/Vulkan/QNN GRU operator coverage: 未確認。
- Burn/Candle full checkpoint conversion + Android deployment: 未確認。
- model-facing DataAccessDescriptor and model-selected placement: 未実装候補。
- Qwen token budget optimization and FTS5 retrieval unification: 未実装候補。
- No code/config/checkpoint/training/provider/backend changes in this audit.


## 2026-11-29 replacement-scope clarification — Burn vs StarPU/DARTS

The candidates must not be treated as alternatives at the same layer:

- Burn targets tensor/kernel execution and may replace a specific PyTorch or hand-written execution component after stateful GRU, weights, numeric parity, checkpoint/restore, fallback and matched end-to-end evaluation.
- StarPU/DARTS targets coarse task-DAG/data scheduling. It may replace/underlay the relevant scheduling portion only after ResourceBudgetVector and model-plan ownership are stable; it does not replace the executor or hard resource governance.
- A composed StarPU CPU codelet invoking Burn CPU is a separate experiment, not an assumed integration. Device interop and Android/Qualcomm support require independent proof.
- Keep current PyTorch/CPU and WorkloadAwareScheduler/ComputePlacementPlanner baselines until P5→v1.0→P6, matched evaluation and rollback pass. No one-token/one-neuron task scheduling.

The detailed sequence is in `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`.