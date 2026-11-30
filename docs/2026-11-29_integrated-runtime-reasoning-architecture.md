# 2026-11-29 — 統合動的実行・推論・記憶再利用アーキテクチャ

> **Status: PLAN ONLY / research and interface alignment.** 本書はBurn × StarPU/DARTS、Effective Neuron、H-Net × Mamba-3 × NCM/RQ-MoE、LRT/DiffuPlan/CID、低解像度キャッシュ・snapshot検索、計算/コード作業委託を一つの責務分離で整理する。実装・学習・checkpoint昇格・provider切替・任意コード実行を許可するものではない。
>
> **Schedule authority:** 全体順序と完了ゲートは `docs/2026-11-13_master-implementation-plan.md`。短期キューは `docs/EXECUTION_QUEUE.md`。詳細研究は各trackと本書に置く。

## 0. 今回の統合で維持する意図・固定条件

1. Native DC-Mの単一共有GRU方針、現行checkpoint/tokenizer契約、Dense baselineを無断で置き換えない。
2. H-Net、NCM、RQ-MoE、Mamba-3は同一機能ではない。個別baselineを測定してから接続する。
3. LRT、DiffuPlan、CIDは推論の異なる層を扱う。最初から全機構を常時重ねない。
4. Effective Neuronのlogical ID/state/topologyと、物理device buffer/workerは分離する。Burnは計算実行候補、StarPU/DARTSはtask/data scheduling候補であり、いずれもEffective Neuronの正本を所有しない。
5. 低解像度キャッシュは探索用の近似表現、snapshotは復元用の不変状態、evidenceは事実の根拠であり、互いに代替させない。
6. モデル内部からのtool accessはtyped intentを発行する経路を指す。Host permission、approval、quota、TaskTree、VerifiedToolTraceStore、実行隔離を迂回するraw API accessではない。
7. 計算委託とコード実行委託は別の権限区分とする。安全な計算・read-only workから開始し、任意コード実行はP6 OS-enforced isolationとblind-code gateの後に限る。
8. 既存ResourceGovernor / ResourceBudgetVector、PlacementLedger / ResidentMemoryStore、TaskTree、MemoryWorkbench、VerifiedToolTraceStoreを再利用し、同じ役割の新しいmanager/ledger/task lifecycleを作らない。

## 1. 統合アーキテクチャと責務

| 層 | 主な候補 | 担当すること | 担当しないこと |
|---|---|---|---|
| 表現・系列処理 | H-Net + Mamba-3 | 動的chunking、階層系列処理、長系列の計算量削減候補 | NCMのResidual-VQや意味コードを自動的に代替しない |
| 潜在表現・粗→細生成 | NCM + RQ-MoE | multiscale residual code、level-wise generation、入力条件に応じた量子化候補 | H-Netのchunk boundary決定やtool workflow管理を代替しない |
| 推論制御 | LRT + DiffuPlan + CID phase 1 | latent refinement、変更箇所選択、思考中の非同期情報要求 | Evidenceの正本、Host permission、実行結果検証を所有しない |
| 記憶再利用 | low-resolution cache + labelled snapshots | 類似状態の候補探索、必要な過去状態の再利用提案 | 近似一致だけで完全状態を復元したり事実認定しない |
| 動的活性・実行 | Effective Neuron + Burn + StarPU/DARTS | active logical subset、計算配置、task unlock、data locality、transfer overlap | 論理Neuron ID、canonical state、Hard budgetを外部schedulerへ移譲しない |
| 作業委託 | TaskTree / peer-slot / approved executor | 計算・検証・sandbox内コード作業の分割、割当、回収 | TaskTreeと競合する別workflowや無制限の常駐agentを作らない |
| 統治・検証 | Host / ResourceBudget / Evidence / VerifiedToolTraceStore | hard limit、permission、source provenance、verification、rollback | モデルの自己評価だけでPASSや実行許可を発行しない |

## 2. H-Net × Mamba-3 × NCM × RQ-MoE

### 2.1 役割を分けた構成仮説

- **H-Net:** 内容・文脈依存のdynamic chunkingと階層Encoder/Main Network/Decoderを提供する。Byteとbyte-level BPEの基準比較を維持する。
- **Mamba-3:** H-Netの系列処理部またはNCM generatorのsequence mixerを置き換える候補。最初はH-NetのMamba-2 encoder/decoder側を個別に置換し、main networkは原構成のまま比較する。Mamba-3 generatorへの置換は別ablationとする。
- **NCM:** multiscale residual VQ-VAEで系列を粗→細の離散code hierarchyにし、levelを順に生成する。各level内のcode位置は並列予測する。
- **RQ-MoE:** residual quantizationのcodebookを入力依存にする候補。NCMの各residual levelへそのまま適用可能と仮定せず、同じstage・同じ情報境界で交換できるadapterを評価する。
  Code importanceはstage/Expert条件付きで評価し、uniqueness・task contribution・merge後のreconstruction loss・conditional utilityを分離する。global low-frequencyだけでdead-code merge/reclaimを決めず、rare specialist codeは必要なら保護/DORMANT保持する。Merge / Split / Share / ReallocateはRQ-MoE routingとは別のablationとして扱う。

これらは直列に全て重ねることが初期目標ではない。H-Netの動的分割とNCMのmultiscale quantizationが同じ情報を二重に圧縮していないか、RQ-MoEがNCMのlevel別残差分布と両立するかを測る。

### 2.2 再現順序

1. **Paper-faithful external reference:** reproduce the original NCM multiscale residual-VQ tokenizer + Transformer generator objective as an isolated, non-resident research baseline, including coarse-to-fine level ordering and parallel prediction of positions within each level. This is a comparison/reproduction reference, not a second Native DC-M main model.
2. **H-Net reference:** 公式H-NetのByte/BPE baseline、dynamic chunking、reconstruction、boundary分布を個別に測る。H-Net Byte/BPE segmentationとNCM interoperabilityの正式な統合評価はmaster plan P4のparallel research trackに属する。P1-NCMではsource/architecture auditや非学習のreference comparisonを先行できるが、P1 data/holdout gateとP4 interop gateを飛び越えない。
3. **H-Net + Mamba-3 encoder/decoder:** H-NetのMamba-2 sequence modulesをMamba-3へ置き換える候補。chunk boundary entropy、chunk length、ratio loss、reconstruction、長系列品質を再校正する。
4. **NCM + Mamba-3 generator:** NCMのTransformer generatorをMamba-3系へ置換する派生候補。これは論文忠実なNCM再現ではなく、NCM objectiveを保ったbackbone adaptationとして別名・別checkpoint lineageで管理する。
5. **NCM + RQ-MoE quantizer:** vanilla residual codebookと同じ入力・residual stage・decoder条件で比較する。Expert routing、code utilization、per-level reconstruction、decode costを記録する。
6. **Composition:** H-Net outputをNCM codecへ渡す構成は、P4のH-Net Byte/BPE segmentation・NCM interoperability baseline後に限り、H-Net-only / NCM-only / compositionを同一データ・計算・品質条件で比較する。H-NetとNCMの二重hierarchyが有用性を示さなければ採用しない。
7. **Native compatibility:** 上記のMamba-3/Transformerを含む実験branchは、現在の単一共有GRU Native mainlineとは別のreference/accelerated trackとして扱う。GRU方針を変える判断は、品質・速度・メモリ・学習費用・実機対応を比較した別decision recordが必要。

### 2.3 NCMのparallelismを壊さない条件

NCMの要点はlevel順の粗→細生成と、同一level内の全position予測を並列に行うこと。一般的なcausal Mamba-3 blockを同一levelのpositionsへそのまま適用すると、position間に逐次依存が入り、NCMのlevel内parallel semanticsが変わる可能性がある。

そのためMamba-3は、(a) level全体のconditioning representationを作る経路、(b) position間の依存を持たないparallel readout、(c)独立block/segment単位の処理、などを分けて検証する。並列性を失った構成を「NCM同等」と扱わない。訓練時のparallel scan可能性と、推論時の全position同時出力は別々に確認する。

### 2.4 必須評価

- Byte / byte-level BPE、H-Net-only、NCM-only、H-Net→NCM、Mamba-3置換、RQ-MoE置換を明確に識別する。
- per-level assignment histogram、active-code fraction、dead-code、perplexity、effective rank、residual energy、quantization/reconstruction error。
- chunk boundary rate/entropy、chunk-length distribution、sequence compression ratio、UTF-8/Unicode・日本語・コードの保持。
- generation correctness、semantic/detail retention、parallel positions per level、forward count、FLOPs、throughput、p50/p95 latency、peak memory。
- tokenizer/codec/generator/checkpoint hash、license、dataset provenance、training token/step budget、resume/restore parity。
- PC/GPU系のupstream実績をAndroid/Adrenoへ外挿しない。Mamba-3のbuild・device・kernel supportはtargetごとにprobeする。

## 3. 推論制御：LRT → DiffuPlan → CID phase 1

### 3.1 機能分担

- **LRT (Latent Recurrent Thoughts):** base latentを反復的にbounded residual refinementする。DC-M Nativeへ適用する場合は、同じ共有GRUのstate/updateを再利用するadaptationを第一候補とし、独立したsecond resident reasonerを追加しない。原論文構成のfaithful reproductionとは区別する。
  LRTは既存のCoconut / LaRA / Latent ECoT系latent-reasoning trackへ無条件に積み重ねず、同じ課題・品質・compute予算で代替方式として比較する。NCM→LRTも独立ablationとし、二重の反復refinementを常時併用しない。
- **DiffuPlan:** 新しいFactや制約によって変更が必要になったplan/thought領域を選び、影響範囲だけを再構成する候補。TaskTreeの正式workflow状態を直接上書きせず、revision proposalとして扱う。
- **CID phase 1:** 内部推論中にtyped information requestを発行し、read-only toolが実行されている間も推論を継続する候補。結果はFact/evidenceとして戻し、関連stateのrevisionを促す。
- **AP-MDM:** 任意位置のunmask/remask/insert/deleteを行うthought-state editor候補として残すが、今回の第一構成には必須化しない。NCM/H-Netの表現機構やTaskTreeを置換しない。

### 3.2 段階導入

1. explicit reasoningと現行Native/外部providerのbaselineを保存する。
2. LRT型latent refinementを単独で比較。推論反復数、residual norm、停止判断、品質/費用を測る。
3. DiffuPlan型revision targetingを追加し、変更対象node・依存範囲・不要な再計算を測る。
4. CID phase 1をread-only search/retrievalなどから追加。推論時間とtool waitの重複、情報到着後のrevisionを測る。
5. LRT + DiffuPlan + CID compositionを比較。過剰revision、stale result、tool call増加、latent driftがあれば分離・rollbackする。

### 3.3 内部tool accessの契約

- モデルが生成するのはtyped ToolIntent（目的、必要情報、query/arguments候補、期限、想定価値、resource estimate）であり、raw host API handleやpermission tokenではない。
- TaskTreeがworkflow/dependencyの正本、VerifiedToolTraceStoreがproposal/host decision/result/verifier/evidenceの正本、MemoryWorkbenchがtyped evidenceの正本。
- CIDの初期段階はread-only toolのみ。外部書込み、削除、コマンド実行、任意コード実行は別のHost approvalと隔離要件を満たすまで無効。
- Fact / Thought / Displayを論理的に分離する。内部hidden thoughtを逐語保存せず、観測可能なtool request、state revision、result、evidence、verificationを記録する。
- toolが失敗・遅延・返答なしの場合、結果をFactとして採用せず、bounded wait / cancel / retry / local fallbackを行う。

## 4. 低解像度キャッシュとlabelled snapshot similarity recall

### 4.1 役割分離

1. **Low-resolution cache/index:** full stateから作った低次元embedding、coarse signature、短い要約、label metadataを格納する探索用の派生物。低精度・近似であり、canonical memory/evidenceではない。
2. **Snapshot:** 重要な判断点・state delta・成功/失敗境界で取得するimmutable point-in-time state。topology/version/fingerprint付きで、復元・rollbackのための完全性を持つ。
3. **Typed evidence:** 出典、観測事実、検証、信頼度、時点を保持する正本。低解像度化・類似度計算によって事実を変えない。

既存dLLM-Cache/SPA-Cache adaptationはNCMのregion reuse/partial refresh候補として維持する。本節のlow-resolution cacheは類似snapshotの探索候補であり、別のcache managerやretrieverを新設せず、既存Retriever / MemoryWorkbench / ResidentMemoryStoreの契約へ追加する。

### 4.2 Snapshot label schema候補

各snapshotは少なくとも以下を持つ。labelは検索の絞り込み・説明・保護に使い、単一scoreに早期圧縮しない。

- kind / modality / task family / subtask / context scope
- representation level / H-Net chunk or NCM residual level / Effective Neuron topology fingerprint
- model、checkpoint、tokenizer、schema、conditioning、source/evidence fingerprint
- intent、preconditions、postconditions、state delta、success/failure/unknown
- confidence、verification status、source lineage、time/revision
- measured utility、reuse outcome、storage/restore cost、compute cost
- multidimensional importance: representational uniqueness、task contribution、merge/reconstruction loss、conditional utility、temporal stability
- provisional tier: S core-protected / A conditional-protected / B normal / C redundancy candidate / D dormant-retained

Importance axesは個別保持し、低頻度だけでS/AをC/Dへ降格しない。Cへの統合候補化には長期低利用、近似候補、条件付き利用の欠落なし、統合後の再構成/タスク損失許容、復元可能性を全て確認する。DORMANTは削除ではない。

### 4.3 Similarity invocationの二段階

1. low-resolution queryで候補を広く探す。task/modality/representation/schema等のlabelで候補を制約し、importance/utility/recency/costをranking featureとして扱う。
2. 候補snapshotをfull-resolution descriptorで精査し、source lineage、state version、topology、conditioning、pre/postcondition、model/checkpoint fingerprintを検証する。
3. 類似しているだけなら「参考記憶候補」として提示する。状態復元・実行再開に使うのは互換性とintegrityが完全に検証できた場合だけ。
4. 同一タスクでもstate identityが違えば別状態。unknown/stale/incompatibleはreuseではなくrefreshまたはfull recomputationへfallbackする。
5. reuse / partial refresh / full refreshの判断、候補順位、却下理由、最終utilityを記録し、検索精度と誤復元率を独立に評価する。

### 4.4 Snapshot・cacheの取得/保持基準

- snapshotは全token/全iterationでなく、開始時、判断点、重要なstate delta、成功/失敗境界で取得する。
- low-resolution indexはsnapshotから再生成可能にし、hash/version不一致時は破棄・再作成できる。
- retention/placement、reuse validity、refresh scopeを別々に評価する。frequencyは保持候補の一要素であり、state validityの証拠ではない。
- 永続snapshotの統合・alias・圧縮でcanonical IDを再利用しない。参照更新/rollback計画と旧ID→new ID mapを保存する。
- P3 full state bridge前はrequest/run-local ephemeral cacheから始める。persistent restoreはP3 snapshot manifest / restart / rollback gate後。

## 5. Effective Neuron activation/placement × Burn (StarPU/DARTS deferred)

### 5.1 部分決定論的な動的割当

**Deterministic control plane**
- logical neuron IDs、topology/schema fingerprint、canonical state owner、generation/version、dirty range。
- Host hard ceilings、permission、device availability、ResourceBudget、memory safety、fallback条件。
- stable tie-break、seed、state preconditions、採択したlogical planの再現可能な記録。
- state restore / rollback transactionとintegrity。

**Adaptive execution plane**
- 入力・task・uncertaintyに応じたactive neuron/group/frontierの選択。
- 適格なdevice/workerの範囲内でのcoarse task placement、task unlock順、prefetch/transfer overlap、future-use-aware eviction。
- event/sparse executionとdense fallbackの選択、batch/granularity、pause/defer。
- model proposalとruntime observationに応じたsoft budgetの範囲内の再配分。

「決定論的」は固定配置を意味しない。固定seed・同一state・同一policy/telemetry fixtureに対して論理的なactivation/placement proposalと選択理由をreplay可能にする。OS schedulerや並行workerの実時間順序まで常にbitwise再現できるとは仮定しない。

### 5.2 BurnとStarPU/DARTSの担当

- **Burn:** DC-Mの先行構築対象。tensor/kernel execution、CPU/GPU等のbackend、Rust native inferenceを担当する。まずCPU substrateと安定したNative operationを構築し、GRU hidden-state step/checkpoint adapterはP3 state contract後に接続する。BurnのDevice選択を上位model policyへ露出しない。QATはtarget versionで実装・検証されるまで未対応扱いを維持する。
- **Effective Neuron:** logical state / topology / activation planの正本。選択されたneuron groupやsubgraphをBurn側のoperationへ投影し、実行結果をstate versionへ反映する。
- **StarPU/DARTS:** optional deferred task/data scheduling layer。Burnと比較する対象ではなく、Burnの構築・利用に必須でもない。後日coarse task scheduling/data localityの実測ボトルネックが残った場合だけ検討する。

Python execution pathは移行中のcorrectness oracle/fallbackとして維持し、componentごとにBurnへ移行する。Burn Vulkan/wgpuの実device interop、transfer/syncの所有権は独立したcompatibility gateを通す。

### 5.3 粒度・実行制約

- 1 neuron単位・1 token単位のStarPU task化は初期候補から除外する。GRUの逐次hidden-state依存を保持し、十分に大きなneuron group、NCM level、multimodal subgraph、embedding/memory batchをcodelet候補にする。
- DARTS worker placementはResourceBudgetで許されたworker/device/domain内だけに限定する。model planを別deviceへ勝手に変更したり、hard ceilingを越えない。
- logical ID / generation / canonical ownerはDC-M側に置き、StarPU data handleはadapterの一時的physical mappingとする。二重canonical ledgerを作らない。
- CPU referenceとdense parityを維持し、device mirrorはupload/download/sync完了後にversionを進める。stale mirrorやpartial transferはfallback/rollbackする。
- Android/Qualcomm NPU、Adreno、Vulkan/wgpu対応を前提にしない。初期proofはPC/Linuxでよいが、実際のtarget platformとの移植性は別途判定する。

### 5.4 統合順序と採否

1. Burn B0: existing source/call path/ownership audit。
2. Burn B1: isolated CPU substrate and deterministic tensor fixtures, alongside P1 common data work。
3. Burn B2: port stable Native operations one at a time; Python remains correctness oracle/fallback。
4. Burn B3: connect stateful shared GRU only after the P3 Native state/checkpoint bridge is stable。
5. Burn B4-B5: add device backends and training/autodiff/quantization one at a time, gated by actual backend/version support。
6. Burn B6: promote components individually after parity, restore, resource and end-to-end acceptance; default-path replacement remains behind P5→v1.0→P6。
7. StarPU/DARTS is deferred and optional; no Burn-vs-StarPU comparison. Consider it only if later measurements show a coarse task/data-locality bottleneck.
8. Effective Neuron/MoE ablations remain their own model-quality study and are not prerequisites for building Burn.

## 6. 計算・コード作業の委託とfallback learning

### 6.1 委託単位

モデルが提案する作業は、自由文ではなくbounded work descriptorへ変換する。

- task ID / parent dependency / input hash / immutable input reference
- operation class: safe calculation / static analysis / read-only retrieval / bounded test / isolated code execution
- expected output schema / acceptance tests / independent verifier
- estimated compute, memory, transfer, deadline, retry bound
- required capability / permission class / data sensitivity / workspace boundary
- result artifact hash / execution provenance / verifier result / resource cost

TaskTreeをworkflow正本、Peer-slotを利用可能な場合の実行worker管理、VerifiedToolTraceStoreを実行・verification trace、ResourceBudgetをadmissionの正本にする。

### 6.2 委託と自己実行の選択

- 小さく決定論的で低コストの計算は、まず既存safe calculator等のlocal pathと比較する。
- 長時間・大規模・並列性が高い計算、実機で重いcode/testは、適格worker・費用・queue delay・verification可能性が揃う場合に委託候補とする。
- code executionはstatic inspectionとtest designを先行させる。任意コードの実行はP6 OS isolation / quota / cleanup / network policy / blind-code benchmark gateを通過したrunnerだけ。
- 委託結果は独立validatorが検証し、モデルの受信だけで成功扱いしない。書込み系actionはidempotency・approval・rollbackを要求する。

### 6.3 Fallbackと学習

Fallback条件にはworker unavailable、queue/deadline超過、resource budget不足、timeout、schema invalid、test failure、stale environment、evidence不足を含める。

1. 同一作業の重複side effectを防いでcancel/status確認する。
2. safe retryが可能なら回数を限定して再委託する。
3. より小さいsubtaskへ分割するか、既存Native/local pathへ戻す。
4. local fallbackが予算・権限内で不可能ならTaskTreeをpause/deferし、失敗理由と再開条件を残す。
5. fallback結果も独立検証し、delegationより悪いという前提で扱わない。

学習には、(a) delegateがlocalより速く正確だった検証済み例、(b) 不要委託・誤routingの検証例、(c) timeout/worker failure後に正しくfallbackできた例、(d) fallbackせずpauseすべきだった例を分けて用いる。成功actionの学習素材は既存のaccepted + executed + PASS + evidence eligibilityを維持する。失敗traceを使う場合は、原因とnegative labelが独立検証された対照/診断資料として区分し、成功action sampleへ偽装しない。学習によってpermissionや実行範囲を拡張しない。

## 7. 統合順序と依存ゲート

| 段階 | 進める内容 | 依存・ゲート |
|---|---|---|
| INT-0 | source/call-path/ownership/license audit、比較baselineとschemaの確定 | 既存コードの責務調査。実装不要 |
| INT-1 | H-Net/Mamba-3/NCM/RQ-MoEの単独・組合せ比較設計 | P1 common data/holdout/reproducibility gate後にNCM/RQ-MoE candidate training。H-Net Byte/BPE full training/interoperability and H-Net→NCM composition remain within the P4 research gate |
| INT-2 | low-resolution labelled cache / snapshot similarity schema | 設計先行可。persistent restoreはP3 state bridge後 |
| INT-3 | LRT latent refinement → DiffuPlan selective revision → CID phase 1 read-only async tools | P0 typed action/trace、P1 eval data、P3 state identityを依存にする。tool実行の権限は別ゲート |
| INT-4 | safe calculation/read-only task delegation、fallback trace/evaluation | TaskTree/Peer-slot/ResourceBudgetを再利用。任意コード実行はP6 isolation後 |
| INT-5 | Effective Neuron activation proposal / logical placement contract | P3 state bridge、P5 dynamic activation & matched ablation |
| INT-6 | Burn × StarPU/DARTS coarse-codelet integration、device placement | P5→v1.0後のP6 gate。Android/NPU supportは独立検証 |
| INT-7 | 統合評価・採用/保留/棄却 | P7 quality/resource/security/lineage/rollback gate |

各INT段階は独立ablationを通過してから次へ進む。全候補を一度にstackした結果だけで採否を決めない。

## 8. 必須統合評価

- **Quality:** task exact match、code tests、semantic/evidence fidelity、per-level reconstruction、old-task regression。
- **Reasoning:** latent refinement steps、revision scope、unnecessary revision、tool-call precision/recall、time-to-first-useful-result、stale result。
- **Retrieval/memory:** recall@k、MRR/nDCG、label-filter precision、full-state compatibility rate、false restore、cache hit/reuse、refresh ratio、importance-tier retention。
- **Runtime:** end-to-end latency、compute/transfer/sync separation、task unlock delay、queue wait、data movement bytes、peak RAM/VRAM、active density、worker occupancy。
- **Delegation:** delegation precision、verified success rate、fallback rate/success、duplicate execution、deadline miss、cost per verified task.
- **Recovery:** interruption/resume、snapshot integrity、topology mismatch、partial transfer、checkpoint switch、rollback、worker loss。
- **Hardware:** sustained thermal/energy and actual backend/operator dispatch. Unavailable metrics remain unknown; simulated/software backend is not a hardware acceleration claim.

## 9. Primary references

- H-Net, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (ICLR 2026): https://arxiv.org/abs/2507.07955 ; official implementation: https://github.com/goombalab/hnet
- Mamba-3, *Improved Sequence Modeling using State Space Principles* (ICLR 2026): https://arxiv.org/abs/2603.15569 ; implementation: https://github.com/state-spaces/mamba
- NCM, *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*: https://arxiv.org/abs/2610.14162 ; official implementation: https://github.com/HazyResearch/ncm
- RQ-MoE, *Residual Quantization via Mixture of Experts for Efficient Input-Dependent Vector Compression* (ICML 2026): https://proceedings.mlr.press/v306/zhong26h.html ; implementation: https://github.com/KDEGroup/RQ-MoE
- LRT, *Latent Recurrent Thoughts: Recurrent Refinement of Proposed Latents for Reasoning with Frozen LLMs* (EMNLP 2026 Findings): https://aclanthology.org/2026.findings-emnlp.578/
- DiffuPlan, *Editable Planning State for Diffusion Language Model Agents*: https://arxiv.org/abs/2610.24717
- CID, *Continuous Interaction Diffusion*: https://arxiv.org/abs/2608.10438
- AP-MDM, *On Powerful Ways to Generate: Autoregression, Diffusion, and Beyond*: https://arxiv.org/abs/2510.06190
- StarPU/DARTS: https://starpu.gitlabpages.inria.fr/ ; DARTS out-of-core tutorial: https://starpu.gitlabpages.inria.fr/tutorials/2026-06-DARTS-OOC/darts.html
- Burn: https://burn.dev/docs/burn/ ; quantization support status: https://burn.dev/books/burn/performance/quantization.html

All results above are upstream reference claims until independently reproduced under DC-M's data, hardware, state contract and matched compute budget.


## 8. Unified H-Net × NCM composition and residual-safe generation (2026-11-29)

The detailed, stepwise schedule is in `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`.

- H-Net Encoder/Main/Decoder are functional stages of one architecture, not three separately deployed resident models. NCM is integrated as the central multiscale latent codec/generator through a shared representation contract.
- Target graph: H-Net Encoder + dynamic boundaries → latent/boundary adapter → NCM multiscale residual-VQ → coarse-to-fine generator → H-Net Decoder/dechunker.
- H-Net chunk hierarchy and NCM residual-code hierarchy remain distinct. Compare independent, aligned and nested mappings; do not double-compress by default.
- The H-Net residual path is a useful complement only when generation-safe. Observed input residual may be used for conditioning; target/future residual must not reach the decoder. Convert useful target residual information into generated NCM residual codes or a decoder correction predicted only from generated codes and valid conditioning.
- Separate codec reconstruction, conditional continuation and free generation. Add explicit leakage tests and train/inference mask parity.
- P1-NCM baseline and shared-GRU generator remain as currently scheduled. Formal H-Net Byte/BPE training and H-Net→NCM composition remain P4-gated. Paper-faithful Transformer NCM is an isolated external reference; no second resident Native model is added.
- Mamba-3 H-Net replacement, Mamba-3 NCM generator and RQ-MoE quantizer remain independent ablations.

## 9. Burn × StarPU/DARTS replacement clarification (2026-11-29)

- Burn is the tensor/kernel executor candidate; StarPU/DARTS is the coarse task/data scheduler candidate. They complement one another and are not direct replacements.
- Burn replacement is component-scoped and requires stateful GRU/weight/checkpoint/numeric parity, restore, fallback and matched end-to-end benefit.
- StarPU/DARTS replacement is limited to coarse task/data scheduling and requires ResourceBudgetVector ownership, data-handle mapping, transfer/coherence correctness, matched end-to-end benefit and rollback. Effective Neuron and DC-M retain canonical logical state and placement ownership.
- P5→v1.0→P6 remains mandatory. Before that, source/API/license/ownership audit and benchmark design only. After the gate: Burn CPU parity → StarPU DARTS CPU benchmark → StarPU CPU codelet invoking Burn CPU operation → coarse group/subgraph mapping → shadow evaluation → supported device interop.
- No per-token/per-neuron task dispatch and no assumed Android/Adreno/Qualcomm NPU support.

## 10. Current execution pointer

The next incomplete project gate is P0 protocol-capable action boundary, followed by P0.5 peer-slot foundation and P1 common data/reproducibility gate. H-Net composition remains P4; Burn/StarPU implementation remains P6. See the unified execution plan for exact deliverables.

## 11. DiffuPlan tool reasoning and dKV-Cache integration boundary (2026-12-01)

### DiffuPlan — model-side planning, host-side execution

DiffuPlan is the diffusion-agent planning-state approach, not a renamed NCM stage or a generic tool router. Its defining capability is to revise an existing plan state when later evidence changes an entity or search route, rather than only appending another reasoning message.

- Keep the current TaskTree as the durable workflow and dependency source of truth. DiffuPlan may own a transient editable planning state; do not introduce a second persistent task graph.
- The model proposes/revises typed plan steps and tool requests. The host remains authoritative for schema validation, allowlists, resource budgets, permission checks, execution, evidence capture and verification. Model reasoning never grants execution permission.
- First tool candidates are bounded read-only operations already present in the runtime: memory.search, memory.read, workbench.search, workbench.read, memory.compute and web.search. Promote only the subset that passes tool-selection precision/recall, stale-evidence and end-to-end latency tests. Keep writes, shell/command execution, arbitrary code and remote side effects outside this initial path.
- A tool result is untrusted evidence. DiffuPlan must be able to revise only affected plan steps, retain unaffected work, and revalidate dependencies before another tool request. A final answer is committed only after the existing host checks.
- The current Qwen/llama.cpp path is autoregressive and does not implement DiffuPlan's diffusion-based editable planning state. Its existing terminal tool-call protocol is model-requested and host-validated, but it is not a DiffuPlan implementation. Do not label it as one.
- Activation remains behind INT-3 dependencies: P0 typed action/trace, P1 reproducible evaluation data and P3 state identity. Until a compatible dLLM planner is connected, retain the existing bounded tool loop; do not emulate diffusion revision by adding more serial NCM passes.

### dKV-Cache — DLM denoising cache only

dKV-Cache (delayed KV-Cache; NeurIPS 2025) is separate from DCKV and from ordinary autoregressive prompt-KV caching.

- It relies on iterative denoising with bidirectional attention and a changing masked-token set. The Decode variant delays reuse by one denoising step and periodically refreshes cached states; Greedy is a more aggressive, quality-sensitive variant.
- It is not applicable to the current Qwen3.5 hybrid linear/full-attention llama.cpp execution path or the Native GRU path. Do not insert it into qwen35_cache.py or treat llama.cpp slot snapshots as dKV state.
- Integrate only behind a DLM-specific denoising executor that exposes per-step token/mask state and per-layer K/V tensors. Start with dKV-Cache-Decode; evaluate Greedy separately after Decode correctness and quality parity. Preserve model-specific position-shift and remasking behavior.
- The paper's reported 2–10× range is workload-dependent, not a guaranteed DC-M speedup. The official implementation notes that batch-size-1 acceleration can be insignificant or slower. Compare identical model/checkpoint, batch size, prompt/output lengths, denoising steps, remasking/sampling, refresh interval, device and quality metric. Report both wall-clock latency and tokens/s, plus cache refresh/recompute cost.
- The tracked DC-M01 main branch currently has no dKV-Cache implementation or DLM denoising executor. Therefore the previously discussed ~20% gain cannot be attributed to a tracked dKV implementation from this branch; keep it as an unverified measurement until its exact runtime, baseline and benchmark are attached.

References:
- dKV-Cache (NeurIPS 2025): https://arxiv.org/abs/2505.15781 ; official code: https://github.com/horseee/dKV-Cache
- DiffuPlan (2026): https://arxiv.org/abs/2610.24717
