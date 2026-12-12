# 2026-11-28 — Resource Budget Autonomy / 実行資源予算と自律的軽量化トラック

Status: **PLAN ONLY**. この文書は設計・調査・実装順を追加するものであり、現在の実行経路・学習・checkpoint・provider設定を変更しない。

## 0. 目的と設計上の決定

DC-Mの計算資源管理を、workloadごとにCPU/GPU/NPUの一つを選ぶ「backend selection」中心の方式から、CPU/GPU/NPU・各メモリ・転送帯域等にそれぞれ予算を持たせ、その範囲内でモデルが計算方法・並列度・データ量・常駐状態を自律的に調整する方式へ移行する。

### 0.1 目標

1. モデル向け契約から `selected_backend` / `model_choice="CPU|GPU|NPU"` を中心とする単一実行先選択を外す。
2. CPU/GPU/NPUは選択肢ではなく、同時利用可能な独立した物理資源領域として扱う。各領域に容量・利用量・利用可能量・soft budget・hard ceilingを持たせる。
3. Hostは安全な資源予算と計測値を提供し、モデルはその範囲で処理分割、並列度、演算量、精度、キャッシュ、prefetch、メモリ常駐、延期・停止等を自ら判断する。
4. 資源を継続的に占有するほど、占有コストを緩やかに増加させる。モデルが自ら負荷を軽量化・譲渡する動機を作る。
5. 既存のResourceGovernor、ResourceAwareExecutionController、ResourceFeedbackController、Learning Signal IR、ComputeAllowance/VOC、Peer-slot、PlacementLedger、ResidentMemoryStoreを再利用し、第二のGovernor/ledger/placement databaseを作らない。

### 0.2 変更しないもの

- モデルの意味的判断、計算方法の選択、自発的な軽量化判断をHostの自動最適化に置き換えない。
- Hostは実在する能力、物理容量、権限、温度・電力・OS hard limitを強制するが、通常時のモデルの計算方針を代行しない。
- verified correctness / task qualityを資源コストで書き換えない。resource cost、learning progress、VOC、quality rewardは別軸で保持する。
- CPU/GPU/NPUの物理デバイス、kernel、executor、compatibility情報は削除しない。削除するのはモデルが単一backendを選択するという制御概念であり、低レイヤーのdevice capability/dispatchは残る。
- 実行側のworkerが対応kernel/deviceを選ぶ必要がある場合、それはmodel-facing decisionではなく、タスク実装と物理互換性を解決する内部dispatchとする。内部dispatchはモデルの予算・並列度・優先度・データ依存を上書きしない。

## 1. 現状コードの責務と不足

### 1.1 現在の単一backend選択経路

- `src/foundations/compute/adaptive_scheduler.py`: `WorkloadAwareScheduler.choose()` がworkloadごとにCPU/GPU/NPU候補を評価し、`selected_backend`を一つ返す。`dispatch()`はそのexecutorを実行する。
- `src/foundations/compute/placement.py`: `ComputePlacementPlanner.plan()` は`BackendRewardRouter.choose()`で一つのbackendを返し、`plan_workload()` / `dispatch_workload()`は上記schedulerへ委譲する。
- `src/capability_routing.py`: backend capability / measured reward routingを持つ。能力登録・性能履歴は再利用可能だが、モデル向け制御面の単一選択は新方式の中心にしない。
- `WorkloadPerformanceLedger`: profile/backendごとのverified measurementは残す。役割を「モデル/ResourceBudgetへ提示する性能・転送・消費特性の証拠」に変え、最終的な一択決定の根拠として固定しない。

### 1.2 現行ResourceGovernorの不足

`src/foundations/execution/resource_governor.py`はCPU/GPU/NPUの既知utilizationを集約し、meanとpeakを分離している。高負荷がgrace periodを超えるとoccupancy_penaltyを増やし、thermal curveでworker_scaleを下げる。

ただし、現在のoccupancyは**端末/SoC全体のcompute utilization**であり、DC-M自身の使用量ではない。現在の式はhigh load durationに依存するため、他アプリがGPUを占有している場合にもDC-M側のoccupancy penaltyが増える可能性がある。逆に、DC-Mが大きく使用していてもaggregate/peak threshold未満なら検出できない。これは「モデルが専有した量に応じたcost」と同じではない。

### 1.3 現行ResourceAwareExecutionControllerの不足

`src/foundations/execution/resource_runtime.py`と`cpu_thread_budget.py`は、CPU worker slot数とAffinityを協調的に制御する。これはOS CPU-time quotaではなく、既存worker/thread pool全体を必ずしも制御しない。GPU/NPUのcompute-shareやdevice-memory budgetを同じ契約で管理するものではない。

### 1.4 現行ResourceFeedbackControllerの不足

`src/foundations/execution/resource_feedback.py`はtask完了後のusage/budget比率からresource cost factorを算出する。quality rewardとは別にcostを出す点は再利用できるが、現在は継続的な占有時間・自プロセスへの資源帰属・待ち行列競合を追跡するonline controllerではない。

### 1.5 既存予定との接続

- Master plan §1.4 Resource-driven runtime policy: 状態・占有・待ち行列・温度等による保守/再配置の既定方針を維持する。
- Master plan §1.6 Learning Signal IR: 占有コストは原則REWARD_DECAY / resource-cost consumerへ接続し、検証済み失敗を表すPENALTYと混同しない。
- P0.5 peer-slot: slot occupancy/context/KV/holding costはslotの論理占有。CPU/GPU/NPUの実資源占有とは別の測定軸として関連付ける。
- SI-0/SI-1: reward/costの実consumerとComputeAllowance/VOC所有者を先に特定する。ComputeAllowanceはtask/session全体の上限、ResourceBudgetVectorは各物理資源の同時利用可能量であり、同じwalletに統合しない。
- P6: OS isolation/quota、実device dispatch、StarPU/BurnはP5→v1.0 gate後の候補。設計トラックの先行調査は可能だがdefault pathは変更しない。

## 2. 目標アーキテクチャ

### 2.1 ResourceBudgetVector

各物理資源を独立した単位で管理する。CPU/GPU/NPUの数値を根拠なく一つのscalarへ加算しない。

| Domain | 予算/観測単位の候補 | 注意 |
|---|---|---|
| CPU compute | CPU time、core-equivalent、thread/worker concurrency、CPU pressure | thread数はCPU時間quotaと同じではない |
| GPU compute | device execution share、SM/engine quota、queue depth、device busy time | 汎用的なper-process計測・動的制限はdevice/API依存 |
| NPU compute | accelerator queue、execution time、compiled model concurrency | NPU utilization/attributionが不明ならunknown |
| Host memory | current/peak bytes、available bytes、PSI/reclaim pressure | memory capacityとpressureを分離 |
| GPU/accelerator memory | resident bytes、free capacity、allocation failures、eviction/refault | device memoryとhost RAMを混同しない |
| NPU memory | model/input/output resident bytes、shared-buffer capacity | SDK/runtimeが報告しない値を推定で確定しない |
| Transfer | direction別bytes、latency、bandwidth、queue/sync wait | CPU↔GPU、CPU↔NPU、GPU↔GPU等を別経路として保持 |
| Storage / I/O | read/write bytes、IOPS、I/O PSI、cache backing | storage capacityとI/O bandwidthを分離 |
| Energy / thermal | power/energy、domain-specific temperature、Android thermal status/headroom | temperature domainを混ぜず、OS thermal managerを優先 |

各domainは少なくとも次を持つ。

- `capacity`, `observed_usage`, `attributable_usage`, `available_headroom`
- `soft_budget`（モデルに提示する通常の利用目安）
- `hard_ceiling`（Host/OSが強制する絶対上限）
- `burst_reserve` / `burst_expiry_or_reclaim_condition`
- `reserved`, `in_flight`, `queued`
- `unit`, `measurement_window`, `source`, `confidence`, `freshness`
- `status`: measured / estimated / unknown / unavailable / not_enforceable

未計測・未帰属は0として扱わない。総量が分かってもDC-M自身の使用量が分からない場合は、system usageとmodel-attributable usageを別フィールドにする。

### 2.2 Budgetの階層

1. **Host hard ceiling:** OS・device・thermal・permission・物理容量による強制上限。モデルから変更不可。
2. **Adaptive soft budget:** 現在の外部負荷、pressure、temperature、queue、available capacityに応じて変化する通常利用枠。モデルが軽量化を判断するために提示する。
3. **Burst reserve:** 短い集中処理のための追加余裕。期限またはpressure上昇で回収可能とし、恒久予約にしない。
4. **Model working allocation:** モデルがsoft budget以下で自分の処理へ割り当てる希望量。Hostはhard ceilingを超える要求を拒否/縮小するが、soft budget内の通常判断はモデルに残す。

固定割合でCPU/GPU/NPUを静的に分割して遊休資源を生む設計は避ける。余剰は期限付きで借用でき、必要時には新規admissionを止める・安全なtask boundaryで縮小する。実行中kernelを安全にpreemptできるとは仮定しない。

### 2.3 Model-facing ResourceState

モデルにはraw telemetryをそのまま大量に渡すのではなく、次を含むtyped compact viewを提示する。

- 各resource domainのsoft budget / hard headroom / own attributable usage / system pressure
- 利用可能なburst、予約量、待ち行列、競合の有無
- CPU↔GPU/VRAM↔NPU/shared memory/SSDの所在、generation/version、resident/pinned、transfer latency/bandwidth、sync cost
- thermal/power margin、measurement confidence/age、missing/unknown flags
- 現在のoccupancy cost rate、累積cost、回復傾向、次のsafe adjustment point
- task progress / useful work completed / expected marginal benefit（モデル推定とhost verified measurementを分離）

生の数値・単位・測定条件・標本数・分布は監査用に保存し、model-facing compact/normalized/quantized viewと分離する。既存master planのQAT-aligned numeric benchmark feedbackと統合する。

### 2.4 Model autonomy contract

モデルはbackend名を選択するのではなく、計算方針・資源使用量を自律的に調整する。

- task/subgraphの分割・統合・逐次化・並列化
- worker/thread concurrency、in-flight task数、queue投入量
- chunk/tile/batch/context長、処理解像度、必要な演算精度
- cache/resident memory/prefetchの範囲と保持要求
- 計算を延期・分割・checkpoint・pause・resumeする判断
- 任意処理の省略、近似計算への切替、必要時の高精度再計算
- CPU/GPU/NPUを含む利用可能資源の組合せを踏まえた計算グラフ構築

モデルが要求した内容はHostが実在能力・resource budget・permission・data generation/version・kernel compatibilityで検証する。Hostはmodel intentを単一backend選択へ変換して上書きしない。物理worker dispatchはtaskの実装互換性と現在のbudgetに従う内部機構であり、model-facing action contractには単一`selected_backend`を必須化しない。

## 3. Progressive Occupancy Cost / 継続占有コスト

### 3.1 何をcostとするか

単純な「高utilization = 悪」にはしない。CPU/GPU/NPUが高負荷でも、それがDC-M自身の使用なのか、外部アプリなのか、実際に競合しているのかを区別する。

Resource costの候補要素:

- DC-M自身に帰属できるresource usageとsoft budget比率
- 継続的な占有時間（ただし経過時間だけを罰しない。占有率×時間として扱う）
- 外部pressure、他task/peer-slotの待ち行列、資源のscarcity
- progress / verified useful work / expected marginal value
- transfer/sync/reload/evictionによる二次コスト
- thermal/power marginとrecovery state

### 3.2 候補モデル

各resource domain (i) について、占有cost rateを別々に算出する。

`share_i = attributable_usage_i / max(soft_budget_i, epsilon)`

`excess_i = max(0, share_i - grace_band_i)`

`rate_i = alpha_i * excess_i * (base_i + beta_i * scarcity_i + gamma_i * contention_i)`

`cost_i(t + dt) = clamp(cost_i(t) + rate_i * dt - recovery_i * dt, 0, cap_i)`

- `base_i`はgrace bandを超えた継続占有に対する小さな基礎cost。競合がなくても、soft budgetを長時間占有すれば緩やかに積み上がる。
- `scarcity_i`は空き容量・global pressure・thermal/power marginを反映する。
- `contention_i`は他taskの待ち時間・peer-slotの待機・同一device queueの競合を反映し、costを追加増幅する。
- 高占有が続くほどcostが緩やかに積み上がる。利用を下げたら別のrecovery rateで徐々に戻す。短いburstはgrace/burst reserveで許容する。
- 各resourceのcostは別々に保持し、GPU使用量をCPU時間へ変換するなどの無根拠な単位統合をしない。VOCに入れるときのみ、校正済みのcost conversionを使う。
- 進捗はcostをゼロにする免罪符ではない。progress-per-cost / marginal VOCをモデルが判断する材料として返す。
- 高利用率でも他資源が余り、待機taskがなく、利用効率が高い場合はcontention増幅を抑えるが、grace band超過分の基礎costは残す。一方、低い平均利用率でも特定device memoryを長時間占有し他処理を止める場合はmemory occupancy costを反映する。

これは初期候補式であり、係数・grace band・回復率を固定値で決めない。replay traceとmatched workloadで校正する。

### 3.3 Learning Signal IRとの対応

- 通常の継続占有は検証済み失敗ではないため、原則として新しいPENALTYを発行しない。
- 既存の`REWARD_DECAY` / resource-cost consumerに局所的なoccupancy costを接続し、該当task/session/slotの効率報酬・追加処理価値・保持優先度へ限定して適用する。
- OOM、timeout、device lost、実際のquota violation等は既存のfailure PENALTY taxonomyへ接続する。occupancy costとexecution failureを混ぜない。
- 正解・verified quality rewardを消さず、resource cost / efficiency bonus / VOC / policy penaltyを別々に記録する。
- 同じ実行区間をResourceGovernor、ResourceFeedbackController、peer-slot holding costで二重計上しない。event ID / task ID / slot ID / resource-domain / measurement windowで重複を排除する。

## 4. 研究から採用する知見と適用限界

### 4.1 StarPU 1.5 / DARTS — data localityとout-of-core

**根拠**
- StarPUはcodelet（taskごとのCPU/GPU等の実装）とdata handleを使い、task dependency、data coherence、prefetch、非同期transfer/compute、複数worker実行を提供する。
- DARTS（Data-Aware Reactive Task Scheduling）は、taskを単純に先に選ぶのではなく、データに着目し、transfer costに対して多くのtaskをunlockするデータを優先する。task priority/critical pathでtie-breakし、memoryが不足したらfuture useが少ないdataをevictする。
- StarPU 1.5.0のChangeLogにDARTSと`starpu_data_register_victim_selector`が記載される。2026-06の公式tutorialはDARTSとdmdasをout-of-core LUで比較し、transfer量とGFLOP/sを記録する。

**DC-Mへ適用する範囲**
- ResidentMemoryStore / PlacementLedgerのlogical ID・generation・canonical ownerを保持したまま、data-locality-aware prefetch / transfer overlap / memory evictionの候補として評価する。
- NCM階層state、shared-GRU recurrent state、tensor/cacheをtask-DAGへ分解できるかは別途確認する。Transformer KVや線形代数のdata dependencyをそのままNCM stateと同一視しない。
- DARTSはresource budget controllerでもoccupancy reward policyでもない。CPU/GPU/NPU予算、model autonomy、Learning Signal IRを置き換えない。
- StarPUの標準schedulerはtask/device schedulingも行うため、モデルが決めたbudget/parallelism/task intentを越えて単一deviceへ寄せないadapter/worker constraintを検証する。モデルにbackend選択を復活させる用途にはしない。
- StarPU data handles/replicasとPlacementLedger/ResidentMemoryStoreの二重canonical stateを作らない。adapterはlogical ID、generation、read/write mode、dirty ranges、transfer provenanceを対応付ける。

**適用限界**
- 公開実験は主にCholesky/LU、V100/A100/P100等のGPUとCPU、memory-constrained/out-of-core workload。DC-M NCM/GRU、Android、Qualcomm NPUへの性能移転は未証明。
- DARTSの優位は特にmemoryが制約となりdata movementが増える条件で現れる。memoryに余裕がある場合はbest schedulerと同程度という報告であり、全taskに優位とは限らない。
- まずStarPU 1.5.0をpinした再現性調査・adapter prototype。Android build/portability、依存関係、license、NPU supportを先に確認し、P5→v1.0 gate前のdefault path変更は禁止。

### 4.2 Dominant Resource Fairness (DRF) / Gavel — multi-resource allocation

**根拠**
- DRFはCPU・memory等の異種resourceを複数user/jobへ割り当てるため、各利用者のdominant share（最も大きい資源比率）を公平化するmax-min fairnessの一般化。
- Gavelは異種GPUごとの性能差をeffective throughputとして扱い、heterogeneity-awareなjob allocationを行う。
- これらは「CPU/GPU/NPUを同じ単位に変換して一つのbackendを選ぶ」研究ではなく、異なる資源需要を保ったまま複数資源のallocation/fairnessを考える研究。

**DC-Mへの利用**
- peer-slotや複数同時task間のresource share/公平性を評価するbaseline候補。
- CPU/GPU/NPUのusageを独立軸で記録し、dominant shareやeffective throughputを比較用指標として使う。
- DRF/Gavelのschedulerをそのまま採用しない。DRFは複数tenant/jobの公平割当を想定し、DC-Mの単一モデルが自分の計算方法を変えて軽量化する目的とは異なる。DRFの前提・indivisible task/efficiency limitationsも確認し、単一モデルのself-regulation式に直結させない。
- Gavelのeffective throughputはdevice間の性能差を評価する比較概念として利用できるが、model-facing single-backend selectionには戻さない。

### 4.3 Linux cgroup v2 / device-specific sharing

**根拠**
- cgroup v2はprocess group単位でCPU、memory、I/O等の制御を提供する。CPUは`cpu.weight`（相対配分）と`cpu.max`（periodあたりの上限）を区別する。
- `memory.high`は超過時にthrottle/reclaim pressureをかけるsoft control、`memory.max`はOOM発生につながり得るhard limit。I/Oの`io.max`はBPS/IOPS上限を設定する。
- NVIDIA MPSは対応環境でclient間のGPU実行資源をpartitionできるが、active thread percentageはclient起動時に設定され既存clientへ後から変更できない制約がある。MPSはLinux/QNX対応であり、Android/Qualcomm NPUの汎用制御ではない。

**DC-Mへの利用**
- OS quotaが利用可能な環境ではHost hard ceilingのenforcement adapter候補とする。
- soft budget / dynamic model allocationとOS hard limitを分離する。CPU affinity/thread countだけをCPU time quotaと呼ばない。
- GPU/NPUの動的budgetは各SDK/driverの実APIと変更可能範囲を確認する。MPSのstartup-time設定をonline dynamic governorとみなさない。
- Termux/Androidではcgroup controllerの可用性・権限・SELinux/Android policyを実機で確認する。利用できない場合はcooperative admissionとして明示し、hard enforcement済みと表示しない。

### 4.4 Burn / QAT numerical feedback

**根拠**
- Burn 0.22系はRustのtensor/NN/autodiff/training frameworkで、CPU・CUDA・ROCm・Vulkan・wgpu等の複数backendを提供し、tensor/deviceごとに実行deviceを持つ。`Device::default()`は有効化されたbackendの優先順から一つを選び、明示factoryは特定deviceを選ぶ。これはtensor単位のdevice handleであり、複数資源の予算・占有・自律的利用計画を提供するものではない。
- 公式Burn quantization docsは現時点でPTQを実装済み、QATは未対応と明記する。QATはfake quantizationをforwardで模擬し、STE等でbackwardを通す学習手法。
- 現行予定のQAT数値feedbackはmodel-facing resource/benchmark featureの量子化であり、weight/activation QATとは同じ対象ではない。

**DC-Mへの利用**
- Burn migrationは既存計画どおりCPU inference → state/checkpoint parity → autodiff/QAT → wgpu/Vulkan → attention/MoE/visualの順で段階評価する。
- Burnの`Device::default()` / 明示device選択をDC-Mのresource policyと同一視しない。複数backend deviceは内部worker poolとして扱い、上位ResourceBudget contractが利用可能量とmodel planを管理する。
- Burn公式でQATが未対応のversionでは、QAT gateを満たしたと扱わない。PyTorch/referenceまたは独立custom fake-quant + STE prototypeを維持し、Burn QATの実装・parityが確認できた段階で再評価する。
- resource telemetry feature quantizationはweight/activation quantizationと独立ablationにする。raw units / calibration / range / missing flagを保持し、quantized featureでhost hard limitを置き換えない。

### 4.5 Combined Burn × StarPU/DARTS × Effective Neuron candidate (2026-11-29)

**Status: PLAN ONLY.** This combines the existing Burn and StarPU/DARTS candidates without merging their ownership or treating them as drop-in compatible.

See `docs/2026-11-29_integrated-runtime-reasoning-architecture.md` §5 for the cross-track sequence and shared evaluation matrix.

- **Effective Neuron** remains the canonical logical owner of neuron IDs, topology, activation/state, generation and snapshot identity. It produces a versioned logical activation/placement proposal.
- **Burn** is a tensor/kernel execution candidate. Validate CPU inference, stateful GRU-step adaptation, weight/checkpoint conversion and numeric parity before invoking it from another runtime.
- **StarPU** manages task DAGs, data handles/replicas, dependencies, transfers and asynchronous worker execution. **DARTS** orders task unlock/data use with locality and future-use-aware eviction. Neither becomes the DC-M resource governor or canonical placement ledger.
- **DC-M Host / ResourceBudgetVector** defines hard ceilings, permission, eligible worker/device domains and safety. The model can propose active groups, task granularity, concurrency and locality preference inside the soft budget; it cannot override hard limits or canonical ownership.
- First proof: Burn CPU operation inside a StarPU CPU codelet, with identity/version, cancellation, failure and result parity checks. Only after that evaluate shared device buffers/queues or GPU codelets. Burn Vulkan/wgpu and StarPU GPU interop are not presumed compatible.
- Map only sufficiently coarse neuron groups, NCM levels, embedding/memory batches or multimodal subgraphs. Do not create one StarPU task per neuron or per recurrent token step; preserve GRU hidden-state dependencies and count scheduler overhead.
- Keep the existing Dense/CPU baseline and current ResourceGovernor/PlacementLedger/ResidentMemoryStore. Do not add a second governor, scheduler policy, resource ledger or logical state store.
- The combined backend/placement prototype remains behind P5→DC-M v1.0→P6. Burn QAT availability is version-specific and remains unsupported until the chosen version implements and passes the relevant tests. Android/Adreno/Qualcomm NPU availability requires separate platform probes.

**Adoption gate:** parity and checkpoint/state restore; task correctness; scheduler/codelet overhead; compute/transfer/sync/end-to-end latency; peak host/device memory; locality/prefetch/eviction and refault behavior; p50/p95/p99; throughput; failure fallback; resource attribution; sustained thermal/energy. Promote only if the composed path beats isolated/current baselines under matched workloads and budgets.

## 5. 実装順序（P6依存を尊重）

### RB-0 — Ownership / call-path audit

- ResourceGovernor、ResourceAwareExecutionController、CPUThreadBudget、resource_pressure、ResourceFeedbackController、LearningRewardLedger/Learning Signal IR、WorkspaceEconomics、ComputeAllowance/VOC、peer-slot occupancy、WorkloadPerformanceLedger、ComputePlacementPlanner、BackendRewardRouter、PlacementLedger、ResidentMemoryStoreの実call pathと状態所有者を確認する。
- system-wide utilization、process-attributable usage、slot occupancy、device memory residency、task/session compute allowanceを別々にマッピングする。
- 現行occupancy_penalty / reward_penaltyがどのconsumerで使われるか追跡し、重複適用とscopeを特定する。
- `selected_backend`を参照する全call site、model action schema、provider/runtime path、testsを列挙する。

**Acceptance:** ownership diagram、dataflow、重複計上表、model-facing contract差分が揃う。コード変更なし。

### RB-1 — Attribution / telemetry contract

- per-processまたはper-task attributionが可能なmetricと、system-wide onlyのmetricを分離する。
- CPU time/thread concurrency/affinity、GPU process/device utilization、NPU execution/queue、host/device memory、transfer/sync、I/O、thermal/energyを別々に定義。
- sample window、counter delta、stale threshold、confidence、estimated/unknown/unavailable、unitをschema化する。
- NPU unknownやGPU partial attributionを0扱いしない。未対応環境はdegraded modeとして明示。
- 低負荷のsynthetic trace/replayでattribution誤差と欠測を検証する。

**Acceptance:** 外部アプリの負荷をDC-M自身の占有として計上しない。計測不能値でcostを増加させない。

### RB-2 — ResourceBudgetVector prototype

- 既存ResourceGovernorをsystem pressure/thermal adaptive soft budgetのownerとして再利用し、ResourceAwareExecutionController/CPUThreadBudgetをCPU adapterとして接続する。
- GPU/NPU/host/device memory/transferのbudget adapterは実際にenforce可能な範囲だけを公開する。
- `soft_budget`, `hard_ceiling`, `burst_reserve`, `reserved`, `used`, `headroom`, `status/confidence`を区別する。
- ComputeAllowance（task/session total allowance）とResourceBudgetVector（同時利用可能量）を別契約にする。
- budget貸与・回収は安全なtask boundary/lease expiryを基本とし、非preemptible kernelやbuffer ownershipを途中で破壊しない。

**Acceptance:** property testsでhard ceiling超過なし、burst返却、budget再計算時の既存task安全性、missing telemetry時の誤った0扱いなしを確認する。

### RB-3 — Model-facing resource state / autonomy

- model context/action schemaから単一`selected_backend`を外す候補を設計し、ResourceState + compute plan（task graph / parallelism / chunking / memory residency / prefetch / pause等）へ置換する。
- モデルにcurrent usage、remaining headroom、resource cost rate、pressure、transfer cost、measurement confidenceを提示する。
- model planはhostが物理能力/permission/hard ceiling/data versionでvalidateする。Hostはmodelのsoft-budget内判断を通常時に代行しない。
- model actionを出せない現checkpointでは、offline deterministic policy/fixtureでcontract testを先に作る。protocol readiness gate前に実モデル自律性を主張しない。

**Acceptance:** model-facing APIに単一backend必須項目がなく、複数device workerを同時利用するtask planを表現できる。host hard limitを回避できない。

### RB-4 — Progressive Occupancy Cost / VOC integration

- per-domain attributable occupancyを連続計測し、grace band・scarcity・contention・recovery・capを持つslow-rising costをreplay traceで評価する。
- existing Learning Signal IRのREWARD_DECAY/resource-cost consumerへscope-localに接続する。PENALTYは実際の失敗/違反に限定。
- SI-1 ComputeAllowance/VOCへmarginal costとして渡し、続行/軽量化/分割/延期/停止をモデルが判断できるようにする。
- peer-slot holding costとは異なるresource-domain costとして記録し、同一使用量を二重計上しない。
- useful progress / progress-per-cost / competing waitersを併せて評価し、単なる長時間実行や高利用率だけでfailure penaltyを付けない。

**Acceptance:** 高利用率だが競合なし/高progressのtask、競合が強い長時間占有task、外部アプリのみ高負荷、DC-M自身の占有、no-progress task、missing telemetryの各fixtureで期待どおりにcostが変化する。正解rewardとcostが分離される。

### RB-5 — Optional deferred StarPU/DARTS adapter (not a Burn prerequisite)

- Burn B0-B2 must already have been developed independently; RB-5 is considered only if a later coarse task/data-locality bottleneck is measured. No Burn-vs-StarPU comparison is scheduled.
- 最初はdata locality、prefetch、transfer overlap、memory evictionの比較から開始する。DARTSのworker schedulingがmodel resource planを上書きしない制約を確認。
- StarPU data handleとResidentMemoryStore/PlacementLedgerのcanonical identity/generation/dirty range/transfer recordの対応を設計する。
- CPU/GPU実機で再現できるtaskから開始。Android/Qualcomm NPUは別のportability/SDK gateであり、StarPU supportを仮定しない。
- benchmarkはcompute/transfer/sync/end-to-end、bytes transferred、peak host/device memory、eviction/refault、queue delay、throughput、P50/P95/P99、parity/fallback、thermal/energyを記録する。

**Acceptance:** DARTSが対象workloadで有効な場合のみadapter candidateへ昇格。モデルのresource budget/自律性/quality gateを弱めず、no-DARTS baselineよりend-to-end改善を再現する。

### RB-6 — Burn integration and component promotion (subordinate to B0-B6)

- B1-B3 Burn CPU/Native operation and stateful-GRU construction follows the Burn-first plan; connect ResourceBudgetVector without exposing Burn Device choice as model policy.
- model/device stateを複数deviceへ置く場合のtransfer/sync/restore parityを確認し、Burn Device selectionを上位policyへ漏らさない。
- Burn公式QAT未対応versionではQATを実装済み扱いしない。既存PyTorch QATとのweight/state/numeric parityを維持し、Burn側QAT実装後に独立比較する。
- resource-state quantizationはQAT model weights/activationsと別のfeature pipelineとして比較する。

**Acceptance:** model/checkpoint/hidden-state parity、resource accounting、fallback/restoreが揃ったcomponentだけを段階昇格する。

### RB-7 — Retirement / migration gate

- 新ResourceBudget pathと旧WorkloadAwareScheduler/ComputePlacementPlannerをshadow modeで比較する。
- 新方式がmodel intent・複数resource use・cost feedback・parity・rollbackを満たした後に、旧`choose(selected_backend)`経路をdeprecated/compat adapterへ縮小する。
- 既存WorkloadPerformanceLedgerの測定証拠は保持し、単一backend decision stateだけをmodel-facing active pathから外す。
- 新方式が不安定なら旧pathをrollback baselineとして残し、default pathを先に切り替えない。

**Acceptance:** matched task familiesでquality、end-to-end performance、resource cost、thermal、multi-slot fairness、failure recoveryが独立に評価され、切戻しが実証される。

## 6. 評価設計と必須failure cases

比較対象:
1. 現行WorkloadAwareScheduler / BackendRewardRouter（single-backend baseline）
2. ResourceBudgetVector + model plan（no DARTS）
3. ResourceBudgetVector + DARTS data-aware runtime
4. DRF/Gavel-derived allocation metrics（複数peer-slot/taskがある場合のfairness baselineのみ）
5. CPU-only reference / accelerator-unavailable mode

必須ケース:
- CPU-heavy、GPU-heavy、NPU-heavy、memory-bound、transfer-bound、mixed workload
- 一つのdeviceを長時間占有するが進捗が高いtask
- 一つのdeviceを長時間占有し他taskが待つtask
- 外部processが高負荷でDC-M自身は低負荷
- DC-M自身の高負荷だが他resourceは遊休
- memory pressure / eviction / refault / transfer loop
- unknown/stale telemetry、GPU/NPU attribution unavailable
- thermal pressure上昇と回復、budget lease expiry、burst return
- task pause/resume、checkpoint restore、device loss、OOM、timeout、parity mismatch
- 1/2/3+ peer-slotでのstarvation、fairness、minimum idle floor維持

報告値はquality、verified progress、VOC、各resource utilization/attribution、occupancy cost、transfer/sync、peak memory、queue latency、P50/P95/P99、energy/thermalを分離する。単一のnet rewardだけで採否を決めない。

## 7. 依存・実施順

- RB-0/RB-1のsource auditとtelemetry schema設計はSI-0、P6 research auditと並行可能。
- RB-2/RB-3の実装はP0 action protocolとP0.5 peer-slotのAPI/occupancy契約との整合を取る。model output未接続ならoffline fixtureまで。
- RB-4はSI-1 ComputeAllowance/VOCとLearning Signal IRのownership確定後に行う。
- Burn B0-B2 starts before P5→v1.0 in an isolated candidate path; B3 follows the P3 state contract; device/default-path promotion remains gated. RB-5 StarPU/DARTS is deferred and optional after P5→v1.0 only if justified. Android/NPU support and QAT remain version-specific gates.
- RB-7の旧path retirementは新方式のmatched evaluationとrollback gate後だけ。

## 8. Research references

1. Ghodsi et al., **Dominant Resource Fairness: Fair Allocation of Multiple Resource Types**, NSDI 2011. https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types ; paper: https://people.csail.mit.edu/matei/papers/2011/nsdi_drf.pdf
2. Parkes, Procaccia & Shah, **Beyond Dominant Resource Fairness: Extensions, Limitations, and Indivisibilities**, ACM TEAC 2015. https://doi.org/10.1145/2739040
3. Narayanan et al., **Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads (Gavel)**, OSDI 2020. https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak ; https://arxiv.org/abs/2008.09213
4. Augonnet et al., **StarPU: a unified platform for task scheduling on heterogeneous multicore architectures**, 2010. https://doi.org/10.1002/cpe.1631 ; StarPU features: https://starpu.gitlabpages.inria.fr/features.html
5. Gonthier, Marchal & Thibault, **A scheduler to foster data locality for GPU and out-of-core task-based linear algebra applications**, JPDC 206, 105170, 2025. https://doi.org/10.1016/j.jpdc.2025.105170
6. Gonthier, Marchal & Thibault, **Memory-Aware Scheduling of Tasks Sharing Data on Multiple GPUs with Dynamic Runtime Systems**, IPDPS 2022. https://doi.org/10.1109/IPDPS53621.2022.00073
7. StarPU, **Out-of-Core StarPU with DARTS**, official tutorial, 2026-06. https://starpu.gitlabpages.inria.fr/tutorials/2026-06-DARTS-OOC/darts.html
8. Linux Kernel, **Control Group v2**. https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
9. NVIDIA, **When to Use MPS**. https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html
10. Burn, **Quantization** (current official book; QAT support status is version-dependent and currently documented as unsupported). https://burn.dev/books/burn/performance/quantization.html ; API overview: https://burn.dev/docs/burn/
11. PyTorch, **Quantization-Aware Training for Large Language Models with PyTorch**. https://pytorch.org/blog/quantization-aware-training/
12. Yin et al., **Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets**, ICLR 2019. https://openreview.net/pdf?id=Skh4jRcKQ

Research evidence is not a guarantee of DC-M gains. The source workloads, resource topology, model state representation, device attribution and runtime version must match the experiment before a mechanism is promoted.

## 9. Current status

- Repository source and existing master plan / P6 / resource-driven maintenance / SI / execution queue contracts inspected.
- Research sources reviewed for DRF, Gavel, StarPU/DARTS, cgroup v2, NVIDIA MPS, Burn quantization and STE/QAT.
- This document is a design/implementation plan only. No source code, runtime config, checkpoint, dataset, active profile, training run or benchmark was changed or executed.
- Master plan and execution queue integration are recorded separately; all RB stages remain PLAN ONLY until their acceptance gates are met.


## 10. Burn × StarPU/DARTS: replacement boundary clarification (2026-11-29)

**Detailed procedure:** `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`.

Burn and StarPU/DARTS are complementary layers, not competing replacements:

- Burn may replace a specific tensor/kernel execution component (for example, a Native inference operation currently executed by PyTorch or a hand-written kernel) only after stateful GRU semantics, weights, numeric tolerance, checkpoint/hidden-state restore, fallback and matched end-to-end benefit pass.
- StarPU/DARTS may replace or underlay only the coarse task/data scheduling portion of WorkloadAwareScheduler/ComputePlacementPlanner. It does not replace Burn, ResourceGovernor, ResourceBudgetVector, Effective Neuron logical state, PlacementLedger or ResidentMemoryStore.
- The combined path is a candidate: StarPU CPU codelet → Burn CPU operation. Device buffer/queue interop is a later independent compatibility gate; do not assume Burn Vulkan/wgpu and StarPU GPU workers share buffers or queues.
- Keep CPU reference and existing scheduler as rollback baselines. Do not schedule one task per token/neuron; use sufficiently coarse independent groups/subgraphs.
- Ordering remains P5→DC-M v1.0→P6. Before that, RB-0/RB-1 source and telemetry audit may proceed; RB-5 DARTS and RB-6 Burn implementation/prototypes remain gated. RB-7 retires the old single-backend decision only after shadow evaluation, matched end-to-end evidence and rollback.
- Android/Adreno/Qualcomm NPU support and Burn QAT remain unverified/version-specific until separately demonstrated.

## 2026-12-01 — diffusion schedule budget integration

### Actual baseline audit

- `ResourceGovernor` is the live host-side pressure/thermal controller. It scales worker capacity and reports device/system state; it does not choose a diffusion denoising schedule from quality/cost tradeoffs.
- `DiffuPlan` contains plan-level resource constraints and edit budgets, not a statistical certification of output quality for alternate denoising schedules.
- `NCMHierarchicalDiffusion` currently uses fixed `denoise_steps`, per-level token budgets and step-local confidence ranking. There is no model-level adaptive schedule controller in the active source.
- `ResourceBudgetVector` remains a design concept in this document; no implementation class with that name was found under `src/` during the 2026-12-01 audit. Do not describe it as an existing runtime API.

### Planned complementary controls

1. **TCDA** — offline per-task sampler/schedule selection. Add after the approved evaluator and paired calibration corpus exist. It must certify utility tolerance and degeneration guardrails using simultaneous one-sided bootstrap bounds, then fall back to the full schedule when no candidate passes.
2. **CE** — training-free confidence/logit trajectory forecast with uncertainty. Prototype first using recorded NCM trajectories; no output-affecting policy changes until calibration and failure cases are tested.
3. **TSPD** — learned temporal-spatial token commitment controller. Defer training until source-family-disjoint trajectories and stable final-token labels are approved.
4. **dKV** — independent system-level K/V reuse. Keep disabled by default until token-quality and end-to-end performance gates pass.

The controls are complementary: host budget limits capacity, TCDA chooses a task schedule, CE/TSPD decide token commitment, and dKV reduces repeated attention work. Do not merge them into one monolithic scheduler.


## 2026-12-01 — implementation status update

- Added a TCDASelector prototype that accepts only certified, source-family-disjoint, paired profiles with distinct split hashes, a certificate hash, paired source-family bootstrap metadata, >=100 paired samples, >=95% confidence and a quality lower bound within tolerance. It enforces latency and peak-memory budgets and falls back to the baseline when none pass. No certified profiles exist yet.
- Added a training-free CE constant-velocity Kalman confidence forecast and an observe-only TSPD temporal/spatial candidate detector. NCM trajectory logging is opt-in; no token commitment or stopping policy is changed.
- dKV is now default-on for inference only in the custom NCMHierarchicalDiffusion path, as explicitly requested. It remains off automatically during training and does not apply to published residual-VQ NCM/H-Net. Trained-model quality remains unverified.
- The layers remain separate: ResourceGovernor controls host pressure/thermal capacity; DiffuPlan controls task-plan budgets; TCDA selects a calibrated denoising schedule; CE/TSPD observe confidence and token stability; dKV reuses K/V. ResourceBudgetVector remains a design concept, not a live runtime class.
