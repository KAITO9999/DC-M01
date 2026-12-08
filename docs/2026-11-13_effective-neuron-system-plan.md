# DC-M Effective Neuron — 研究選定・統合実装計画 (2026-11-13)

> **Schedule precedence:** this is the Effective Neuron sub-track plan. Cross-project priority and dependencies are defined by `docs/2026-11-13_master-implementation-plan.md`; P0–P5 below are local to this research/implementation branch.

## 0. 目的と決定

DC-Mの「メモリを単なる履歴置き場ではなく、状態・接続・活性・遷移を保持し、推論経路の一部として使う」目標を、既存Native GRUや共有基盤を壊さず段階的に実装する。

**採用する主線:** versioned logical neuron address space + SoA/CSR + sparse event scheduler + density-aware dense fallback + persistent state snapshots + explicit compute-placement contract。

これは「DRAM自体が演算する」という主張ではない。論理状態をメモリに常駐させ、CPU/GPU/NPU等の実行器が状態を更新する。物理配置は論理IDから分離し、実測と実行器APIが確認できた場合だけdevice mirrorを使う。

## 1. 研究候補と採用判断

| 研究・方式 | 実証・特徴 | DC-Mへの意味 | 判断 |
|---|---|---|---|
| Neuro-inspired dynamic sparsity (Zhou et al., Nature Communications 2025) | 入力・文脈に応じて必要な計算とメモリアクセスだけを選ぶ動的疎性をANN/SNN横断で整理 | SNNに限定せず、既存GRUや将来のメモリ計算にも適用できる設計原理 | 原理採用 |
| Structured RigL (Lasby et al., ICLR 2024) | 構造化された動的疎結合を学習。90% sparse linear layerで特定条件下のCPU/GPU実測高速化 | 非構造化疎性は実機で速くならない場合がある。学習時の接続更新はN:M等の構造と一緒に評価 | 学習候補。初期runtimeには未導入 |
| CHESS (He et al., EMNLP 2024) | チャネル別閾値と対象層の選択的疎化で品質低下と活性率の関係を評価 | 全ニューロンへ一律閾値を適用せず、層/チャネルごとに品質制約を持つべき | 活性選択の比較候補 |
| DIP / Cache-Aware Masking (Federici et al., MLSys 2025) | 入力プルーニングとキャッシュ状態を考慮したmask。論文結果はPhi-3-Medium等の特定設定・シミュレーション | 活性値だけでなく、次に必要な重みの常駐/転送コストも判断材料にする | cache-aware scheduler候補 |
| Persistent RNNs (Diamos et al., ICML 2016) | GPU persistent kernelでrecurrent weightsを複数timestep再利用 | GRUは反復演算なので、GPU化するなら重み・タイルの再利用と起動/転送コストを優先 | GPU段階で採用候補 |
| FlashAttention (Dao et al., NeurIPS 2022) | IO-aware tilingでGPU HBMとon-chip SRAM間の転送を削減 | FLOPsだけでなくmemory traffic・tile reuseを評価 | GPU段階で設計原理採用 |
| Switch Transformer / MoE (Fedus et al., 2021) | expert別パラメータをrouterで条件選択。大規模化に有効だが通信・routing・学習安定性が課題 | 専門パラメータの分離は動的活性化だけでは代替できない。一方、小規模Native GRUで必須とは限らない | optional baselineとして保持 |
| PIM/NMP・CAM・neuromorphic | データ近傍演算や内容検索、イベント実行を専用アーキテクチャで実現 | データ移動を減らす方向は一致するが、coherence・mapping・thermal・SDK・専用ハード依存 | 将来研究。現行Termux主線にしない |

### 研究の限界を設計へ反映

- 論文の高速化率はそのモデル・データ・ハードウェア・kernelに依存し、DC-Mへ直接外挿しない。
- 疎な演算量と実時間は同じではない。index構築、gather/scatter、branch、cache miss、launch、転送、同期が勝つ場合はdenseへ戻す。
- SNNのspike/time-stepをDC-Mの必須表現にしない。DC-Mは連続活性・部分状態・抑制・イベント通知を組み合わせられる。
- MoEのexpertは別パラメータ群、Effective Neuronは状態/接続/活性/配置の動的制御。両者は同一概念ではなく併用可能。

## 2. 相互関係と採用構成

1. **Logical address space**: ニューロンIDは連続整数で安定させる。IDをCPU配列indexと同一視しない。
2. **Canonical state**: SoAでactivation / potential / bias / threshold / stateを保持。接続はCSR offsets / targets / weights。
3. **Execution scheduler**: 低密度ではactive frontier/event更新、高密度ではdense scan。cutoverは固定の正解値ではなく実測で決める。
4. **Persistence**: topology fingerprintとschema versionを照合し、activation / potential / state / suppressed IDs / pending frontierを復元。異なる接続構造へ誤復元しない。
5. **Placement**: canonical ownerとdevice mirrorを分離。generation/version、dirty ranges、sync direction、transfer bytes、lifetimeを記録する。共有/coherentという表現はdriver/API保証がある場合だけ。
6. **Locality**: 接続近傍・活性頻度でpartition/reorderし、ID remap tableを保持。状態・接続・checkpoint・外部参照を同時に移行する。
7. **Agency**: モデルが直接メモリ構造を書き換える前に、activate/suppress/connect/reweight/relocateのtyped proposalを出す。Host validatorがbudget・権限・品質・rollbackを確認する。
8. **Learning**: topology/threshold更新は後段。Dense referenceと比較し、品質・安定性・忘却・再現性を確認してから採用。
9. **Partial determinism**: 同一logical IDs・topology/schema・model revision・seed・input・telemetry fixtureの下で、activation/placement proposalと選択理由をreplayできるようにする。実workerのOS scheduling順までbitwise deterministicとは仮定しない。adaptive executionはHostのhard limitsとResourceBudget内でのみ行う。

## 3. DC-M内の責務境界

- **Native GRU**: 現在の学習可能な共通モデル核。text/code/visual adapterを同じGRUへ接続する方針は維持する。既存checkpoint互換を崩してまでEffective Neuronを直接置換しない。
- **Effective Neuron Runtime**: まずはmemory-resident state graphのCPU参照実行器。GRU hidden stateそのもの、学習済み言語能力、モデル内部の自律思考と誤認しない。
- **実行runtimeとの境界 (2026-11-29)**: Effective Neuronはlogical neuron ID / topology / activation / canonical stateの所有者であり、Burnはtensor/kernel実行候補、StarPU/DARTSはcoarse task DAG・worker・data locality・transfer scheduling候補とする。physical data handle/replicaはadapter側の一時mappingで、logical stateの正本をStarPUやBurnへ移さない。統合詳細は`docs/2026-11-29_integrated-runtime-reasoning-architecture.md` §5。
- **次の統合点**: Native modelがtyped memory read/updateを呼べる境界を作る。prompt文字列へmemoryを混ぜるだけの現行経路と、モデル状態から直接memory操作する経路を別々に計測する。
- **IterativeRefinementPlanner**: 現在は複雑度ヒューリスティックによるcontext/routing計画。学習済み多段推論や独立4回生成とは扱わない。
- **MoE**: `LatentExpertPool`はNative GRUのforward/generationへ実接続されている。削除せずoptional baselineとして維持し、学習・品質・速度のablation後に採否を決める。
- **Burn / StarPU / DARTS**: Burnはkernel executor候補、StarPUはtask/data runtime、DARTSはdata-aware unlockとlocality/eviction policy候補。Effective Neuronのlogical activation ownerやDC-MのResourceGovernor / PlacementLedgerを置換しない。まずBurn CPU operationをStarPU CPU codeletから呼ぶ検証を行い、device buffer/queue interopは別gateとする。
- **外部Qwen**: optional teacher/reference route。Native DC-Mの主モデル・Effective Neuron本体にしない。

## 4. 現在の実体と乖離

### 実装済み

- `src/foundations/compute/effective_neuron_runtime.py`: NumPy SoA / CSR、ACTIVE/PARTIAL/DORMANT/SUPPRESSED、event/dense/auto、state/topology version、bounded resume。
- `src/foundations/compute/effective_neuron_benchmark.py` と `scripts/benchmark_effective_neurons.py`: 同一graphのparityとCPU測定。
- 2026-11-13追加: `state_dict` / `load_state_dict` / `save_snapshot` / `load_snapshot`。schema・topology fingerprint・配列dtype/shape・finite値・suppression/frontier整合を検証してから復元。NPZ保存は同一ディレクトリ内の一時ファイルからatomic replaceする。
- `LatentExpertPool`はモデルへ接続済みだが、既定有効・必須構造とは限らない。

### 未実装・未達

- Effective Neuron RuntimeはNative GRU hidden state/Model I/O/自律memory action loopへ未接続。
- snapshotはEffective Neuron stateだけを保存する。GRU weights/checkpoint、tokenizer、memory workspace、tool historyを含む全体checkpointではない。
- canonical owner/device mirror/dirty-range/sync/transfer accountingのplacement ledgerは未実装。
- topology learning、quality-aware threshold calibration、model-generated typed proposals、approval/rollbackは未実装。
- GPU/NPUの実kernel dispatchなし。Termuxで確認できたのはCPU参照経路、llvmpipe software Vulkan、OpenCLなし、NNAPI reference CPU、QNN HTP client未使用可能。端末SoC自体にGPU/NPUがないという意味ではない。
- PIM/CAM/neuromorphic実機なし。

### CPU baselineの読み方

- 4,096 neurons / 12,288 edges / 8 steps / 9 interleaved repeatsのsynthetic graphでは、入力密度約0.1%でevent median約2.0ms、dense約2.2ms。約1%でevent約8.6ms、dense約9.0–9.5ms。
- 約10%/40%ではeventとdenseの差は小さく、autoのcutoverも安定した優位を示していない。密度40%付近ではdenseが勝つrunもある。
- したがって現時点で「疎なら常に速い」「0.25が最適」と結論しない。benchmarkのsynthetic topologyとCPU/NumPy実装に限定した証拠。

## 5. 実装ロードマップ

### P0 — CPU reference (完了)

- SoA/CSR、状態遷移、event/dense/auto、parity tests、benchmark。
- 完了根拠: `docs/2026-11-13_effective-neuron-research-plan.md` と `reports/effective_neuron_cpu_baseline_20261113.json`。snapshot追加後の全体検証は1,058 passed / 7 skipped。

### P1 — 状態永続化と配置契約 (進行中)

1. Runtime snapshotのschema/fingerprint/restore検証 (今回実装)。
2. canonical owner・device mirror・dirty region・generation・sync・transferのplacement ledger。
3. Runtime snapshotとmodel/checkpoint/workspace snapshotのmanifestを分け、復元順序と互換条件を定義。
4. Topology reorder時のlogical ID remapとcheckpoint migrationを設計。

### P2 — Native modelとの認知統合

1. Model I/Oとtyped memory operationの小さなpublic contractを定義。
2. Native GRUの推論状態をmemory runtimeへ保存/再開するadapterを作る。GRU数学的等価性をdense baselineと比較。
3. モデルの提案はread-only/typed proposalから開始し、host validation後に状態変更。
4. 文字列prompt-memory経路とnative state-memory経路のrecall/quality/latency比較。

### P3 — 動的活性・学習

- CHESS/DIPを参考にquality-aware thresholdを層/チャネル/タスクごとに評価。
- Structured RigL等を参考に接続の再配線を学習する。ただし最初は小規模GRU hidden graphでablation。
- Dense / Effective Neuron / MoE / MoE+Effective Neuronを同一データ・seed・budgetで比較。
- Logical activation/placement proposalをversioned neuron groupsまたはsubgraphへ写像し、固定fixtureでproposalと判断理由のreplay parityを確認する。StarPUへ渡すtaskはcoarse-grained group/subgraph単位とし、neuron単位・recurrent token step単位のtask explosionを避ける。
- 評価: task accuracy/perplexity/exact match、recall、active density、edge visits、wall p50/p95、CPU time、memory traffic、energy/thermal、stability、task scheduling overhead、transfer/sync、fallback/restore。

### P4 — GPU/NPU placement

- まずCPU canonical memoryとplacement ledgerを完成させる。
- GPU: persistent/tiled recurrent kernels、CSR blockまたはN:M structured blocksを候補にし、Vulkan/対象SDKで実dispatch可能か確認。
- NPU: Qualcomm QAIRT/HTP shared bufferをAndroid app/native boundaryで検証。NNAPIを新規主経路にしない。
- 転送/同期込みのend-to-end latencyがCPUより良い場合だけ採用。llvmpipeはGPU性能根拠にしない。
- **Burn × StarPU/DARTS prototype:** P5→DC-M v1.0→P6 gate後、まずBurn CPU parity、次にStarPU CPU codelet invocation、最後に対応が証明されたdevice buffer/queue interopを評価する。DARTSのworker schedulingはmodel plan/ResourceBudgetの制約内に閉じ、StarPU data handleをsecond canonical placement ledgerにしない。Android / Adreno / Qualcomm NPU supportは別途probeし、利用可能と仮定しない。

### P5 — PIM / associative / neuromorphic

- 実ハードウェアまたは明示的simulatorが得られた場合のみ、専用実装・比較へ進む。

## 6. 採否ゲート

- Correctness: dense referenceと状態/出力が一致、または品質低下が明示された許容幅内。
- Performance: warmup/repeats、p50/p95、CPU time、device time、transfer/sync、memory bytesを別計測。
- Robustness: malformed snapshot、topology mismatch、partial state、resume、rollback、resource exhaustionを検証。
- Compatibility: 既存checkpoint・runtime provider・tokenizer・MoE設定を無断変更しない。
- Logical replay: 同じstate/version・input・seed・policy fixtureでactivation/placement proposalとID remapが再現でき、snapshot/restore/rollbackでcanonical ownerが維持される。
- Fallback: stale mirror、partial transfer、worker loss、scheduler failure、resource pressure時にdense/CPU canonical pathへ安全に戻れる。
- Claims: 実dispatch・実測のないGPU/NPU/PIM機能を「実装済み」と表記しない。

## 7. 研究一次資料

- Zhou et al., *Exploiting neuro-inspired dynamic sparsity for energy-efficient intelligent perception*, Nature Communications (2025): https://www.nature.com/articles/s41467-025-65387-7
- Lasby et al., *Dynamic Sparse Training with Structured Sparsity*, ICLR (2024): https://proceedings.iclr.cc/paper_files/paper/2024/hash/8c5f30296296d2ae402ebbd09aaa9c12-Abstract-Conference.html
- He et al., *CHESS*, EMNLP (2024): https://aclanthology.org/2024.emnlp-main.1038/
- Federici et al., *Efficient LLM Inference using Dynamic Input Pruning and Cache-Aware Masking*, MLSys (2025): https://proceedings.mlsys.org/paper_files/paper/2025/hash/afd6374c7f2839cba22f537f15f4f760-Abstract-Conference.html
- Diamos et al., *Persistent RNNs*, ICML (2016): https://proceedings.mlr.press/v48/diamos16.html
- Dao et al., *FlashAttention*, NeurIPS (2022): https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html
- Fedus et al., *Switch Transformers*, (2021): https://arxiv.org/abs/2101.03961
- Asifuzzaman et al., *A Survey on Processing-in-Memory Techniques*, (2023): https://doi.org/10.1016/j.memori.2022.100022
- Gilbert et al., *Scalability Limitations of Processing-in-Memory using Real System Evaluations*, ACM (2024): https://doi.org/10.1145/3639046



## 2026-11-29 — Burn × StarPU/DARTS ownership and replacement order

**Status: PLAN ONLY.** See `docs/2026-12-09_hmdlm-integration.md (hierarchy generation)`.

- Effective Neuron remains the canonical owner of logical neuron IDs, topology, activation proposals and logical state. It does not become a StarPU task graph or Burn tensor object.
- Burn is a candidate executor for tensor/kernel operations; StarPU/DARTS is a candidate coarse task/data scheduler. They are complementary and must be evaluated separately before composition.
- Map versioned neuron groups/subgraphs to coarse StarPU tasks through an adapter. Keep canonical IDs, generation/version, dirty ranges, resource budget and rollback in DC-M-owned contracts.
- First reproduce StarPU/DARTS CPU task-locality behavior (RB-5), then prove Burn CPU stateful-GRU parity and restore (RB-6), then test a StarPU CPU codelet calling Burn CPU operations. Device interop is later and capability-gated.
- Do not dispatch one task per neuron or recurrent token step. Preserve GRU dependencies and compare scheduler overhead against useful compute.
- Implementation remains behind P5→DC-M v1.0→P6; current CPU reference runtime and Dense baseline remain intact.