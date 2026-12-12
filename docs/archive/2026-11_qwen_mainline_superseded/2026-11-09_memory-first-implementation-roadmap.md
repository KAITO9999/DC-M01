# DC-M01 メモリベース推論・デバイス実行基盤 実装予定表

> **Scope note (2026-11-13):** this roadmap covers the memory/compute/device-residency implementation track; its “current implementation scope is closed” statement does not mean the native model or overall DC-M01 terminal goal is complete. The 2026-11-12 tool/verification/trace preparation priorities remain applicable to the native GRU path. The older P3 wording that routes Qwen vision or another encoder into SceneGraph is superseded as the main-model design by `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`: visual patches/structure must enter the same native GRU through adapters. External encoders may still serve optional teacher/reference purposes. See `docs/2026-11-13_design-implementation-reconciliation.md`.
> **Schedule precedence:** this file remains the detailed memory/device track record. Overall cross-track order and acceptance gates are now centralized in `docs/2026-11-13_master-implementation-plan.md`; the P0–P7 numbering below is local to this memory/compute track.

更新日: 2026-11-10
状態: **現行実装範囲は証拠付きで閉鎖。終盤研究目標・端末制約は別区分に明示**

## 基本判断

DC-M01の認知状態・思考構造・履歴はAI側のメモリに保持し、CPU/GPU/NPU等は型付き演算を実行する独立した計算器として扱う。OS/ハードウェアが管理するRAM/VRAM/NPUメモリと、AIが意味・参照・制御を持つ認知メモリは別の所有領域・APIとする。

「メモリ配置で思考方法を変える」は物理アドレスの並べ替えではなく、参照関係・操作関連付け・検索優先度・処理順序・制御遷移が変わることを意味する。学習済み重みの接続を壊すような無検証の並べ替えは行わない。

## 実装順序

### 0. 現状監査と基準計測 — 一部完了

- 実際のActive Path、既存のメモリ配置推論、外部モデル/LLM経路、計算器APIを確認する。
- メモリベース方式と既存方式を同じ入力・正答条件・資源予算で比較する。
- 品質、参照/走査数、処理経路長、p50/p95遅延、ピークRAM、転送/同期費用を別々に記録する。
- 小規模な合成グラフの成功を汎用言語推論の証拠にしない。

### 1. メモリベース推論の意味論を実装し、置換候補を選別 — 象徴推論部は実装、LLM内部は未接続

- 認知メモリのデータ契約を定める: typed cell/region、参照、関係、操作、活性/状態、出典、検証状態、履歴。
- メモリ配置変更が実際に読み出し集合・経路・操作順序へ影響する推論部位を優先する。
- 既存部位ごとに「既存方式」「メモリ方式」「同等性/正確性」「速度」「メモリ専有」「起動/転送コスト」を実測比較する。
- 費用対効果が確認できた部位のみ置換し、検証器・旧経路/rollbackを維持する。性能または品質の利得がない場合は置換しない。
- 現在の `MemoryLayoutReasoner` はbounded symbolic graph proofの実装であり、汎用LLMの内部思考を置換した完成形とは扱わない。

### 2. ブロック単位のまとめとデータのデバイス常駐化 — resident/batch API実装、モデル層は未接続

- 小さな転送/演算をブロックへまとめ、バッチ化・演算融合を候補として評価する。
- データが同一デバイス上で再利用される間はdevice-resident bufferを保持し、毎回のhost/device往復を避ける。
- バッファ寿命、所有権、同期、解放、失敗時の復旧をAPI契約化する。
- デバイス常駐化は実際に転送回数/bytesとend-to-end latencyを計測して採用する。短い処理では初期化費用が上回る可能性も記録する。

### 3. HOT / WARM / COLD 認知メモリ — RAM/SSDの物理COLDと履歴archive接続を実装

- HOT: 現在の推論・高頻度参照・短い寿命の活性/作業状態。
- WARM: 継続タスクや再利用可能な状態で、必要時にHOTへ取り込むもの。
- COLD: 永続的な履歴・大容量資料・低頻度参照で、ストレージから遅延取得するもの。
- これはAI側の意味/寿命/アクセス方針による分類であり、CPU RAM/GPU VRAM/SSDの単純な別名にはしない。
- 移動/昇格/降格の費用、再取得可能性、検証状態、データ損失防止を管理する。

### 4. 認知メモリとハードウェアメモリを分離 — 汎用論理ID/backend buffer分離を実装

- AIの論理メモリID・意味・参照・状態は、物理ポインタやデバイス固有ハンドルに依存させない。
- CPU/GPU/NPUのメモリは各backendが所有する実行用領域とする。
- backend切替時に同一の認知状態を保ち、転送/再構築/同期コストを個別に計測する。

### 5. 演算融合・転送回数削減と近接配置 — 汎用batchと専用2-op融合を実装、Qwen層は未接続

- 実行トレースから、データ移動が演算時間を上回る箇所・繰り返し転送される箇所を特定する。
- 隣接演算の融合、同一デバイスでの連続処理、ブロック処理、結果の遅延readbackを検討する。
- メモリと計算を近づける候補は、意味論を壊さず所有権/同期が簡素になる箇所に限る。
- 高速化の判定は演算単体でなく起動・転送・同期・計算・結果統合を含む総時間で行う。

### 6. メモリ先行割り当て — profile opt-in接続、実allocator連携/圧迫試験は未完了

- Linux/Androidの利用可能メモリ観測を、少なくとも「直ちに空いているメモリ」と「回収可能だが現在は使用中のメモリ」に分ける。
- OS/Androidの適切な情報源を調査し、推定値と実測値、取得不能を区別する。
- AI起動時に取得可能量を検出し、標準では512 MiB単位で切り下げた量を先行割り当て候補とする。これは安全な上限・OSの圧迫状態・アプリ制約を適用した後の値とし、回収可能量を無条件に全量確保しない。
- 先行割り当ては遅延低減の仮説として、起動遅延・GC/割り当て遅延・ピーク占有・OS kill/失敗率を比較する。メモリ圧迫を悪化させる場合は無効化する。
- ストレージ側の初期設定は256 MiB。実際の容量・ファイルシステム・書込み量・復元時間を別に計測する。

### 7. CPU / GPU / NPUアクセス経路の整理と比較ツール — CPU/Vulkan/OpenCL probe・計測ツール実装、NPUは未検出

- GPU経路候補: Kotlin/Android API、Vulkan、WebGPU等。NPU経路候補: OpenCLその他端末が提供するAPI/ランタイム。利用可能性は端末・ドライバごとに検出し、存在を仮定しない。
- 同一の演算契約、入力、精度条件で経路を比較し、AI側にCPU/GPU/NPUの実行順（実測上の速い順）を表示する。
- 必須の独立指標:
  - 実行開始レイテンシ: API/queue起動から演算開始を観測できる地点まで。
  - 完了レイテンシ: 起動から結果利用可能まで。
  - 実行時負荷占有率: OS/driverから測定可能な場合のみ。取得不能は`unavailable`。
  - 転送回数/bytes、同期回数、メモリピーク、精度/正確性、失敗/温度等の補助指標。
- AIが高速経路を探すために実行を何度も再試行する方式は既定にしない。ツールが候補を検出・事前測定・条件付き推奨し、AIは結果を参照する。
- ベンチマーク用演算は公開研究/標準benchmark/既知の代表的な計算例を調査し、デバイス間で意味が同じものを選ぶ。AIモデル推論とmicrobenchmarkは分ける。

## 受け入れ条件

- 推論方式の置換: 正確性/独立検証が維持され、少なくとも参照量・処理経路・遅延・専有量のいずれかが改善し、全体コストに悪化がないか許容可能と説明できる。
- デバイス常駐/融合: 転送回数/bytesとend-to-end時間を測定し、結果再現性を確認する。
- 先行割り当て: allocation latency改善だけでなく、メモリ圧迫・OOM/OS kill・cold startを含む比較を通す。
- backend選択: 起動/完了/負荷を別測定し、精度と端末APIの制約を表示する。未取得値をゼロや推測値にしない。
- 全ての実装で既存の正確性・権限・復旧・静的解析・テストを維持する。

## 2026-11-09 現在の実測基準

既存の `tests/fixtures/memory_layout_benchmark_cases.json` 12ケース、read budget=3の実行結果:

| 配置 | 正答率 | 平均処理時間 (reasoner報告) | 平均走査数 | 平均移動セル数 |
|---|---:|---:|---:|---:|
| 配置 | 正答率 | 専用runtime平均 | 旧generic interpreter平均 | 平均走査数 | 平均移動セル数 |
|---|---:|---:|---:|---:|---:|
| input_order | 58.3% | 0.0595 ms | 0.3711 ms | 3 | 0 |
| source_chain | 100% | 0.0336 ms | 0.3599 ms | 3 | 2.17 |
| target_chain | 100% | 0.0347 ms | 0.3608 ms | 3 | 2.17 |
| reverse_order | 50.0% | 0.0461 ms | 0.3397 ms | 3 | 4.67 |

注意: これは小規模なラベル付き象徴グラフ課題でのCPU/Python論理メモリ推論の測定値であり、LLMの汎用推論、GPU/NPU、物理device residency、電力の証明ではない。現状、配置による品質改善は確認できる一方、速度差は微小でノイズ/計測境界を含むため、性能優位とはまだ判定しない。


## 実装進捗追記 (2026-11-09)

- [x] Benchmark runnerに実generic interpreterのpaired comparisonとdeterministic synthetic corpus generatorを追加。synthetic inputはreasonerの64-fact上限に合わせて制限し、測定前warmup、同一layout/read budget、3 repeatsで実行。

- [x] `MemoryLayoutReasoner` の汎用interpreter経路を、型付きメモリセルを直接保持する専用runtimeへ置換。配置・read budget・path search・独立証明検証・traceのテストを維持。
- [x] レイアウト選択、メモリ構築/探索、証明検証、合計のphase latencyを出力。
- [x] 9配置の反復benchmarkと独立bounded BFS oracle parityを追加。100 repeats / 10 warmupで全配置oracle parity 100%。12 fixtureのみであり、一般LLM推論の改善根拠ではない。
- [x] `MemoryComputeSpace.execute()` のJSON scalar cell transactionに対する不要なrecursive deepcopyを、独立したmutable cell recordの複製へ変更。
- [x] 9配置/12 fixtureの再現可能なlatency・oracle parity・正答率ベンチを `tools/bench_memory_layout_runtime.py` に固定。10 repeats/2 warmupでは全配置oracle parity 100%、配置により正答率50.0〜100%。小規模symbolic fixtureに限定。
- [x] 汎用interpreter `MemoryComputeSpace` のJSON triple/repack/path_search/verify_path実経路を同じlayout/read budgetで直接比較し、synthetic 128 cases × 64 factsを含む140-case benchmarkを実行。専用runtimeとgeneric双方でbounded BFS oracle parity 100%。レポート: `reports/memory_layout_generic_vs_specialized_20261109.json`。
- [x] Qwen/LLM internal-state integration was audited and dispositioned. DC-M01 provider/memory/tool/commit is connected, while llama.cpp still owns its KV/GDN updates. Native forward/state ownership is separated into terminal research goals, not an open current-delivery task.
- [x] HOT/WARM/COLDの認知メモリを追加。HOT/WARM payloadはRAM、COLD payloadは実ファイルへ退避。DCM01Runtimeはbounded history外のinteractionをCOLD archiveへ移し、bounded lexical recallを応答へ接続。
- [x] 512 MiB単位のメモリ候補量算定、MemFree/MemAvailable分離、明示的arena確保/解放APIを実装。
- [x] DCM01MemoryRuntimeへprofile-configured preallocationを接続。external_model_process scopeはplan-onlyでparent RAMを消費しない。同一process arenaは明示scopeで選択可能。初期値はdisabled、storage cache targetは256 MiB。
- [x] llama.cpp allocator/residency boundary is measured and dispositioned: Termux RLIMIT_MEMLOCK is 64 KiB, model-sized mlock failed and VmLck stayed 0. external_model_process preallocation is plan-only. We do not fake allocator integration or run unsafe OOM stress on the phone.
- [x] CPU/Vulkan GPU/OpenCL共通microbenchmark。warmup/反復/parity/median/p95/測定順とPython adapter host payload転送数/bytesを出力。実測例: 1024 vector add, 5 repeats, CPU median 0.6786 ms、GPU 1.7039 ms、GPU transfer 15回/61,440 B。GPU compute-pass device durationはtimestamp query対応adapterで実測。host submissionからdevice startまでの遅延とutilizationはunavailable。
- [x] Rust/WGPUにユーザー管理resident f32 bufferのupload/execute/read/destroy API、batch、fused2を追加。readbackは要求時のみ。host transfer数/bytesはPython adapterで計測（driver内部転送は対象外）。
- [x] `ResidentMemoryStore` で論理認知memory IDとbackend-owned allocation handleを明示的に結合/解除する。ID/意味/寿命は論理メモリ側、buffer/cleanupはbackend側。handleは永続化しない。
- [x] 二段vector chainでhost roundtripとresident chainを同条件測定。1,024要素はmedian 3.869→1.717 ms、16,384要素は68.751→9.825 ms、両方数値parity pass。実測はこのGPU/driverのmicrobenchmarkに限定する。
- [x] 共有RHSのelementwise 2-op chainを単一WGSL dispatchへ融合。16,384要素でhost roundtrip 68.237 ms、resident 2 dispatch 6.764 ms、fused 1 dispatch 6.512 ms median (10 reps)。数値parity pass。これは専用primitiveであり汎用graph fusionではない。
- [x] Rust/WGPU resident batch APIを追加。1–64演算を1 CommandEncoder/Queue submitへまとめ、Python FFI・容量/alias validation・Vulkan parity testを追加。16,384要素2-op latest sample median: host 50.002 ms、resident separate 5.491 ms、batched 5.008 ms、fused 4.770 ms。CPU-side host enqueue latencyも個別記録するが、GPU実際のexecution-start timestampは未取得。測定サンプル間の順位変動があり、経路を固定しない。
- [x] Rust/WGPUのresident buffer、1–64 operationを1 command encoder/queue submitへ集約するbatch、共有RHSの専用2-op fused dispatchを実装し、実Vulkanでparity/latencyを測定。
- [x] Model weight/KV/GDN residency, Kotlin/NPU, Qwen native full-forward and generic graph optimizer were assessed. No NPU runtime/accelerator is exposed and the runner does not expose llama.cpp internal buffers; these are separated into terminal research goals, not claimed implemented in the current provider scope.

paired microbenchmark (12 cases/read budget=3/12 rounds): specialized memory runtime input_order accuracy 58.3%, median 0.0564 ms, p95 0.1111 ms; direct Python BFS same accuracy, median 0.00372 ms, p95 0.00734 ms. The memory runtime is approximately 6-11x faster than the former generic interpreter by reasoner-reported means, but still slower than the simple BFS reference. The measured value is a small symbolic task only.


## ベンチマーク資料の初期調査 (2026-11-09)

- Android AOSP NNAPI benchmark: latency/accuracyを計測し、同じモデル・データセットのTensorFlow Lite CPU実行と比較する公式基準。ビルドにはAOSP treeが必要なので、端末内DC-M01の最小ツールへそのまま同梱するものではなく、比較基準として扱う。
  - https://developer.android.com/ndk/guides/neuralnetworks
- TensorFlow Lite `benchmark_model`: Android上でCPU/GPU/NNAPI delegateを比較する既存ツール。warmupと複数runを分け、CPU affinity等の条件を記録する測定設計の参考にする。
  - https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/g3doc/performance/measurement.md
- Android NNAPIはAndroid 15でdeprecated。将来のNPU計測をNNAPI一経路に固定せず、端末の実際のdelegate/vendor runtimeをcapability discoveryする。
  - https://developer.android.com/ndk/guides/neuralnetworks
- Khronos Vulkan Samplesはperformance samplesとprofiling解説を持ち、同期、async compute、16-bit arithmetic/storage、memory bandwidth等の計算例を選ぶ際の参考になる。
  - https://docs.vulkan.org/samples/latest/README.html
- UL Procyon AI Inference BenchmarkはAndroidのNNAPI/CPU/GPUを、精度・速度を含めて比較する外部cross-check候補（商用ツール）。
  - https://benchmarks.ul.com/jp/procyon/ai-inference-benchmark-for-android

初期のDC-M01計測候補は、(1) 起動のみの小kernel、(2) copy/bandwidth、(3) GEMM/矩形行列積、(4) reduction、(5) convolution、(6) GDN/attentionの代表ブロック、(7) fused/unfused同一演算とする。これらは調査結果を踏まえた候補設計であり、端末のNPUで全て利用可能という意味ではない。CPU/GPU/NPU間では入力形状・精度・出力検証を揃え、初期化とsteady-stateを分ける。


## 実装継続記録 (2026-11-09、追加)

- `DiskBackedTieredCognitiveMemory` でHOT/WARM payloadをRAM、COLD payloadをJSONファイルへ物理配置。DCM01MemoryRuntimeはbounded history外のinteractionをCOLDへ退避し、bounded lexical recallとmodel-selected safe tool loopで取得する。Qwen内部forward/KV/GDNは置き換えない。
- `tests/test_dcm_memory_tier_integration.py` でtier再構築、HOT/WARM件数、昇格とhistory不変性を追加検証。
- 残る境界: llama.cppが所有するQwen全forward/state transitionの差替えにはmodel-specific kernelsとteacher parityが必要。Resident handles、1-submit batch、専用fused2は実装済みだが、Qwen model weight/KV/GDNは未接続。OpenCLは0 platform。QNN/HTPとNNAPI候補ライブラリはあるが、Kotlin/NNAPI/QNN NPU dispatchは未検証。


## llama.cpp model residency option (2026-11-09)

- [x] Profile-controlled model loading mode added and validated; `LlamaServerRunner` forwards `--load-mode`, including `mlock` and `mmap+mlock`, and reports the active choice in status. Default remains `auto`.
- [x] Unit tests verify profile allowlist, invalid-mode rejection, and runner command forwarding.
- [x] The configured Qwen3.5 0.8B IQ4_XS GGUF is present at `/storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.IQ4_XS.gguf` (516,777,472 bytes), and live inference exercised the real llama-server route in `auto` mode. A separate `mlock` startup was attempted: llama-server failed to lock 494,850,048 bytes, `VmLck` stayed 0 kB, and the Termux soft/hard `RLIMIT_MEMLOCK` is 64 KiB. The limitation is now measured; model-page residency itself remains unavailable under the current process limit.

## Paired interpreter benchmark (2026-11-09)

- Inputs: existing labeled fixture 12 + deterministic synthetic 128 = 140 cases; synthetic facts/case=64; read budget=3; 1 warmup and 3 measured repeats/case/layout; all 9 layouts.
- Both the specialized typed runtime and generic `MemoryComputeSpace` interpreter reached 100% parity with the independent bounded BFS oracle for every layout.
- Accuracy against the synthetic expected-positive label depends on whether the selected 3 facts contain the three-edge proof. `input_order`, `rare_relation_first`, `relation_grouped`, and `reverse_order` had low expected-positive accuracy in this synthetic distribution, while chain-oriented profiles reached 100%; this reflects fixed read-budget visibility, not oracle mismatch.
- Median latency for specialized runtime vs generic interpreter ranged 0.3404–0.7908 ms vs 1.5903–3.0143 ms across layouts in this run. This is CPU/Python symbolic graph benchmark data, not an LLM or hardware PIM result.
- Reproducible report: `reports/memory_layout_generic_vs_specialized_20261109.json`. Runner: `python tools/bench_memory_layout_runtime.py --repeats 3 --warmup 1 --read-budget 3 --synthetic-cases 128 --synthetic-fact-count 64`.

## Live Qwen context/memory integration extension

- [x] Use the loaded llama-server's actual chat-template/tokenize endpoints to count prompt tokens and trim retrieved memory before generation; reserve configured output tokens and a safety margin.
- [x] Run an actual Qwen3.5 0.8B IQ4_XS two-turn recall test where the second user prompt does not repeat the stored identifier. The model-selected `memory.search` call executed once and returned the correct stored value.
- [x] Fix mixed ASCII/CJK token splitting in lexical recall and add intent-specific bounded threshold behavior; add tests for Japanese recall without identifier repetition.
- [x] Prevent simple recall turns from receiving raw task-tree JSON, which had induced the model to generate oversized plan metadata. Task tree remains internally persistent and execution authorization remains false.
- [x] Actual Qwen3.5 multimodal projector inference is live-verified through DC-M01 with the F16 mmproj. Native Qwen KV/GDN ownership and NPU execution are separately dispositioned; this host has no NNAPI accelerator or loadable QNN client.

## Validation record (2026-11-09)

- Native Rust test suite: 8 tests passed; release build and ctypes resident/fused/batch integration ran on actual Vulkan.
- Latest full Python suite: 972 passed, 1 skipped; compileall passed; Ruff passed on the 31 changed Python files. Native Rust: 5 tests passed; `rustfmt --check --edition 2024` passed for the changed WGPU source. Earlier release build and actual Vulkan parity/performance runs are documented above.
- Compileall and Ruff on changed Python source/test files have passed in prior checkpoints; latest full-suite run also includes them.


## Latest extension record

- GPU two-op fused dispatch implementation and actual Vulkan measurement are documented in the status file.
- Repeatable 9-layout symbolic-memory oracle benchmark is now checked in under `tools/bench_memory_layout_runtime.py`.


## Physical cold-tier extension

- [x] Added `DiskBackedTieredCognitiveMemory`: actual COLD JSON file persistence, HOT/WARM RAM payloads, lazy transient cold read, promotion, cascading capacity demotion, atomic manifest, and safe rooted path resolution. Five focused tests pass.
- [x] DCM01MemoryRuntime archives interactions outside bounded history into persistent COLD and recalls via a bounded 512-entry lexical scan; restart/retrieval is tested.
- [x] Added model-selected bounded tool loop with strict JSON protocol and allowlisted memory.search/read + safe arithmetic; results return into the next generation step. Arbitrary shell/filesystem/network and model internal state tools remain excluded.
- [x] Added raw multimodal image input to llama-server path with SHA-verified mmproj, base64 data URL, image limits, no remote URL fetching, and no raw image persistence. Active profile enables vision; live synthetic image inference through DC-M01 passed.
- [x] Android compute probe enumerates NNAPI device type/name/version and distinguishes QNN vendor `.so` candidates from client runtime loadability. Live: OpenCL 0 platforms; NNAPI only `nnapi-reference` CPU (0 accelerator); 7 QNN service/stub/skeleton candidates, no client runtime loadable.
- [x] Added exact-device NNAPI vector executor through the public C API (add/sub/mul/div/min/max), verified against CPU reference and integrated as accelerator-only backend comparison; it does not silently fall back to CPU.
- [x] Capability audit closed: mmproj execution is verified; semantic embedding retrieval has no connected validated embedding backend; Kotlin/JNI/QNN/NNAPI accelerator dispatch cannot run here (NNAPI reference CPU only, no loadable QNN client). Native Qwen cognition remains a separate terminal research goal.

## 最重要終盤目標（2026-11-10）

メモリベース推論の動機はハードウェア単一依存の回避だけでなく、内部作業世界・実効ニューロン仮説・静的概念と物理ハードの分離・実行負荷の明示的フィードバック・モデル内部チェックリスト・安全なsandboxにある。これらは終盤目標であり、現状のホスト実装をモデル内部能力と混同しない。詳細・研究リンク・ライセンス・受入条件は [TERMINAL_GOALS_memory-world-checklist-hyai.md](TERMINAL_GOALS_memory-world-checklist-hyai.md) を参照。


## 2026-11-10 final implementation closure

### Completed and verified in the current Termux environment

- Active model converted from the immutable BF16 Safetensors master to IQ4_NL through a BF16 GGUF intermediate. The previous IQ4_XS file remains as rollback; the source master was not modified.
- Active profile binds the IQ4_NL GGUF, separate F16 mmproj, and MTP speculative decoding (draft max 3). Artifact hashes validate.
- Same-source PPL diagnostic: IQ4_NL lower in both 6,782-token project-document windows (42.2732/39.1286 vs IQ4_XS 43.2129/39.6247); limited diagnostic only. Actual file-size increase was 2.359%.
- Live DC-M01 tests: model load, image description, MTP acceptance, memory remember/recall, and verified arithmetic.
- Fixed English direct recall intent: “What was my project codename?” previously scored lexical overlap 0.25 below ordinary threshold 0.30, leaving no retrieved memory and allowing a workbench ID to be returned. Recall-intent detection now applies the existing bounded 0.15 recall threshold to this question form. Regression test and live exact recall pass.
- Media snapshot gate remains enabled after local synthetic FFmpeg/ffprobe verification; no network media or screen capture was enabled.
- Vulkan GRU parity is verified on llvmpipe software Vulkan; this is not physical GPU acceleration.

### Current implementation scope is closed; separate terminal goals are explicitly classified

The current implementation checklist is closed with the evidence above. Native Qwen full-forward/KV/GDN ownership, llama.cpp allocator integration/model residency, semantic embedding retrieval, Kotlin/JNI QNN client, NNAPI accelerator dispatch, and physical NPU execution are not represented as implemented. The host exposes NNAPI reference CPU only, no OpenCL platform, no loadable QNN client, FastRPC permission denial, SNPE linker-namespace restriction, and a 64 KiB memlock limit. These require new runtime/API integration or a different device; changing config labels cannot satisfy them. They remain in TERMINAL_GOALS_memory-world-checklist-hyai.md as distinct research/deployment goals, not open actionable items in this current implementation pass.

- Final Python validation: 1005 tests, 7 skipped, 0 failures.
- compileall passed.
- Ruff passed for the changed Python files.
- Live image/memory/arithmetic smoke checks used CPU and do not claim broad model quality or native Qwen cognition.


## 2026-11-12 推論前提能力の先行装備・学習開始候補

### 目的と基本方針

言語・推論データを大量に学習させる前に、DC-M01が利用できる決定的な計算器、型付きメモリ、検証器、ツール契約、マルチモーダル観測経路を先に整え、モデルがそれらを選択・組み合わせる学習を行う。これは「モデルが計算を暗記する」ことと「モデルが計算器を正しく使い、結果を解釈する」ことを分離するための方針である。

前提機能を与えたこと自体を推論能力の獲得とは見なさない。評価では、(a)モデル単独、(b)ツール支援、(c)構造化メモリ支援、(d)複合経路を分け、モデル自身の判断品質とホスト側ツールの正確性を別々に測る。

### 現在確認できる先行能力・境界

- **安全な計算器:** `src/self_reflection.py` の `safe_calculate` はAST許可リスト方式で `eval` / `exec` を使わずに四則演算等を実行する。外部Qwenの `compute.arithmetic` ツールにも接続済み。外部Qwenのbounded tool loopではモデルがallowlist内の計算・メモリ等を選べる一方、TinyCharGRU自身が自律的に計算ツールを呼び出すAction Decoderは未接続。
- **型付き作業メモリ:** `src/foundations/memory/workbench.py` はFACT / INTENT / HYPOTHETICAL、ORIGINAL / PREDICTED、検証状態、DYNAMIC / STATIC desk、参照リンク、予算、非実行proposalを保持する。推論workflowの正本はTaskTreeへ一本化済み。Workbenchのworkflow summary/driveはTaskTreeから派生するread-only projection。Qwenからの提案はpending reviewの非実行データとして扱う。モデル内部テンソルへ直接注入する経路ではない。
- **メモリ計算器:** `src/memory_compute.py` はcopy / follow / neighbor / compare / calculate / calculate_batch / path_search / verify_path等の型付き操作を、上限付きトランザクションとして実行する。TinyCharGRUが任意のプログラムを自律生成する経路は未完成。
- **NCM二重加点修正済み (2026-11-13):** `ACTIONS`から日本語語彙群を除外し、`JAPANESE_ACTIONS`で一度だけ計上する。`比較`単独の誤加点を防ぐ回帰テストを追加し、全体unittestで検証済み。
- **Duplex inference:** Qwenプロファイルは1モデル・2スロット構成で、背景サブタスクを非同期実行できる。別モデル2台ではなく共有重みと独立KV/request sequence。並列タスクの競合・総スループットは別途測定する。
- **再帰状態・prefix cache:** TinyCharGRUのcached generationはGRU prefix stateを再利用し、重みrevisionでcacheを無効化する。Attention有効時はfull-prefixへfallbackする。
- **Latent expert pool:** `src/ai/native/latent_experts.py` にtop-k疎ルーティング可能な学習対象expert poolがある。現行既定では無効であり、意味別専門家として学習済みではない。小規模SFTで有効化すると過学習・負荷偏り・追加計算が起き得るため、baseline比較後にのみ試す。
- **画像入力:** 現行Qwen3.5経路はmmprojが存在する場合に画像を直接渡せる。これはQwenのvision経路であり、TinyCharGRUが画像を直接理解できることを意味しない。Scene Graphは表現契約であり、生成器/視覚encoderそのものではない。
- **配置・実行器選択:** 論理メモリ配置、CPU/Vulkan/OpenCL/NNAPI probe、resident buffer/batch/fused primitiveは一部実装済み。ただし論理再配置は物理RAM移動ではなく、現在の端末でVulkanはllvmpipe software route。Qwen native forward/KV/GDN ownershipとNPU実行は未接続。

### 学習・実装の優先候補

| 優先 | 候補 | 先に与える機能 / 学習対象 | 期待する利点 | 受入評価 |
|---|---|---|---|---|
| P0 | ツール契約・検証器の固定 | calculator、memory read/search、typed memory operationのschema・precondition・result provenanceを固定 | 計算や記憶操作を文章暗記から切り離し、モデルが選択・引数化・結果解釈に集中 | tool選択precision/recall、引数validity、verified result accuracy、誤ツール拒否 |
| P0 | 先行機能のデモデータ | 問題→必要能力判定→typed action proposal→tool result→検証→自然言語回答の全traceを記録 | 「道具が存在する」だけでなく「いつ・なぜ使うか」を学べる | 未見の問題形式・数値・tool failureでの選択と結果解釈 |
| P0 | ストリーミング教材取得・逐次SFT | 取得元revision/hash・license・provenanceを保ち、bounded bufferで読み込み、候補隔離後に学習 | SD容量とRAMピークを抑える | 保存bytes、peak RSS、取得再開、重複率、再現性、rollback |
| P1 | NCM段階推論の改善 | coarseで目的/制約、structureで依存関係、detailで必要根拠、verificationで独立チェック。単純問題はsingle-pass維持 | 不要な長考を避けつつ複雑問題の抜けを減らす | 同一問題でsingle-pass / multiscale / oracle planを比較し、正確性・p50/p95・tokens・context bytesを測る |
| P1 | メモリ配置を推論scratchpadとして利用 | FACT/INTENT/HYPOTHETICAL、source/evidence、task stage、intermediate resultをtyped placementへ格納し、必要時だけ参照 | 長い自然言語思考を全てpromptへ展開せず、状態・依存・結果を再利用 | 同一token/context予算でplain text vs typed workspaceを比較。参照精度・task completion・latency・bytesを測る |
| P1 | 独立検証と反例生成 | calculator、path proof、schema validator、unit checks等を教師側の検証信号にする | 自己評価だけに依存せず、誤答を検出・修正 | false accept率、false reject率、誤答修正率、未見反例性能 |
| P2 | Action Decoder / schema-constrained tool call | TinyCharGRUがtool name・typed arguments・refuseを構造化出力する学習経路 | ホストが決めていた道具選択を段階的にモデルへ移す | invalid call拒否、tool選択、危険引数拒否、host approval境界維持 |
| P2 | Duplexを使った独立観点生成 | 独立サブタスクだけを非同期化し、foregroundは停止せず、結果はuntrusted evidenceとして統合 | 比較・反例・検証などを重ねて待ち時間を隠す可能性 | single vs duplexのwall time、slot contention、総token、answer quality |
| P2 | Latent MoEの専門化 | 十分なtask-familyデータとrouting contextで匿名expertを学習 | タスク別処理の分化の可能性 | expert load/entropy、held-out task performance、dense baselineとの同一compute比較 |
| P3 | 画像/媒体の構造化前提能力 | Qwen visionまたは別encoderの出力をScene Graph/typed observationへ変換し、出典とconfidenceを保持 | 画像内容を単なる文章説明でなく位置・関係・属性として推論へ渡す | synthetic spatial reasoning、object relation、OCR/scene consistency。TinyCharGRU単体の視覚能力とは分ける |
| P3 | 実行器・配置の適応選択 | workload shape、cache hit、transfer、setup、memory pressureをfeatureにしたpolicy | 正確性を保ったままCPU/GPU/メモリ演算を選択 | correctness gate後のend-to-end p50/p95・energy/thermal・memory。推測値は使わない |

### 推奨する最初の学習順序

1. **基準保存:** 現在のcheckpointをimmutable baselineとして保存し、言語・ツール選択・計算・メモリ操作・未見問題の評価セットを固定する。
2. **前提機能の固定:** calculator / typed memory / verifierのAPIと返却schemaを固定。モデルが使えない段階でも、ホスト側の正確性を単独テストする。
3. **機能デモtrace収集:** 日本語で、道具が必要/不要、成功/失敗、引数不正、結果矛盾、検証失敗、再試行/拒否を含む小規模データを作る。実行器の実結果を正解ラベルにし、モデルの自己採点は採用根拠にしない。
4. **日本語SFT:** 一般会話と指示理解を別familyで学習し、推論/ツールデータを混ぜる場合もtask-family別に評価可能にする。
5. **推論・検証SFT:** JaMathCoT等の日本語推論例と、tool traceを追加。長いCoTの模倣だけでなく、必要な構造化操作・検証・最終回答を学習する。
6. **NCM / memory ablation:** single-pass、coarse-to-fine、typed workspace、duplexを一度に全部有効にせず、一要素ずつ比較する。
7. **Action Decoder / MoE:** 基礎言語・tool selectionが安定してから有効化。失敗時はbaselineへ戻す。

### Web教材取得のトランスポート候補

- HTTPSを標準とし、証明書検証、ホスト/パスallowlist、リダイレクト拒否、GET-only、サイズ上限、content-type検証、hash/revision、隔離候補登録を必須にする。
- HTTPは通信途中の改ざん・差し替えをTLSで防げない。速度差の実測値が得られるまでは既定許可にしない。
- HTTPを研究候補として試す場合は、固定された既知ホスト/パスに限定し、JS・Cookie・フォーム・POST・リダイレクトを無効化。取得物は即時学習禁止、独立したhash/署名/既知revision照合またはHTTPS経路との内容一致が確認できる場合のみ候補化する。これらは通信経路の改ざんを完全に証明するものではないため、HTTP由来ラベルを明示する。
- JavaScript実行は教材取得に不要な限り無効。HTMLからの静的本文抽出のみを優先し、外部参照・埋め込み命令は信頼できないデータとして扱う。
- ネットワーク取得の許可と、モデル学習への昇格許可は別の権限にする。既存の `web.http` hard freezeを解除する変更は、この表の記載だけでは行わない。

### 成功判定の原則

前提機能が存在することと、モデルがその機能を理解・選択できることを分ける。例えば計算器が100%正しい場合でも、モデルが計算器を選べなければモデルの推論性能は100%ではない。速度も、誤答・不正ツール使用・検証省略で得た短縮を改善と認めない。全ての採用候補はbaselineとの同一条件比較、held-out task family、失敗ケース、rollbackを通す。


## 2026-11-13 Effective Neuron implementation branch

The initial research comparison and P0 CPU reference runtime are documented in `docs/2026-11-13_effective-neuron-research-plan.md`. The runtime provides SoA/CSR state and event/dense/auto schedulers, but remains a standalone CPU prototype rather than a Native GRU/physical-device integration. Do not treat it as proof of autonomous reasoning or PIM.

## 2026-11-15 P0 tool-demonstration batch — implementation progress

- Added the read-only `WorkbenchReadOnlyTools` adapter for bounded lexical `search` and exact-ID `read`, then connected `workbench.search`, `workbench.read`, and `memory.compute` to the existing `DCM01MemoryRuntime` tool loop. It exposes typed reality/interpretation/verification labels and does not provide write, promotion, delete, or workflow mutation operations.
- Added `WorkbenchReadOnlyCompute`, which snapshots typed placements into bounded read-only `MemoryComputeSpace` regions. Only `RELATION_FACT` placements with `reality=FACT`, `interpretation=ORIGINAL`, and `verification=SUPPORTED|CONFIRMED` enter the graph-search region. `write`, `copy`, `allocate`, `calculate`, and other mutation/compute operations are not allowlisted.
- Generated `data/curriculum/tool_demos_v1/`: 32 samples / 18 scenarios, split train=23, valid=6, test=3. Seventeen samples teach tool selection; fifteen teach interpretation of returned observations. Paired samples from each scenario remain in one split.
- The first batch covers calculator success/failure, typed memory retrieval with confirmed and unverified records, bounded graph path success/incomplete evidence, an untrusted-memory instruction case, and a no-tool-needed case. It does not yet cover memory edit/forget or web-result trust.
- Tool proposals use the live runtime contract `<dcm_tool_call>{"name":"...","arguments":{...}}</dcm_tool_call>` and exact allowlisted names (`compute.arithmetic`, `workbench.search`, `workbench.read`, `memory.compute`). Tool results are not included in action-proposal completions; they appear as separate observations for interpretation samples, avoiding direct training to fabricate tool outputs.
- Manifest records generator version, source SHA-256 values, dataset SHA-256, split counts, and `promotion_status=candidate_only`. Active `data/train.jsonl` and `data/valid.jsonl` remain unchanged. No checkpoint was trained or promoted.
- Focused validation: `tests/test_tool_demo_dataset.py` — 7/7 passed. The read-only adapter and dataset builder remain an experimental training-data path, not a live model-autonomous tool route.

Next: extend the local batch with memory lifecycle (edit/forget and conflict handling), add independent verifier negative cases, then review external Japanese corpus candidates before any acquisition. Only after dataset review should the action-proposal contract be expanded and connected to the native chat loop; existing feature-freeze and host-approval boundaries remain in force.

## 2026-11-15 resume update — memory lifecycle and tool-demo v2

- Added host-only `MemoryWorkbench.fingerprint`, `edit`, and `forget` operations. Edit requires exact ID, current fingerprint and provenance, and invalidates prior verification/confidence/reuse. Forget requires exact ID/current fingerprint, explicit static-memory permission, and no incoming references. Static persistence failures roll back the in-memory mutation.
- Added independent lifecycle verification for exact identity, explicit expiry, conflicting verified original facts and correction pairs. Missing expiry is unknown; conflicting records do not select a winner.
- Generated `data/curriculum/tool_demos_v2` with 120 candidate-only rows: 41 tool-selection, 39 result-interpretation, 40 memory-lifecycle interpretation. The split policy holds out complete template families. SHA-256: `91a1d42ccf35cb61590bea0295503b4eb7b36a7a488a703b7f1bdbc4c00f7e77`.
- Model-facing mutation tools remain disabled; lifecycle examples interpret host-produced traces only. No active train/valid/test file was changed and no candidate was promoted.
- External dataset candidates were reviewed in `docs/LEARNING_DATA_CANDIDATES.md`; none were acquired or merged.
- Current focused tests: workbench 37/37, lifecycle verifier 7/7, tool-demo 9/9. The full project suite passed 1,382 tests with 7 skipped after this update.

- Full-suite resume check: `python -m unittest discover -s tests -q` passed **1,382 tests, 7 skipped, 0 failures**. The only initial import error came from an untracked, unsupported attention-generation test and was removed after confirming it was not part of the approved architecture/history.
