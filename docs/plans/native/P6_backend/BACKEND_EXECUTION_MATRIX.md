# DC-M01 Backend / Operator Execution Capability Matrix
更新: 2026-11-29 (Burn/DARTS and published-model reference adapters)
状態: backend/operator/device compatibility and fallback inventory. This is not the system-wide inference architecture or method-selection policy; those are defined by docs/2026-11-28_unified-inference-architecture.md.

DC-Mは engine/model selection、inference-method composition、physical device placementを別々に扱う。UICLがmethodを提案し、ResourceBudget/Host contractが実行可能なbackend集合を制約する。Qwenのoperator適合性を確認する記録は、Qwenをproduction inferenceに残す方針を意味しない。最終的なQwen production retirementとtest/teacher retentionはUnified Inference architectureに従う。

## 1. 目的と設計原則

DC-M01 の計算経路を、固定の「Vulkan優先」や単一言語への依存から切り離す。実行時のOS／CPU／GPU／NPU／ドライバ／ランタイム／演算適合性を調べ、同じ演算・同じテンソル配置・同じ品質条件で実測した結果から最適な経路を選ぶ。主経路が初期化・実行・品質検証に失敗した場合は、状態を壊さず次候補へフォールバックする。

### 不変条件

1. **API・言語・デバイスを同じ概念にしない。**
   - デバイス種別: CPU / GPU / NPU / DSP / accelerator
   - API・ランタイム: Vulkan / OpenCL / WebGPU(wgpu) / GLES / CUDA / HIP / SYCL / DirectML / QNN / OpenVINO 等
   - 実装言語・接続方式: Rust / Kotlin / C ABI / JNI / Python / WebAssembly 等
   - これらは直交する。RustはCPU命令の実行・API接続・制御を担当できるが、Rustという名前自体はGPU/NPUを意味しない。
2. **デバイス検出だけで利用可能と認定しない。** ライブラリ検出、デバイス列挙、コンテキスト作成、対象カーネル作成、演算実行、参照経路との出力検証を段階化する。
3. **候補を静的な優先順だけで決めない。** 静的順位は未計測時の探索順に限り、適合性を通過した候補はワークロード別の実測値で順位付けする。
4. **フォールバックは層を維持する。** CPU/GPU/NPUという大分類へのフォールバックだけでなく、GPU内のVulkan→GLES/OpenCL等、NPU内のQNN→別プロバイダー等を独立して試行できる。
5. **失敗した経路の部分実行結果を採用しない。** 実行単位をトランザクション化し、失敗／非対応／出力不一致／OOM／タイムアウト時は一時状態を破棄してから次候補へ移す。
6. **測定はモデル・演算・形状・精度・端末状態に束縛する。** 異なる条件の測定値を同一スコアに混ぜない。
7. **論理メモリ状態遷移の最適化ペナルティは0.** ただし物理RAM/VRAM転送量、レイテンシ、帯域、電力、熱、同期コストは独立した実測項目として残す。

## 2. 既存実装との関係・命名整理

| 現在の構成 | 実態 | この設計での扱い |
|---|---|---|
| `src/runtime_backends.py` | CPU/GPU/NPUの大分類、環境検出、DC_*互換設定 | 互換APIを維持しつつ、新しい候補レジストリへ委譲する移行対象 |
| `src/capability_routing.py` | CPU/GPU/NPU単位の測定・報酬ルータ | 測定思想は再利用。ただしAPI/デバイス単位・演算プロファイル単位へ細分化 |
| `src/compute_executor.py` CPU | Python参照演算 | 最終的な正解比較用CPU参照経路として残す |
| `src/compute_executor.py` OpenCL | OpenCL 1.2で基本ベクトル演算 | GPU/CPU/ACCELERATORの実デバイス種別を返す。NPU扱いしない |
| `src/vulkan_gru_backend.py` | TinyCharGRU専用Vulkan推論 | 独立アダプタとして保持。Qwen3.5や一般テンソル演算に対応済みとは見なさない |
| `native/dc_m01_core` | Rust FFIによる制御判断・選択処理 | Rust CPU演算バックエンドとは区別。ベクトル演算FFIを追加する場合は別機能としてテストする |
| `src/state_transition_cost.py` | 論理遷移0、計算コストを相対レイテンシ×負荷で評価 | 転送・電力・熱・メモリ・信頼性の項を追加可能にする |

既存名称のうち `OpenCL_NPU` は将来廃止する。OpenCLはAPIであり、デバイス種別はGPU/CPU/ACCELERATOR等から列挙結果を使う。NPUであるとベンダー仕様・ドライバ・ランタイムの組合せから確認できない限りNPUへ昇格させない。

`DC_CPU/DC_GPU/DC_NPU` は「計算先」ではなく既存のメモリモードとの互換設定である。新規の実行先IDには使わない。

## 3. 環境別バックエンド候補

候補順は探索初期値であり、実測を得た後はワークロード別スコアで再配置する。存在しないドライバやSDKをインストールしたことにはしない。未統合・未検出・検出済み・実行確認済み・品質確認済みを明確に区別する。

### 3.1 Android

| 系統 | 候補ID | 接続・実装方式 | 採用条件と注意 |
|---|---|---|---|
| CPU | `android.cpu.rust_neon` | Rust NDK/JNI、ARM64 NEON、必要ならrten等 | Rustライブラリの実ロードと実演算・参照一致が必要。AndroidではRustをCPU標準候補にする |
| CPU | `android.cpu.kotlin` | Kotlin/JVM、必要に応じてJNI | アプリ側統合・OS API接続に適する。単体でRustより速いとは仮定せず実測比較 |
| CPU | `android.cpu.python_reference` | Python/PyTorch/既存CPU経路 | 信頼できる参照・最終フォールバック |
| GPU | `android.gpu.wgpu_vulkan` | Rust `wgpu` native + Vulkan driver | Rust側の第一候補。wgpu 30ではAndroid/Linux Vulkanはfirst-class、GLESはsecondary/best-effort。物理GPU選択・演算実行・parity確認が必要 |
| GPU | `android.gpu.jetpack_webgpu_kotlin` | AndroidX Jetpack WebGPU Kotlin bindings + WGSL | Androidアプリ統合の第一候補の一つ。2026-10-07時点で1.0.0-alpha06。公式はcompute/ML用途を案内するがalpha版のため実機テストで判断 |
| GPU | `android.gpu.vulkan_ndk` | Vulkan NDK + Rust/C ABIまたは既存nativeコード | GPU computeを直接制御。対象シェーダー・同期・バッファ管理まで実測する |
| GPU | `android.gpu.opencl` | OpenCL ICD/ベンダードライバ | Adreno等の対応とTermux/アプリプロセスからのロード可否を個別確認。現在の基本演算アダプタは存在するが、以前の環境監査ではプラットフォーム列挙不可 |
| GPU | `android.gpu.gles31_kotlin` | Kotlin + OpenGL ES 3.1 compute shader | Kotlin/Java中心でGPU computeを記述する公式SDK経路。Vulkanほど低水準ではないが統合しやすさを比較する |
| GPU | `android.gpu.tflite_delegate` | TFLite GPU delegate | 対象モデルと演算対応を確認。Vulkanコンテキスト／共有メモリが自動的に既存DC-M01側と共有されるとは仮定しない |
| NPU | `android.npu.qualcomm_qnn_htp` | Qualcomm AI Engine Direct / QNN HTP | Snapdragon/Hexagon対応機種、QNN SDK・デバイスライブラリ・モデル変換と実行条件が揃う場合のみ候補 |
| NPU | `android.npu.vendor_runtime` | Samsung/他SoCベンダー固有ランタイム | 公式に取得できるSDK/API・対象SoC・利用許可・モデル形式を確認できた場合のみ独立アダプタ化 |
| NPU | `android.npu.nnapi_legacy` | NNAPI | 旧互換用。Android 15以降非推奨のため標準の新規経路にしない |

AndroidのGPU候補は三層に分ける。第一にRust `wgpu` native（Vulkan backend）をネイティブ実行候補、第二に公式Kotlin bindingを持つAndroidX Jetpack WebGPUをアプリ統合候補、第三にKotlin GLES 3.1とVulkan NDKを別API候補とする。Jetpack WebGPUは2026-10-07時点で`1.0.0-alpha06`のalpha段階なので、安定版と同じ扱いにはしない。Vulkan固有の制御が必要ならNDK側に置き、KotlinからはJNI経由で接続する。Rust `wgpu`のAndroid/Linux Vulkan backendはfirst-class、GL backendはsecondary/best-effortとして扱い、同じWGSLでもbackendごとに実測・parity確認する。

### 3.2 PC

| 系統 | 候補ID | 主な環境 | 注意 |
|---|---|---|---|
| CPU | `pc.cpu.rust_native` | Windows/Linux/macOS | 最初のCPU実装。x86_64 SIMD/ARM64 NEONを実行時検出し、命令非対応時に安全なスカラーへ戻す |
| CPU | `pc.cpu.python_reference` | 全対応OS | 正解参照・最終フォールバック |
| GPU | `pc.gpu.cuda` / `tensorrt` | NVIDIA | ドライバ・CUDA・TensorRT・対象演算を個別確認 |
| GPU | `pc.gpu.rocm_hip` | AMD対応環境 | OS/カード/ドライバの対象範囲に依存 |
| GPU | `pc.gpu.sycl_level_zero` | Intel GPU等 | oneAPI/SYCL対応と演算カバレッジを確認 |
| GPU | `pc.gpu.directml` | Windows | GPUアダプタと対応演算を確認。NPUと混同しない |
| GPU | `pc.gpu.vulkan` | Windows/Linux | ベンダー横断候補。対象演算の実装が必要 |
| GPU | `pc.gpu.opencl` | 対応GPU | API/ICDの存在だけで高速とは判断しない |
| GPU | `pc.gpu.wgpu_native` | Windows/Linux/macOS | D3D12/Vulkan/Metal/OpenGL等を選ぶRust共通層。基盤APIを個別計測 |
| GPU | `pc.gpu.metal` | macOS | Apple GPUに対するnative候補 |
| NPU | `pc.npu.openvino` | Intel NPU搭載PC | NPUドライバとOpenVINO NPU pluginが必須。compile/cache/first-inferenceを別測定 |
| NPU | `pc.npu.qualcomm_qnn` | Qualcomm NPU搭載PC | QNN対応ハードとランタイムが必要 |
| NPU | `pc.npu.vendor` | その他 | ベンダーSDK/APIを確認後に個別追加 |

PC候補もOSだけで決めない。例えばWindowsではCUDA/HIP/SYCL/DirectML/Vulkanが実際のGPUと対応するか調べ、Linuxではドライバとデバイスノードを確認する。macOSではMetal/CoreMLを別扱いにする。

## 4. Rust・Kotlin・WebGPUの位置付け

- **Rustは優先する実装言語／ネイティブ統合層。** PCではRustネイティブCPU経路を第一候補にし、AndroidではRust NDKライブラリをJNIから呼べる構成を第一候補の一つとする。言語がRustであることのみを理由に高速扱いしない。
- **KotlinはAndroidのOS統合層。** アプリライフサイクル、権限、温度・バッテリー等のサービスに加え、AndroidX Jetpack WebGPUのKotlin API、GLES 3.1を比較する。Jetpack WebGPUは公式にGPU compute/ML用途を掲げるが、現時点ではalpha版として別IDで測る。VulkanはNDK側に分離する。
- **wgpu nativeはRustネイティブの共通GPU API。** Android/LinuxのVulkanはfirst-class、GLESはsecondary/best-effort。WindowsではD3D12/Vulkan、macOSではMetal等へ広げられるが、各backendの機能差・制限は残るため、`wgpu_vulkan`、`wgpu_gles`、`wgpu_dx12`等を独立した測定対象として記録する。
- **ブラウザWebGPUとは別経路。** wasm/browser WebGPUはブラウザ権限・API/データ受け渡し・ブラウザプロセス制約がある。Termux/PCのネイティブ推論本体と同列の第一候補にせず、必要な場合だけ独立アダプタにする。
- **CPU最適化はRustスカラー→SIMD dispatch→Python参照の順に検証。** Rust標準のportable SIMDは現時点でnightly-onlyであるため、stableのまま使えるライブラリ／アーキテクチャ固有intrinsics／コンパイラ自動ベクトル化を比較する。

## 5. デバイス検出と実行準備の状態モデル

候補ごとに少なくとも以下を持つ。

1. `not_applicable`: OS/SoCが対象外
2. `not_found`: loader/device/runtimeなし
3. `detected`: ライブラリまたはデバイスは検出した
4. `enumerated`: 実デバイス情報まで列挙できた
5. `initialized`: context/device/queue作成に成功
6. `kernel_ready`: 対象演算のkernel/model compileに成功
7. `execution_verified`: 実入力で計算が完了
8. `parity_verified`: 参照経路との数値・挙動一致が許容範囲
9. `benchmark_qualified`: 条件を固定した反復測定を完了
10. `quarantined`: parity mismatch、driver fault、OOM等で一時隔離

「ライブラリが存在する」「GPUが列挙できる」「GRUが動く」「Qwen3.5の全演算が動く」は別の事実として扱う。

## 6. フォールバック・実行トランザクション

`BackendAdapter`共通契約の案:

- `probe(environment) -> ProbeReport`
- `supports(op, dtype, shape, layout, model_arch) -> SupportReport`
- `prepare(plan) -> PreparedExecutor`
- `execute(input_state, op_or_subgraph) -> ExecutionOutput`
- `synchronize() -> Completion`
- `close()`

各呼出しは独立して例外・タイムアウト・デバイスロスト・OOM・未対応演算・検証不一致を返せるようにする。未実行と実行失敗を区別する。

実行順:
1. OS/arch/実デバイス/ドライバ/ランタイム検出
2. 対象演算・データ型・shape・レイアウト・モデル層で候補を絞る
3. 既存測定があれば適合性と性能スコアで順位付け。なければその環境の探索初期順位を使う
4. scratch stateへ実行
5. 完了同期、結果・状態fingerprint・数値許容誤差を検証
6. 成功時だけstateをcommitし、性能記録を更新
7. 失敗時はscratchを破棄し候補を隔離、次候補へ移る
8. 全候補失敗時は参照CPUへ戻す。参照CPUすら失敗ならエラーを返し、破損状態を黙認しない

層を分割する場合、Qwen3.5の層・演算ごとの対応状況を記録し、GPU/NPUとCPU間を頻繁に往復する分割は転送・同期コスト込みで評価する。単に多数のデバイスを同時利用しても高速になるとは限らない。

## 7. Qwen3.5向け演算適合性

現段階のGRU Vulkan executorをQwen3.5に流用できるとはしない。Qwen3.5の実行状態と演算を個別管理する。

候補演算・状態:
- Gated DeltaNetのrecurrent state / delta update
- short convolution history
- full-attention KV cache
- Q/K/V projection、normalization、RoPE
- attention score/softmax/value aggregation
- gated MLP、matmul、quantized matmul
- state layout、cache update、必要な同期・copy

初期段階ではモデル全体を一つのバックエンドに載せる前に、演算単位の参照実装と数値一致試験を用意する。モデル全体の出力一致だけでなく、各層の状態一致／許容誤差も追跡する。どれかが非対応ならその演算または層をCPUへ戻す。分割による転送コストが利益を上回る場合は、同じデバイス上にまとめるかCPUを選ぶ。

## 8. 実測・最適値探索

### 8.1 測定条件の分離

少なくとも次の条件を別プロファイルで測る。
- cold start / runtime init / kernel compile / warm inference
- 小・中・大ベクトル、行列、sequence length、batch size
- prefill / decode、短い状態更新 / 大きなバッチ処理
- FP32 / FP16 / BF16 / INT8等、実際に許される精度
- CPUのみ、GPUのみ、NPUのみ、ハイブリッド
- host↔device転送を含むend-to-end、演算だけのkernel latency
- アイドル時、通常負荷時、持続負荷時
- Android: 電池駆動／給電、温度、thermal throttling、DRAM転送量の影響
- PC: 電力制限、GPU VRAM圧力、PCIe転送、バックグラウンド負荷

### 8.2 保存する指標

- latency: p50/p90/p95/p99、first inference、compile、warm-up
- throughput: token/s、ops/s、effective bandwidth
- memory: peak host RAM、device memory、temporary allocation、transfer bytes
- correctness: exact parity or max/mean absolute error, relative error, state checksum
- reliability: timeout/OOM/device-lost/build-failure/parity-failure rate
- power/thermal: energy per operation or token, battery/temperature/frequency trend when available
- run metadata: OS/build, CPU/GPU/NPU model, driver/API versions, model fingerprint, kernel fingerprint, workload fingerprint, precision, power mode

少数回の最速値を最適値としない。warm-upを分離し、候補実行順を交互化し、中央値と上位分位を比較する。端末温度が上がった後の持続値を別に測る。測定条件fingerprintを記録し、異なる条件の結果を一つの履歴に混ぜない。

### 8.3 最適化ノブの扱い

初期値をコードに永久固定しない。以下を探索ノブとして保存し、測定で最適化する:
- thread count / CPU affinity / intra-op・inter-op threads
- workgroup size / dispatch count / shared memory / subgroup use
- batch size / sequence chunk / tile size
- prefetch / double buffering / queue depth / async overlap
- memory arena / buffer reuse / pinned/shared memory
- compile/cache options / model cache lifetime
- precision / accumulation precision / quantization profile

探索の目的関数は単一の最小レイテンシにしない。用途別に例えば
`score = latency_weight * normalized_latency + transfer_weight * normalized_transfer + energy_weight * normalized_energy + risk_weight * failure_rate`
の形で計算し、重みは使用目的（応答速度／持続稼働／電池寿命／精度）に紐づける。論理state transition penaltyは常に0のまま、物理転送と実演算は別項にする。

## 9. 参考資料・実装実績（参照日 2026-11-04）

- Android NDK: Vulkan computeはNDK側からアクセスし、Kotlin/Java computeはOpenGL ES 3.1 SDK bindingを利用する説明。
  https://developer.android.com/guide/topics/renderscript/migrate/migrate-vulkan
- Android NNAPI migration: NNAPIはAndroid 15でdeprecated。GoogleはPlay ServicesのTFLiteとAICoreを案内し、NNAPIを新規標準経路にしない。
  https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- AndroidX Jetpack WebGPU: Kotlin向けのGPU graphics/compute API。2026-10-07時点で`androidx.webgpu:webgpu:1.0.0-alpha06`。アプリ統合候補だがalpha版である。
  https://developer.android.com/jetpack/androidx/releases/webgpu
- wgpu 30.0.1: nativeはVulkan/Metal/D3D12/OpenGLを使い、Linux/AndroidのVulkanはfirst-class、GLはbest-effort/secondary。browser WebGPUはwasm target側の別backend。
  https://docs.rs/crate/wgpu/latest
  https://wgpu.rs/doc/wgpu/documentation/features/
- Rust wgpu: native Rust APIがVulkan/Metal/D3D12/OpenGLを利用し、WebAssembly上ではWebGPU/WebGL2を利用する。
  https://wgpu.rs/doc/wgpu/
  https://wgpu.rs/doc/wgpu/documentation/features/
- Qualcomm AI Engine Direct: Kryo CPU、Adreno GPU、Hexagon NPUを個別targetにできる。
  https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk
- ONNX Runtime Execution Providers: CUDA/TensorRT/DirectML/OpenVINO/QNN/WebGPU等をexecution providerとして分離し、演算単位の適用範囲を扱う。provider対応表はstable/previewを分けて読む。
  https://onnxruntime.ai/docs/execution-providers/
- llama.cpp backend matrix: CPU/BLAS、CUDA、HIP、CANN、Hexagon、Metal、OpenCL、SYCL、Vulkan、WebGPU等の実装例。これは実装候補の存在証明であり、DC-M01の性能保証ではない。
  https://github.com/ggml-org/llama.cpp
  https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md
- OpenVINO 2026 NPU device: NPU plugin・driverが必要で、compile/cache/first inferenceを別測定する。THROUGHPUTの推奨inference request数4、LATENCYは1とされるが、Intel NPU plugin固有のガイド値であり他デバイスへ流用しない。NPU turboは持続負荷に推奨されない。
  https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html
- Android向けKhronos Vulkan Compute: モバイルGPUはDRAM転送が電力・発熱へ直結するため、転送量削減とオンチップ保持が重要。
  https://github.khronos.org/Vulkan-Site/tutorial/latest/Advanced_Vulkan_Compute/12_Mobile_and_Embedded_Compute/02_android_compute.html
- TensorFlow Lite GPU delegate: Android GPU delegateはOpenGL ES 3.1以上を要求する資料があり、delegateのoperator coverageを個別確認する必要がある。
  https://android.googlesource.com/platform/external/tensorflow/+/ec63214f098a2bfc87b628219ad0718750d4e930/tensorflow/lite/g3doc/performance/gpu_advanced.md

### 参照の使い方

外部資料に書かれた値は、該当API/SoC/モデル/ドライバの範囲だけで採用する。ベンチマークはDC-M01の実機で再現し、資料の推奨値をそのまま全環境のデフォルトへコピーしない。ユーザー報告はSoC・OS・ドライバ・ビルド・モデル・測定方法を確認できる場合に限り、参考値として追加する。

## 10. 実装順・完了条件

### Phase A: 設計と命名の正規化
- [x] 本書でOS/デバイス/API/言語を分離
- [ ] 既存`runtime_backends.py`の互換名と新規Backend IDを切り離す
- [ ] `OpenCL_NPU`を廃止し、OpenCLデバイス種別を列挙結果に基づいて表す

### Phase B: Backend Adapter/Registry
- [ ] 共通Adapter契約・ProbeReport・SupportReport
- [ ] Android/PC環境検出（Proot/WSL/containerはホストOSと分ける）
- [ ] CPU Rust→CPU参照の確実な経路
- [ ] GPU adapter（Vulkan/OpenCL/wgpu/GLES/Jetpack WebGPU）を個別モジュール化
- [ ] NPU adapter（QNN/OpenVINO/vendor runtime）を個別モジュール化
- [ ] 未実装候補を「利用可能」と誤表示しないテスト

### Phase C: 実行時フォールバック
- [ ] 支持演算・dtype・shape・model architectureによる候補フィルタ
- [ ] 例外・OOM・timeout・device lost・parity failure時の次候補試行
- [ ] scratch state / commit・rollback
- [ ] 最後のCPU参照経路と故障隔離

### Phase D: Qwen3.5 operator mapping
- [ ] Gated DeltaNet / convolution history / attention KV / MLP等の演算カバレッジ
- [ ] 層・演算ごとの状態fingerprintと数値一致
- [ ] GPU/NPU分割時の転送コスト測定

### Phase E: benchmark/tuning
- [ ] 条件fingerprint・環境情報・測定値の保存
- [ ] cold/warm・短期/持続・負荷/温度を分けて測定
- [ ] p50/p95/p99・throughput・energy・memory・correctness比較
- [ ] 測定で最適値が変わることをテスト
- [ ] 外部資料値とDC-M01実機値を別カラムで保持

**完了と呼ぶ条件:** 候補列挙ができるだけでは未完了。実機で同一ワークロードのCPU参照と演算一致を確認し、フォールバックを失敗注入で確認し、持続負荷を含む測定から経路を選べること。Qwen3.5については各主要演算と内部状態の適合性確認が済むまで「Qwen3.5対応」と表示しない。

## 11. 現在の実装状態（本書作成時点）

- Python CPU参照演算は存在。
- OpenCL基本ベクトル演算とCPU parity fallbackは存在。ただし実機OpenCLの検出・実行は環境依存。
- Vulkan TinyCharGRU専用経路は存在。Qwen3.5への対応は未実装。
- Rust FFIはルーティング等の制御計算。汎用テンソル／ベクトル演算バックエンドとしては未確認。
- Rust wgpu Vulkanには小規模ベクトルcomputeの実装・実機プローブを追加中。Qwen演算は未対応。Jetpack WebGPU Kotlin、GLES、QNN、OpenVINO NPUのDC-M01アダプタは未実装。
- 現在確認できた実行環境はAndroid ARM64のProot。HyAI BridgeはOFFLINEで、ホストTermux環境を明示的に選択する経路は現在の接続位置から拒否された。PC環境の検出・実測は未実施。
- したがって、本書は設計・検証契約であり、全候補が完成済みという意味ではない。

## 10. Android実機測定・実装状況の更新（2026-11-04）

この節は設計上の候補と、現在のTermux Android環境で確認できた事実を分離する。測定ファイルは reports/ に保存した。

### 10.1 現在確認できた実装

| 経路 | 現状 | 根拠・制限 |
|---|---|---|
| Python CPU reference | 実行・参照確認済み | CPUExecutor。小さい処理と最終fallback |
| Rust CPU native | Rust FFIロード、連続array('d')バッファのin-place実行を確認 | RustCPUExecutor。コピー付きlist FFIとは別API |
| Rust wgpu + Vulkan GPU | Adreno 840で初期化・実演算・CPU照合を確認 | RustWgpuExecutor。現状はf32 vector binaryのmicrobenchmark。Qwen演算適合性を意味しない |
| OpenCL GPU | 一般実装・probe・CPU fallbackはあるが、この端末ではusable GPU execution未確認 | GPU device列挙と実演算/parityを通すまで採用しない |
| Qualcomm QNN / HTP NPU | SDK/runtime検出を保守的に区分するprobeのみ | vendor stubや一部SDKファイルは実行可能なNPU経路の証明ではない。モデル変換・HTP実行・parityは未実装 |
| Kotlin / AndroidX Jetpack WebGPU | 設計候補 | 現行DC-M01実装・実機比較には未統合 |
| Kotlin GLES 3.1 / Vulkan NDK | 設計候補 | 現行DC-M01実装・実機比較には未統合 |
| PC Rust CPU / GPU / NPU providers | 設計候補 | PC環境での実行確認・ベンチマークは未実施 |
| Qwen3.5 state executor | 未実装 | GRU/Vulkanやvector executorをQwen3.5のGated DeltaNet/KV状態実行と見なさない |

AUTOは現在、ワークロードに適合する資格済み測定プロファイルがない場合、Python CPU referenceを選ぶ保守的動作に変更した。RustはRUSTとして独立選択できる。WGPU/OPENCLは実GPUの列挙・実演算・CPU照合を確認した場合のみ選択し、失敗または不一致時はCPUへfallbackする。アクセラレータは初回の演算/shapeごとにCPU照合し、以後も設定した間隔で監査する。これは全演算・全形状の永続的な品質保証ではない。

### 10.2 Android CPU crossover microbenchmark

環境: Android / aarch64 / android_proot / Python 3.14.8 / Rust native FFI。演算はf64連続配列のadd、interleaved測定、17 repeats、3 warmups。数値はp50 ms、Rust列は既存バッファへ直接出力するin-place API。結果: reports/backend_benchmark_android_cpu_crossover_2026-11-04.json。

| 要素数 | Python p50 (ms) | Rust in-place p50 (ms) | Python/Rust |
|---:|---:|---:|---:|
| 16 | 0.007396 | 0.015053 | 0.49x |
| 32 | 0.013803 | 0.016042 | 0.86x |
| 64 | 0.026927 | 0.016511 | 1.63x |
| 128 | 0.062760 | 0.021354 | 2.94x |
| 192 | 0.095052 | 0.023646 | 4.02x |
| 256 | 0.118959 | 0.025885 | 4.60x |
| 512 | 0.225885 | 0.033854 | 6.67x |
| 1,024 | 0.501407 | 0.052968 | 9.47x |
| 4,096 | 1.818021 | 0.160729 | 11.31x |
| 8,192 | 3.975365 | 0.370104 | 10.74x |
| 16,384 | 10.275729 | 0.736406 | 13.95x |
| 32,768 | 25.727865 | 2.335729 | 11.02x |

このプロファイルでは16～32要素はPython referenceが優位、64要素からRust in-placeが優位だった。ただし32要素は差が小さく、測定ノイズや実際の呼び出し側のデータ形式により変動し得る。従って「64要素」を全演算・全端末の固定境界とはしない。測定profileに紐づく初期候補値であり、実際のランタイム統合ではデータ変換・所有権・呼出し頻度も含めて再測定する。

Rust list FFIはlist変換・結果allocation込みであり、in-place APIと同一条件ではない。in-place優位は、呼出し元が互換な連続f64バッファをすでに所有している場合に限る。

### 10.3 Android GPU microbenchmark

環境: 同上、GPUはAdreno 840 / Vulkan。比較はPython CPU f64、Rust CPU f64、Rust wgpu Vulkan f32。GPU時間はhost→device転送、dispatch、同期、readbackを含む。初期化時間は別記。結果: reports/backend_benchmark_android_2026-11-04_v3.json。

| 演算 | 要素数 | Python CPU p50 (ms) | Rust in-place p50 (ms) | wgpu Vulkan p50 (ms) |
|---|---:|---:|---:|---:|
| add | 16 | 0.012239 | 0.030000 | 0.732656 |
| mul | 16 | 0.011718 | 0.025572 | 0.653854 |
| add | 256 | 0.125104 | 0.040261 | 0.913177 |
| mul | 256 | 0.130572 | 0.032240 | 0.875208 |
| add | 4,096 | 2.066667 | 0.196667 | 6.643802 |
| mul | 4,096 | 3.319688 | 0.316875 | 8.991145 |
| add | 32,768 | 14.817239 | 1.157291 | 36.419844 |
| mul | 32,768 | 26.969010 | 2.374531 | 57.909843 |

この単純なベクトル演算・readbackを伴う条件ではGPUはCPUより遅かった。GPU全体を不採用とする結論ではない。行列演算、複数演算をまとめたsubgraph、GPU上に状態を保持してreadbackを減らす場合は別条件として測定する。今回のベンチマークはQwen3.5のprefill/decodeやGated DeltaNet状態更新の性能を表さない。

### 10.4 検証

2026-11-04の再開時にPython unittest全体を実行し、453 tests passed、1 skippedを確認した。Rust wgpu実機テストでは異なるvector sizesの演算とCPU parityを確認した。これは現行テスト群の合格であり、未実装のKotlin/WebGPU、QNN/HTP、PC provider、Qwen3.5 state executorの動作保証ではない。

測定は温度・電力・長時間thermal throttlingを統制していない。今後の性能値は、cold/warm、持続負荷、入力サイズ、演算形状、精度、データ転送込み/なしを別profileにして追加する。


## 12. Workload-local adaptive placement update (2026-11-13)

The compute-side implementation is documented in `docs/2026-11-13_p6-local-placement-runtime.md`. It adds `WorkloadDescriptor`, `ExecutionMeasurement`, `WorkloadPerformanceLedger`, `WorkloadAwareScheduler`, and `PlacementLedger`; `ResidentMemoryStore` can optionally commit mirror versions after successful uploads.

Placement is local to a workload/subgraph profile rather than a whole-model switch. Profiles distinguish operation type, complexity, volume, arithmetic intensity, dtype, shape, layout, sparsity, magnitude buckets for operations/FLOPs/bytes/dependency depth/parallelism, statefulness, and subgraph ID. The scheduler requires at least three parity-verified samples and an 80% default completion rate, scores all commonly measured dimensions, and accepts a model proposal only inside capability/freeze/resource constraints. Unmeasured telemetry stays unknown; it is not replaced with zero.

This is an API/runtime primitive, not proof of current autonomous TinyCharGRU routing. The model action path is not yet wired to emit the structured `model_choice`. The dispatch tests use injected executor callables and verify commit/rollback callback ordering; actual device adapters are not yet wired to scratch-state transactions. The current environment probe selected llvmpipe rather than a hardware GPU, and no integrated NPU was available. OS-enforced isolation remains unverified. Therefore P6 remains incomplete.

## 13. 2026-11-14 AUTO placement implementation update

`AutoMemoryExecutor` now covers verified CPU/GPU/NPU vector binary operators. It probes only host-authorized candidates, requires reference parity and an end-to-end median speedup of at least 15% over CPU across three repeats, caches routes per operation and vector size, and audits every 64 calls. It is not a general neural layer placement engine. Current device probes reported no OpenCL platform, llvmpipe software Vulkan adapter, no llama.cpp devices and no NNAPI accelerator. Thus current AUTO routes remain CPU.

`LlamaServerRunner` model inference AUTO chooses llama.cpp GPU offload only after a physical GPU appears in `--list-devices`; software renderers are rejected, and failed AUTO GPU startup retries CPU. NPU is not claimed for llama.cpp. `Qwen3.5` and TinyCharGRU model-level GPU/NPU operators, state transfer and mixed-device execution remain incomplete.

Android runtime direction: NNAPI was deprecated in Android 15. Keep any NNAPI adapter as guarded compatibility only; evaluate LiteRT `CompiledModel` and vendor delegates for future Kotlin/native integration. LiteRT's available GPU/NPU providers vary by vendor and API; API selection alone does not prove actual NPU execution. Require driver/runtime confirmation, operator support, compile success, execution, output parity, end-to-end transfer-inclusive performance and CPU fallback on each supported device. References: Android NNAPI migration https://developer.android.com/ndk/guides/neuralnetworks/migration-guide ; LiteRT CompiledModel https://developers.google.com/edge/litert/overview ; LiteRT NPU delegates https://developers.google.com/edge/litert/android/npu/overview .

## 14. TinyCharGRU model inference AUTO

`RuntimeSettings.configured_backend` now supports `AUTO`. The host uses `detect_backends()` and `resolve_backend()`; a GPU route requires the active TinyCharGRU checkpoint to be compatible with the existing Vulkan GRU kernel, exact CPU/GPU output parity, and a 3-repeat median end-to-end speed advantage of at least 15% including Vulkan process/device overhead. FeatureFreeze blocks probing. NPU is excluded until a real NPU inference provider is integrated. The current checkpoint has `attention_io_mode=true`, which the existing Vulkan kernel rejects, so current AUTO resolves to CPU. This is distinct from the memory-graph vector AUTO and the external Qwen llama.cpp AUTO route.

## 15. Galaxy S26+ SCG38 NPU integration direction

SCG38 is the Qualcomm SM8850 Snapdragon 8 Elite Gen 5 for Galaxy variant, which contains a Hexagon NPU. Termux currently cannot load the vendor QNN/HTP runtime, so the current Python process does not have an NPU executor. Google documents Qualcomm AI Engine Direct (QNN) as an available standalone LiteRT NPU delegate; the Android Kotlin `CompiledModel` route is a better fit than trying to force Termux to load vendor libraries. Samsung System LSI delegate notes do not apply to this Qualcomm carrier variant. A local Android service bridge with constrained IPC can expose compiled supported ops to DC-M01. Require actual NPU identity, compilation/execution, output parity, transfer-inclusive latency/energy, and CPU fallback before adding a QNN candidate to AUTO.

### 2026-11-15 actual probe snapshot

- OpenCLExecutor: platform_count=0, device_count=0; vendor driver exists at /vendor/lib64/libOpenCL.so but dlopen fails because the Termux process default linker namespace cannot access it. Reason: vendor_driver_present_but_android_namespace_blocked.
- NNAPI: one nnapi-reference CPU device (driver SCG38KDU1BZI9, feature level 1000008), accelerator_count=0, execution_verified=false.

## 16. LiteRT generic tensor-graph route (2026-11-28 feature branch)

This implementation is isolated on `npu-generic-tensor-adapter`; it does not alter the default `main` runtime path.

- Reuses the existing **DC-M01 Local Accelerators** Android APK and its UID-gated local socket. No second APK or alternate security boundary is introduced.
- Adds a named multi-input/multi-output LiteRT graph request with bounded `float32`, `int32`, `int8`, `bool`, and `int64` tensors, static shapes up to rank eight, and named TFLite signatures. Model, tensor counts, names, shape, dtype and payload sizes are validated on both sides.
- Exposes `LiteRTTensorGraphExecutor` from `src/foundations/compute/litert_npu_sidecar.py`. It is a task-local adapter callable by the existing `WorkloadAwareScheduler` and `ComputePlacementPlanner`; the separate `compiled_tensor_graph` capability family does not promote NPU for TinyCharGRU/Qwen `model_inference`.
- `runtime_backends.detect_backends()` probes the already-running APK service and reports `LiteRT_CPU/GPU/NPU` separately from the legacy `NPU_Runtime`. It does not start the APK service.
- The APK retains named input/output TensorBuffers in its existing bounded model-session cache. The TFLite model itself is uploaded once per client/cache lifetime, stored under a SHA-256-derived private cache name, and referenced by digest on subsequent calls. A dedicated cache-miss status triggers one inline re-upload; old APKs fall back to the established inline operation.
- Model-file cache is capped at three entries and avoids evicting files backing active compiled sessions. Per-request tensor values still cross the local socket; this does not provide zero-copy state or an NPU-resident recurrent-state handle.

### Evidence boundary / remaining work

- `LiteRT_NPU=OK` means that the service reports a ready QNN runtime and an enumerated NPU accelerator. It is not a per-operator HTP placement proof.
- In pinned LiteRT 2.3.2, requesting only `Accelerator.NPU` internally adds `Accelerator.CPU` to permit partially compiled graphs. The adapter therefore reports `cpu_partial_compilation_allowed=true`, leaves `npu_execution_confirmed=false`, and does not claim CPU fallback is disabled. A completed `CompiledModel.run()` is not enough to assert all operators executed on HTP.
- OPTRACE can be requested, but this APK change does not yet parse per-operator trace records into a verified placement map.
- The current native model is not an exported HMDLM/H-Net graph. This adapter can run compatible TFLite graph exports; exporter integration, operator coverage/compilation, numerical validation, and model-quality evaluation remain separate gates.
- TensorBuffer objects are session-local; opaque state handles, NPU-side recurrent-state retention, `ResidentMemoryStore` integration, and directional CPU↔HTP transfer latency/physical byte accounting are not implemented by this slice. End-to-end latency and the tensor payload sizes are not substitutes for device-side transfer telemetry.
- Hardware execution on SM8850/Hexagon v81 must be verified on the physical device with the user-imported QAIRT runtime. CI validates protocol, host logic and APK build only.


> **HISTORICAL / SUPERSEDED — 2026-12-10:** This isolated NCM/H-Net exporter route is retired. HMDLM has no LiteRT exporter or Android model integration. The details below are retained only as historical evidence.

## 17. NCM / H-Net fixed-shape LiteRT route (2026-11-28 isolated development)

This route is developed in the detached worktree based on `npu-generic-tensor-adapter`; it does not update `main` or the existing active NCM/H-Net worktree.

- `src/ai/native/litert_export.py` exposes three tensor-only signatures: `hnet_prefill`, `ncm_step`, and `hnet_denoise`. The NCM step receives H-Net latent memory; the denoise step reuses the same prefill memory/context/boundary outputs rather than re-encoding the prefix for every block.
- H-Net variable-length chunk routing is represented as a fixed-capacity tensor program. The host retains stream boundaries, variable-length chunk orchestration, NCM hierarchy iteration, diffusion timestep/sampling schedule, and token updates.
- The local GRU is expanded into primitive gate matmuls/Sigmoid/Tanh. Transformer encoder/decoder layers are expanded into Q/K/V matmuls, boolean mask, softmax, output projection, residual/norm and FFN ops. This bypasses fused PyTorch GRU/MHA runtime paths; it is an export-compatibility choice, not a measured speed improvement.
- `scripts/export_ncm_hnet_litert.py` requires a provenance-validated `NCMConditionedBLT` checkpoint whose BLT component is `HNetBLTDiffusionModel`. It verifies checkpoint file identity/SHA before and after conversion, runs CPU LiteRT interpreter parity, enforces the APK size limit, and publishes a SHA-versioned model plus atomic manifest.
- `src/ai/native/litert_graph_session.py` verifies manifest/model/checkpoint provenance and every signature IO contract, checks `FeatureFreezeController` before NPU/GPU work, then calls the existing named-tensor IPC. It does not own decoding/sampling policy and does not fall back silently.
- Android uses a shared `CompiledModel` per model digest/accelerator/profile; signature-specific TensorBuffers are lazily retained (maximum eight signatures per session), with at most three compiled graph sessions and three private cached model files.

### Verification status

- 27 host tests pass in the isolated worktree: 10 graph parity/export tests and 17 exporter/session contract tests. The torch-export parity test also passed five consecutive isolated runs after fused Transformer attention was replaced with explicit primitive attention.
- The bundle/export tests use an injected fake converter and a synthetic test checkpoint. They do **not** create a valid `.tflite` FlatBuffer or demonstrate HTP compatibility.
- No approved trained `NCMConditionedBLT` checkpoint with matching tokenizer and full provenance was found in the searched checkpoint/experiment paths. Therefore no real NCM/H-Net `.tflite` model has been produced yet.
- The existing Local Accelerators APK shared-CompiledModel Kotlin patch remains unbuilt in this environment. GitHub Actions has repeatedly failed before starting a runner (`runner_id=0`, zero steps); latest Kotlin/Lint/APK status is unverified.
- No physical SM8850/QNN/HTP compilation, numerical runtime comparison, OPTRACE operator-placement inspection, transfer-direction timing, or recurrent-state-resident handle has been verified. Keep NPU placement marked unproven; the LiteRT 2.3.2 NPU request may permit CPU partial compilation.


## 12. Burn × DARTS experimental slice (2026-11-29)

| Component | Current capability | State / boundary |
|---|---|---|
| Burn Flex CPU | float32 matrix multiplication through `native/dc_m01_burn` C ABI | Source implemented; Rust build and exported-library smoke test are assigned to GitHub Actions, not yet executed |
| Burn WGPU/Vulkan | Imports the existing native WGPU `Instance` / `Adapter` / `Device` / `Queue` through `WgpuSetup` | Shares the underlying `wgpu::Device` and queue; Burn registers a separate CubeCL runtime/server and allocator. This does not share tensor allocations or provide resident-buffer reuse |
| StarPU-compatible DARTS | DAG dependencies, backend candidate constraints, directional transfer costs, output writeback and optional read-mirror eviction | Existing project planner reused; it is not the upstream StarPU C runtime |
| `BurnDartsExecutor` | Matrix-multiply task graph with CPU Flex or Burn WGPU execution | Host-owned inputs and host-materialized outputs only. WGPU uploads each input and reads each output back; actual byte counters are compared with planned transfer bytes |
| HMDLM / H-Net | PyTorch reference architectures | Not yet routed through Burn. Current Burn operator coverage is too narrow for model-level migration; H-Net and HMDLM remain separate models |

Production routing remains disabled until Rust build/link, CPU parity, physical WGPU execution, transfer-inclusive benchmarks and failure/fallback tests pass. Existing GPU-resident handles are rejected rather than copied under a false zero-transfer assumption. NPU execution is not part of this slice.
