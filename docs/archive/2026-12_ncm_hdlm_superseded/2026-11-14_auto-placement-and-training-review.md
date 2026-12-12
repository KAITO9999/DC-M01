# DC-M01 自動配置・学習経路レビュー（2026-11-14）

> **方針改訂 (2026-11-21):** 本書の「モデルに実行先を選ばせず、ホストが割り当てる」は当時のAutoPlacement v1の設計記録であり、最終的なDC-M全体方針としては置換された。現在の目標は、Hostがfeasible backendとhard maximumを定義し、DC-Mが候補内のrouteを学習・提案し、Host validatorが可用性・権限・parity・resource capを再検証する二段階方式である。本書の実測・実機可用性・fallback・parity基準は引き続き有効。詳細: docs/2026-11-21_dynamic-memory-system-architecture-amendment.md。

## 目的

モデルに実行先を選ばせず、ホストが演算種別・形状・データ量・実デバイス・結果一致・転送込み実測からCPU/GPU/NPUを割り当てる。TinyCharGRUについては、既存のStage-A SFT経路を一般的な言語モデル学習の条件と照合し、完全一致の発生を独立検証する。

## 1. 実行バックエンドの現状とAUTO

### 1.1 実機での可用性

Termux / Android arm64 の今回の実行環境で確認した値:

| 系統 | 実機の状態 | 判断 |
|---|---|---|
| PyTorch | CPU build。`torch.cuda.is_available() == false`。`torch_npu` / ONNX Runtime / TFLite runtimeなし | 今回のGRU学習・逆伝播はCPU |
| OpenCL | loaderはあるがplatform 0 | GPU利用不可 |
| Vulkan / wgpu | llvmpipe CPU software adapter | 物理GPUとしては採用不可 |
| llama.cpp | `llama-server --list-devices` が `(none)` | Qwen3.5推論はCPUへAUTO fallback |
| NNAPI | `accelerator` deviceを列挙できない | NPU演算器として利用不可 |
| Qualcomm QNN / HTP | Termuxプロセスから実行可能なruntime/deviceを確認できず | 利用可能とは扱わない |

CPU負荷中のスナップショットではCPU thermal zonesが約39–43℃、battery zoneが約31.7℃。長時間の最高温度やthermal throttlingを測った結果ではない。

### 1.2 実装したAUTO配置

- `src/foundations/compute/executor.py` に `AutoMemoryExecutor` を追加。小さなベクトル処理はCPU参照へ直行し、既定の対象は16,384要素以上。
- GPU/NPU候補はFeatureFreeze、実デバイス種別、演算初期化、実演算、CPU参照との結果一致を通ったものだけ。
- 演算・サイズ別にCPUと候補を3回ずつ測定。転送・同期・readbackを含むエンドツーエンド中央値がCPUより15%以上速い場合だけ採用。CPUより遅ければCPUを残す。
- 選択後はプロファイルを `(operation, vector_size)` ごとにキャッシュし、64回ごとに参照結果と監査。不一致・例外が出た候補は隔離してCPUへ戻す。
- ルーティング根拠は `selection.workload_routes` に残す。モデル出力・モデルによる自己申告は選択根拠にしない。
- `LlamaServerRunner` は `AUTO` 時に llama.cpp の実デバイス一覧を調べ、物理GPUが確認できれば `-ngl all` と対象deviceを指定。ソフトウェア描画器・未検出・起動失敗時はCPUへ戻す。`chat` / `infer` には要求先・実際の実行先・選択理由を返す。
- `NPU` はQwen/llama.cppで未統合のため、明示選択を拒否。NPUとして確認できないNNAPI acceleratorをNPUと表示しない。

現在の実機AUTO結果はCPU。OpenCLはplatformなし、wgpuはllvmpipe、NNAPI acceleratorなしのため。設計・フォールバックはテストできたが、この端末でGPU/NPU実処理が速くなったという結果はない。

### 1.3 FeatureFreeze

`configs/feature_freeze.json` の `compute.gpu.execute` と `compute.npu.execute` をホスト許可に変更した。ただし許可は実行強制ではない。候補検出・出力一致・性能基準を満たさない場合はAUTOがCPUを選ぶ。各フラグを再凍結すればデバイス探索も停止する。`agent.autonomous_tools`、`web.http`、ファイル・コマンド等の別機能の凍結状態は変更していない。

### 1.4 適用範囲の境界

`AutoMemoryExecutor` が対象にするのは、現時点では独立したベクトル二項演算。任意のTinyCharGRU層やQwen3.5のGated DeltaNet/KV cacheを自動分割してGPU/NPUへ載せる実装ではない。Qwen全演算の適合性、内部state parity、層間転送込み最適化は未実装。今回のPyTorch CPU buildではGRUの学習・逆伝播をGPU/NPUへ移していない。

## 2. 既存学習経路の評価

### 2.1 標準的な言語モデル学習との比較

現在のTinyCharGRU Stage-Aは、prompt/completion教師あり学習、token単位Cross Entropy、padding/target mask、AdamW、seed固定、gradient clipping、validation lossと生成評価を使う。この骨格は小規模なcausal language-model fine-tuningとして妥当な要素を含む。

一方、以下は標準実装との差・注意点:

- 現在のByteTokenizerではUTF-8 byte単位の系列長になる。文字数で生成上限を決めるのは誤り。
- `attention_io_mode` は全時刻間の因果attentionを追加するため、GRU本体とは別に系列長二乗の計算・メモリコストを持つ。今回のデータ系列は合計約873–1,406 bytes。学習時間の大きな要因になり得るが、今回まだ十分な比較ablationを終えていない。
- reward curveの自前LR制御は実験的heuristic。独立に妥当性検証された標準LR schedulerとは扱わない。token validation lossと完全一致を主評価としてログに分離する。
- seed固定は再現性の助けになるが、PyTorchはバージョン・OS・CPU/GPU間の完全再現を保証しない。将来GPU化したときは同じseedでも同一結果とは限らない。
- 小規模データへの反復はtrain記憶を促進し得る。validation完全一致を1つ得ても一般化・Stage-A昇格の証明にはならない。別holdout / testや複数seedの再評価が必要。

Hugging Faceのcausal language modeling例はdynamic padding、masked labels、eval loss/perplexityを含む標準的な流れを示す。重複データの影響はLee et al. (ACL 2022)が報告し、train–test overlapが評価を歪め得ることを示す。今回もexact `(prompt, completion)` のsplit内重複とcross-split重複を検出したため、派生データで除去した。

### 2.2 この実験で実施した修正

1. `score_validation()` の生成長を固定32 tokenから `len(tokenizer.encode(completion)) + 2` に変更。永続ジョブ候補評価も同様。
2. 永続ジョブのbaselineもexperiment指定ByteTokenizerへ移行し、候補と同じtokenizer空間で比較。CharTokenizer active checkpointのASCII等対応行は既存migration関数で移し、未対応byte行は新規初期化として記録。
3. 600/300の元データを変更せず、exact pairをsplit内で重複排除し、train/validation間重複のtrain側だけ除外。派生データはtrain 595、validation 284。元ファイルは不変。
4. per-epoch生成評価は6件（言語ラベル層ごとに均等抽出）、full generation exact evaluationは20epochごとと最終epoch。full validationでexact matchが1件以上になった場合に停止し、停止条件をログへ記録。
5. train loss / full validation token loss / sampled generation / full exact matchを区別。損失低下だけを完全一致成功と扱わない。

派生manifest: `data/curriculum/stage_a_code_next_token_clean/manifest.json`。完全一致重複は除去したが、意味的near-duplicateは検出・除去していない。

### 2.3 実験条件・永続ジョブ

- Config: `configs/experiments/stage_a_code_target.json`
- seed 20261114 / batch 4 / AdamW lr 0.001 / ByteTokenizer / 250 epochs上限
- train 595 / validation 284 / sampled generation 6 / full exact interval 20 / target exact 1
- QAT disabled、RL steps 0、approved-teacher dataなし
- job: `train-20261114-222807-adfc9ee3`
- candidate output: `learning/jobs/train-20261114-222807-adfc9ee3/checkpoints/dc_m01_tiny.pt`
- baseline snapshot: `learning/jobs/train-20261114-222807-adfc9ee3/initial/active_checkpoint.pt`
- auto-promote false。active checkpointへの自動反映なし。専用freezeファイルでtraining/weight mutationだけ許可し、promotionは引き続き凍結。

**2026-11-14 12:51 JST時点でジョブはrunning。完全一致は未確認。** 経過約17分で2epochを完了。epoch 1: train loss 4.4415 / full validation token loss 3.6531。epoch 2: train loss 3.6244 / full validation token loss 3.5745。両epochの6件層化生成評価はexact 0/6。full 284件のexact判定は20epoch周期のため未実施。学習子プロセスはCPU約98%。CPU thermal zonesの前回観測最大は約44℃、battery約32℃。このスナップショット以後の継続温度はまだ未確認であり、長時間安定性やthrottlingの有無は未結論。ユーザー許可により永続workerとして継続中。

## 3. 参考資料

- PyTorch Performance Tuning Guide: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
- PyTorch reproducibility notes: https://docs.pytorch.org/docs/stable/notes/randomness.html
- Hugging Face causal language modeling: https://huggingface.co/docs/transformers/tasks/language_modeling
- Lee et al., *Deduplicating Training Data Makes Language Models Better*, ACL 2022: https://aclanthology.org/2022.acl-long.577/
- Android NNAPI migration guide: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- LiteRT CompiledModel overview: https://developers.google.com/edge/litert/overview
- LiteRT NPU delegate overview: https://developers.google.com/edge/litert/android/npu/overview
- Google Developers Blog, *Smaller apps and faster GPU inference with LiteRT in Google Play services*, 2026-10-28: https://developers.googleblog.com/en/smaller-apps-and-faster-gpu-inference-with-litert-in-google-play-services/

新規Android NPU実行器の既定をNNAPIにしない。NNAPIはAndroid 15からdeprecated。新規のAndroid推論・GPU/NPU候補はLiteRT CompiledModelとベンダーdelegateを調査し、実機でcompile/execution/parity/CPU fallback/latency/energyを確認してから採用する。

### 1.5 TinyCharGRU inference AUTO

- `configs/runtime.json` now records `configured_backend=AUTO` and `user_selected_backend=false` (the active `provider_id=qwen35-memory` uses its separate Qwen profile, also set to AUTO).
- `RuntimeSettings` and `resolve_backend()` accept AUTO for TinyCharGRU. The host only resolves it to GPU when the Vulkan TinyCharGRU probe reports `OK`; otherwise CPU. A successful probe now requires the active model to pass the kernel compatibility check, GPU/CPU output to match, and 3 warm-request end-to-end medians (including Vulkan subprocess/device overhead) to show at least 15% speedup. `compute.gpu.execute` freeze prevents GPU probing. NPU is deliberately not selected because this provider has no integrated NPU inference path.
- Current active checkpoint uses `attention_io_mode=true`, so Vulkan immediately rejects it; observed resolution is CPU with reason `no_verified_faster_compatible_gpu;cpu_fallback`. This is the intended safe outcome, not a failed GPU acceleration attempt.

## 4. 最終検証（2026-11-14）

- Ruff: all checks passed (changed Python scope).
- `python -m compileall -q src tests`: passed.
- `node --check cli/dc-m.js`: passed.
- `git diff --check`: passed.
- JSON: runtime, feature freeze, Qwen profile, experiment, dataset manifest parsed successfully.
- Full test suite: **1,294 passed, 7 skipped, 0 failed**. Non-fatal Android linker warning: Termux cannot access vendor `/vendor/lib64/libSNPE.so`; Python 3.14 also warns about fork from a multithreaded process in one worker test.
- No commit created; existing P6/uncommitted work retained.

### 1.6 Device-specific NPU path for Galaxy S26+ (SCG38)

The earlier runtime result means *Termux cannot access the NPU executor*, not that this phone lacks an NPU. Samsung's Japan product page identifies Snapdragon 8 Elite Gen 5 for Galaxy for S26/S26+; the Samsung device security target maps S26+ carrier model SCG38 to Qualcomm SM8850. Qualcomm's product brief identifies the Hexagon NPU in that SoC.

Google's current standalone LiteRT NPU guide documents the Qualcomm AI Engine Direct Delegate (QNN). The same guide notes Samsung System LSI delegate availability as coming soon; this distinction matters because SCG38 is the Qualcomm variant. The LiteRT `CompiledModel` API is the recommended modern interface. Qualcomm AI Hub also has a published S26 + Snapdragon 8 Elite Gen 5 for Galaxy example using LiteRT 1.4.5 and QNN TFLite Delegate 2.45.0 with NPU as the compute unit; that example is PIDNet image segmentation, not evidence that DC-M01's GRU or Qwen model has a compatible NPU graph.

Most likely integration path:

1. Create a small Android Kotlin service/app module (or native child runtime) using standalone LiteRT `CompiledModel` and Qualcomm AI Engine Direct delegate. Keep it in Android's app linker namespace, not Termux's restricted vendor-library namespace.
2. Expose a narrow local IPC protocol (Unix domain socket or loopback with an authenticated, fixed schema) for tensor input/output, model identity, delegate/device identity, timing, and fallback status.
3. Initially offload only independent, static-shape operations with a supported QNN graph; do not ship arbitrary Python tensors or the entire model blindly.
4. Require provider-confirmed NPU device identity, compilation success, actual invocation, CPU parity, transfer-inclusive p50/p95 latency, memory, sustained thermal/power checks, and per-op fallback before AUTO can select NPU.
5. Extend `AutoMemoryExecutor` with a QNN-backed candidate only after the bridge is implemented and tested. Keep NNAPI as compatibility detection only; it is deprecated from Android 15.

The current session did **not** build that APK/bridge or run a QNN operation. NPU execution remains an integration task, but the S26+ has a documented hardware/software route worth pursuing. Do not extrapolate PIDNet's published NPU timing to DC-M01 workloads.

Additional device/runtime references:
- Samsung Japan Galaxy S26/S26+ processor details: https://www.samsung.com/jp/smartphones/galaxy-s26/
- Qualcomm Snapdragon 8 Elite Gen 5 / Hexagon NPU: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-elite-gen-5
- Qualcomm AI Hub published Galaxy S26 NPU/QNN example (PIDNet; not a DC-M01 benchmark): https://aihub.qualcomm.com/jobs/jp39k4lxp
- LiteRT Qualcomm NPU delegate and current vendor support: https://developers.google.com/edge/litert/android/npu/overview
- LiteRT CompiledModel: https://developers.google.com/edge/litert/overview
