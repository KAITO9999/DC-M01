# DC-M01 作業再開状態（2026-11-06）

## 実行環境と変更保全

- 実作業ディレクトリ: /data/data/com.termux/files/home/DC-M01
- この配置には .git がなく、Git status / commit / diff は使用できない。
- 今回の変更前コピーは backups/2026-11-06-pre-moe-routing-metrics/ に保持。
- 変更差分は上記バックアップとの diff -u で確認した。
- チェックポイント・本番学習データの書き換え、データセットのダウンロードは行っていない。

## 今回完了した変更

### Sparse latent MoEのパディング除外

- src/ai/native/latent_experts.py
  - LatentExpertPool.forward(..., valid_mask=...) を追加。
  - PAD位置はrouter/expertへ渡さず、expert residualは0にする。
  - 全PAD batchを安全なzero-output / zero-auxiliary-lossとして扱う。
  - valid_token_countをstatsに追加。
- src/ai/native/model.py
  - TinyCharGRUが input_ids != PAD_ID をmaskとして渡す。
- src/ai/native/train_sft.py
  - 全training batchからexpert statsを集め、エポック単位で集約。
  - latent_moe.epoch_statsにload、load_fraction、importance、routing entropy、load imbalanceを保存。
  - 既存last_batch_statsは互換用に残す。
- latent_moe.enabledは従来どおり明示opt-inのみ。既定有効化していない。
- 専門家は匿名数値slotのまま。固定意味カテゴリやユーザー指定expert選択を新設していない。

### 文書

- docs/ACTIVE_PATH.md: experimental latent MoEの境界と実装状態を追記。
- docs/2026-11-06_spatial-symbol-datasets.md: <=1GBを意識した空間/2D↔3D/時間/記号データ候補、相乗学習タスク、split設計を記録。
- docs/2026-11-06_memory-compression-audit.md: lossless archive / numeric sketch / semantic context compressionを区別し、意味保持評価を提案。

## 検証結果

- RED: 新規testはaggregate_expert_statsが未実装のため期待どおり失敗。
- GREEN: targeted MoE tests pass。
- SFT integration test test_latent_moe_epoch_metrics_aggregate_all_padded_batches pass。3行・2 batchの学習でエポック統計がhistory JSONLへ保存されることを検証。
- Full suite:
  python -m unittest discover -s tests -p 'test_*.py'
  - 688 tests
  - 19.372 sec
  - 1 skipped
  - 0 failures
- Syntax:
  python -m compileall -q src/ai/native/latent_experts.py src/ai/native/model.py src/ai/native/train_sft.py tests/test_latent_experts.py tests/test_training_integration.py
  - pass
- Scoped lint:
  ruff check --select I,F401,E7,E9 ...
  - pass
- Broader lint flags pre-existing TRY004 validation contracts and E402 caused by the direct-script sys.path bootstrap before project imports. These contracts/order were not altered because doing so risks compatibility.

## 未実証・保留

1. MoEが学習速度/汎化/損失効率を改善するかは未検証。今回直したのはrouting correctnessとobservabilityであり、モデル性能向上の実証ではない。
2. TinyCharGRUは文字単位tokenizerの小規模研究baseline。Transformer型の一般LLM向けMoE実装と同等ではない。
3. 空間データ候補は調査済みだが未取得。ModelNet10の公式容量は未公開、451.47MBは二次掲載値。MOVi-D全体容量も未確認。
4. メモリsemantic compressionは監査・評価設計まで。learned compressorやFP8既定化は未実装。
5. Legacy src/problem_solving.pyの固定名VirtualMoE / specialist memoryは別のExperimental subsystem。dashboardのproblem_analyze / problem_commit control APIから呼ばれ、agent_runtimeのpost-answer curiosity経路もSpecialistMemoryStoreを読み、選ばれたactionによっては固定decomposition adapterを呼ぶ。実configではcuriosity_enabled=true。確認したCLI/primary dashboard HTMLにはexpert-selection UIは見つからなかったが、APIは名前付き結果を返す。現在のanonymous latent MoEと混同せず、互換利用経路とcuriosity behaviorをテストしてから分離・置換する。

6. 3-seed paired smoke comparison completed on the current 80/20 numeric holdout: 8 epochs / 320 updates per run, same fingerprint. Mean exact 15.0% (MoE off) vs 78.3% (on); mean validation loss 0.7369 vs 0.1847. However parameters rise from 21,338 to 87,898 (4.12×), and measured wall time is noisier/slower; this is not evidence of routing-specific gain. Report: reports/experiments/latent_moe_paired_2026-11-06.md and .json. Next requires parameter-matched dense control and more diverse holdout tasks.

7. 厳密寄りの容量対照 Dense residual FFN（87,966 params、MoEとの差68 params）を same 3 seeds / same split / 8 epochs / 320 updatesで実行。Dense FFNはexact 18/20,20/20,18/20 (平均93.3%)、MoEは14/20,20/20,13/20 (78.3%)。mean valid lossはDense 0.0900、MoE 0.1847。したがってMoEは現toy taskで同容量Denseを上回らず、条件付きroutingの利益は未実証。Denseは全tokenへ広いFFNを適用するためFLOPsは揃っていない。詳細はreports/experiments/latent_moe_paired_2026-11-06.md/.json。

## 次の推奨順

1. 小さな同一データsplitで、MoE off / onを同一seed・同一更新数で比較できるbenchmarkを作る。train/valid loss、exact accuracy、学習時間、peak memory、epoch expert load/entropyを記録する。まず性能差を測る。
2. src/problem_solving.pyのlegacy specialist APIがどのCLI/APIから露出しているかを調べ、ユーザー選択機能と内部互換層を分離して評価する。破壊的削除はしない。
3. semantic memory benchmarkを別実験として実装する。raw Markdownを正本として残し、extractive trim / proposition-summary / vector sketchを比較し、token削減とexact-answer retentionを同時測定する。
4. データセットはCLEVR no-images + dSprites + ARC-AGI-1 trainで軽い記号・関係課題を開始し、次にModelNet10を実測検証、最後にMOVi-D 128px shardを計測して追加する。Evaluation splitは学習や外部フィードバックに混ぜない。

## 状態判定

今回のコード変更はテスト済み。MoE性能改善は未実証。データセットは未取得。semantic compressorは未実装。Git commitは行っていない。


## 2026-11-07 続行状態: memory retrieval / QAT migration / HTML intake / CLI

詳細: `docs/2026-11-07_memory-html-qatsplit.md`

### 実装済み

- `src/markdown_history_cache.py`: canonical Markdown/manifest/gzipを正本に維持し、再生成可能なSQLite term inverted indexで候補IDを先に絞る。順位式は旧式のまま。上位limit件だけ本文hydrate。indexはSHA-256一致で修復、SQLite利用不可時はlegacy全走査へfallback。indexファイルはmode 0600。
- Termux実データ20 active sessionsにindex生成済み。初回はindex構築20件+返却5件のread、2回目以降は5件。index 32KiB。正本Markdown/manifestは書換えていない。
- gzip/zlib保存圧縮は維持。small corpusでzstd CLIのプロセス起動コストが高く、保存形式置換は不採用。
- `src/learning_runtime.py`: large legacy result recordをzlib+Base64、20,000文字チャンクでprivate vaultへ保存。全体hash/fingerprintの再結合検証後のみ一般記憶をscrub。失敗時は残存チャンクから再開。旧単一行形式読み取りも維持。
- `src/foundations/evaluation/`: model candidate と tool result verification のsource/authority/channelを分離。SFT validation、RL rollout、runtime inference、self-reflection workerはmodel evaluatorへ統一。両wrapperは今は同じ純粋な基礎score関数を共有するため、採点アルゴリズムそのものの独立化は将来課題。
- `src/ai/native/teacher_data.py` + dashboard endpoint/UI: 明示DC-M HTML schemaを候補取り込み。script/style実行なし、1MiB/500 row上限、provenance必須、全件事前検証＋atomic write、重複除外。importだけでは承認/学習投入されない。
- CLI `-c` / `-m` / `-html`とtraining flags `-c/-e/-b/-l/-s/-i/-q`を追加。long flags/APIは維持。設定画面から未統合NPU選択のみを除外し、既存NPU値のロード/resolver fallbackは後方互換維持。無効選択を案内する。その他の有効な設定は維持。
- 古い誤解を招くCLIコメント・重複表示を除去。コメント文字列に依存していたtestは実際のhelp出力契約を検証する形へ変更。互換性testは不要でないため削除していない。
- dataset優先度を短期CLEVR no-images + dSprites + ARC-AGI-1 train、長期MOVi-D計測subset + procedural scenes、長期抽象規則補助ARC-AGI-2、中期ModelNet10は必要時のみへ変更。

### 保全・未実施

- 変更前copy: `backups/2026-11-07-pre-memory-html-cli/`
- `.git` metadataなし。Git commit/status/diffはなし。
- model weight retraining、外部dataset download、教師HTML本番取り込みは未実施。
- semantic compressor (learned token selection / proposition compression) は未実装。現在はraw fidelityを優先しretrievalの読込量を減らす。
- Tool evaluatorはsource/authority分離済みだが、model evaluatorと共有score kernel。別採点基準はまだ実装していない。


## 2026-11-08 continuation: correction-path closeout and delta evidence safeguards

### Completed

- Confirmed task `6b0d9d8028624f22` (full unittest run after the final external-correction conflict-priority guard): 691 tests, 1 skipped, 0 failures in 22.871 s. The stale pending status in `docs/2026-11-07_external-correction-path.md` was corrected.
- `src/delta_progression.py`: each `delta_id` now binds to exactly one base/target fingerprint pair. Runtime writes that reuse an ID for a different pair are refused; loading a persisted ledger with that conflict also fails closed.
- `src/self_improvement.py`: added `condition_metadata` with required `task_input_family`, `backend`, `state_schema`, `precision`, and `evaluator_revision` fields. Canonical metadata is SHA-256 fingerprinted. Auto-generated evaluator-only condition signatures are marked incomplete and do not count as independent conditions for compression/quantization trial eligibility.
- Tests: two new ledger identity tests plus three condition metadata tests. Targeted delta/self-improvement suite: 17 tests passed. Python compile check passed.
- Backup before this delta identity work: `backups/2026-11-08-pre-condition-aware-delta/`.

### Boundaries / next

- This is evidence-integrity hardening, not a model accuracy improvement and not a weight retraining run.
- Explicit caller-supplied `condition_fingerprint` is still a caller assertion; the active runtime/evaluator does not yet automatically populate all condition dimensions.
- Next sequence remains: wire condition metadata from real evaluation/runtime; inspect and implement remaining Foundation/Access roadmap tasks in priority order; then run the complete test suite and review source diffs against backups (no `.git` metadata is present).


## 2026-11-08 continuation: external slot snapshot integrity and capability map accuracy

### Completed

- `src/ai/external/llama_server.py` slot snapshot writes now use metadata schema 2, record the actual snapshot byte size and SHA-256, and fsync the temporary metadata before atomic replacement. A reported save without a non-empty file or with a mismatched byte count is rejected.
- Restore validates metadata shape and runtime/model compatibility. Schema-2 snapshots are checked for file size and SHA-256 before the remote llama-server restore request; corrupt snapshots are rejected without calling the server. Malformed metadata is rejected. Schema-1 snapshots remain readable but return `integrity_verified=false`, so legacy files are not presented as checksum-verified.
- Four isolated tests cover snapshot recreation/restore, checksum corruption, malformed metadata, and legacy schema-1 compatibility. Targeted tests, compileall, and Ruff passed. Backup: `backups/2026-11-08-pre-slot-integrity/`.
- `cli/capabilities.js` was corrected to match the existing implementation: resident lifecycle is handled by `src/core_runtime/supervisor.py` / `ProviderSupervisor`, not by `src.agent_runtime` alone. CLI capability-map tests now assert the actual supervisor path.

### Verification boundary

- Snapshot persistence/recreation was tested using an isolated fake llama-server request handler. A real llama-server process restart and live opaque slot restore were not repeated in this increment. The Foundation & Access plan's cross-restart live acceptance item remains open.
- Final full-suite run after condition-aware delta and slot-snapshot integrity changes: 736 tests, 1 skipped, 0 failures (37.998 s).
