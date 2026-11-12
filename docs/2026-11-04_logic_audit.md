# DC-M01 全体ロジック監査（2026-11-04）

## 完了条件
- 報酬/損益の意味を分離し、学習制御へ渡る値と会計・予測だけの値をデータフローで確認する。
- 個別モジュールの前提・境界・状態・失敗経路を確認した後、モジュール間の連携・共有状態・順序・単位・由来を確認する。
- 実装可能な論理欠陥は再現テストを先に追加し、最小修正後に対象テスト・全体テスト・静的検査を実行する。
- コンパイル/既存テストの成功だけで正当性を結論しない。仕様上の未接続経路や未実証のハードウェア経路を明示する。
- 最終差分、検証結果、未検証事項、残課題を報告する。

## 全体構想の現行モデル（ソース/README確認時点）
1. 入力・CLI/HTTP制御層
2. モデル生成（TinyCharGRU、CPU/Vulkan等）
3. DC_MEMORY経路（MemoryWorkspace、MemoryReasoningCore、型付きグラフ、MemoryComputeSpace）
4. 記憶層（短期会話、AdaptiveMemory、Markdown履歴、問題専門家、スナップショット）
5. 行動/ツール層（SafeAgentActionGateway、calculator、Curiosity、Tool Learning）
6. 学習層（SFT、Online correction、REINFORCE、SelfReflectionWorker）
7. 報酬管理（terminal outcome、progress shaping/reserve、EMA/baseline、checkpoint reserve）
8. 実行器/バックエンド（Python CPU reference、Rust CPU、wgpu/Vulkan、OpenCL memory arithmetic。QNN/HTP等は未接続）
9. 観測・診断・予測（status、benchmark、virtual forecast、logs/reports）

## 検証順
A. 報酬・学習信号（単体）
B. 学習/自己修正ワーカーと報酬台帳の連携
C. メモリ操作・状態遷移・保存復元
D. 行動・ツール・検証の接続
E. 実行器選択・CPU基準値との同値性・fallback
F. CLI/常駐ワーカー/ダッシュボード/予測の相互作用
G. 全体回帰と実環境制約

## 初期確認済み
- 現在の unittest: 472 tests passed, 1 skipped（監査開始時）。
- `ruff check src tests`: 303 issues detected（監査開始時。主にテスト側も含む）。
- 対象ディレクトリはGit worktreeとして認識されず、Git差分が利用できない。変更ファイルは逐次読み戻して保全する。
- `LearningRewardLedger`の`balance`/`task_balance`は報酬累計−コスト累計の会計表示。`reward_drive()`は動機スコア・正解率・誤答連続数から算出し、コストを参照しない。Forecast側も`net_balance`を動機目的と分離している。ただし、この境界が全てのUI/agent pathで保たれるかは継続確認する。

## 監査ログ
| Area | Status | Findings / next |
|---|---|---|
| Reward & economy | Fixed | reward drive excludes operating cost; stale multi-instance updates fixed and tested |
| Training & worker integration | Reviewed | retry costs, terminal event exactly-once, OOV, batch fallback and failed updates covered by existing tests |
| Memory & state | Fixed / reviewed | legacy archive-list migration; corrupt/unsupported state now fails visibly instead of silently resetting; ownership, rollback, snapshot/cache boundaries tested |
| Actions/tools | Fixed | audit failure rollback; bounded action contract and OpenCL/NPU labels corrected |
| Backends | Fixed / reviewed | duplicate factory removed; fallback/parity and unsupported modes tested; QNN/NPU not integrated |
| Persistence/concurrency | Fixed | reward ledger has process-local and OS file locking; separate-process regression passes |
| UI/CLI/forecast | Reviewed | live reward/P&L and forecast/motivation semantics remain separate |
| Cross-system interactions | Verified by full suite | 482 tests pass, 1 skipped; compileall passes; final review completed |

## Current phase
Implementation audit and regression pass completed for the current connected source tree. This does not certify unavailable hardware routes or imply that the proposed physical directory reorganization has been applied.

## 全体構想の再整理（監査対象の論理境界）

ユーザーの最新構想に沿い、DC-M01をモデル単体ではなく、メモリ状態・履歴・計算資源・実行経路を用いるシステムとして扱う。以下は論理責務の分離であり、この監査中に全ファイルを一括移動することを意味しない。物理ディレクトリの再配置は、現行の依存関係・データ保存先・互換APIを確認してから別差分で行う。

| 構造 | 責務 | 現行実装の主な対応 | 個別に確認する論理リスク |
|---|---|---|---|
| AI本体・履歴（仮称01側の本体領域） | 入力、推論、思考/作業状態、会話・長期履歴、回答の確定 | `agent_runtime.py`、`MemoryWorkspace`、`MemoryReasoningCore`、`MemoryRegionReasoner`、`MarkdownHistoryCache`、`AdaptiveMemory` | 推論前後の状態所有者、履歴と現行回答の不一致、キャッシュ無効化、復元・圧縮時の損失 |
| 学習基盤（仮称02側の学習領域） | SFT、訂正学習、REINFORCE、自己反省、評価・チェックポイント採用 | `train_sft.py`、`online_learning.py`、`rl_finetune.py`、`self_reflection_worker.py`、`reward_control.py` | 教師信号の由来、報酬/コスト混同、学習更新の重複、検証データ漏洩、回帰時の復旧 |
| 計算基盤（仮称02側の計算領域） | 数値演算、メモリ計算命令、モデル演算、参照実装と精度基準 | `memory_compute.py`、`compute_executor.py`、`canonical_weights.py`、`rust_cpu_executor.py`、`rust_wgpu_executor.py`、Vulkan GRU | 演算適合性、状態/重みの所有権、CPU参照との同値性、部分実行の破棄、数値精度 |
| 実行基盤（仮称02側の実行領域） | OS/デバイス検出、backend選択、スケジューリング、実行、fallback、ライフサイクル | `runtime_backends.py`、`backend_stack/`、`capability_routing.py`、`agent_runtime.py` | 検出と実行準備の混同、異なるワークロードの測定混合、失敗時の状態破損、過剰なfallback/再試行 |
| 横断制御・観測 | 行動ゲート、ツール利用、診断、可視化、予測 | `agent_actions.py`、`tool_learning.py`、`curiosity.py`、`state_observation.py`、`benchmark_dashboard.py`、`virtual_forecast.py` | 検証証拠の由来、監査と状態変更の原子性、live値と予測値の混同、表示名と実能力の不一致 |

## 監査中に再現・修正した追加欠陥

1. **LearningRewardLedgerの複数インスタンス更新消失**: 同一ファイルを事前ロードした2インスタンスの逐次更新でも後者が前者を上書きした。更新前の再読込、パス単位のプロセス内ロック、POSIX/Windowsのファイルロックを導入。再現テストおよび別プロセス並列更新テストを追加。
2. **SafeAgentActionGatewayの監査失敗時の設定残留**: `snapshot.set_count`が成功した後、監査ログ書き込みが失敗しても設定が残る。監査失敗時に設定値・保存ファイルをロールバックする処理とテストを追加。
3. **計算器ファクトリの重複定義**: `compute_executor.py`内に古い`create_memory_executor`が残り、新しい定義にシャドーされていた。旧定義を削除し、有効な定義を一つにした。
4. **OpenCL/NPU既定表示の意味不一致**: `agent_actions.py`のfallback statusが`OpenCL_NPU`を単純な404としていた。`OpenCL_Compute`、`NPU_Runtime`、非推奨互換キーを分離。
5. **AdaptiveMemoryのarchive形式不一致と暗黙リセット**: 実際の`memory/adaptive_memory.json`はschema v1の`archive: []`を保持していたが、現行loaderはdictを仮定して`.items()`を呼び、runtime healthが推論前に停止。旧list archiveをdict/compressed entryへ移行する処理を追加。破損JSON/未知schemaを空メモリとして黙って返さず、原因付き`ValueError`へ変更。

## 監査ログ更新

| Area | Status | Findings / disposition |
|---|---|---|
| Reward & economy | Fixed / focused tests pass | 報酬とコストは別累積。`reward_drive`は検証済み正解率・動機スコア・誤答連続数を参照し、運用コストを参照しない。複数writerによる状態消失を修正。 |
| Training & worker integration | Reviewed / regression covered | terminal task outcomeは一度だけ記録。中間試行はtrace、コストは別計上。再試行・batch fallback・OOV・学習失敗をテストで確認。 |
| Memory & state | Fixed / regression covered | メモリ演算のrollback、read-only、path traversal、snapshot integrity、cache revision/restoreに加え、旧archive list移行と破損/未知schemaの明示拒否を検証。 |
| Actions/tools | Fixed / focused tests pass | bounded allow-list維持。監査ログ失敗時のsnapshot policy rollback、OpenCL/NPUのstatus分離を修正。 |
| Backends | Fixed / tests cover fallback/parity | 重複factoryを削除。CPU reference、GPU probe/parity、quarantine/fallback、未対応演算の拒否は既存テストで確認。実機QNN/NPUは未接続。 |
| Persistence/concurrency | Fixed / targeted process test pass | LearningRewardLedgerに複数instance/process lockとrefresh-before-writeを追加。MemoryAccessControllerのdebit transactionは既存file lockで保護。 |
| UI/CLI/forecast | Reviewed / tests cover semantics | forecastはlive ledgerを変更せず、P/Lとmotivationを分離。CLI/dashboard契約テストを確認。 |
| Cross-system interactions | Verified | Final full suite: 482 passed, 1 skipped; compileall and backup/diff review completed. Runtime health executed through DC_MEMORY/CPU after archive migration and returned expected `7` exactly (656 runs, 0 failed attempts). |

## Final verification (2026-11-04)

- `python -m unittest discover -s tests -v`: **482 passed, 1 skipped** (13.846 s; skip is the CUDA-only invariant test because CUDA is unavailable on this device).
- `python -m compileall -q src tests`: **PASS**.
- `ruff check src tests`: **294 issues remain** (down from 305 at initial scan; 11 reduced through duplicate removal/import cleanup). This is not a clean lint result; remaining findings are pre-existing or broader style/error-handling debt, including intentional broad exception boundaries. No compiler/lint result was treated as proof of behavioral correctness.
- The repository is not a Git worktree. Source backups were retained under `backups/2026-11-04/`; final changes were reviewed with direct file diffs.
- Physical directory migration into the proposed 01/02 structure was not performed during this bug-focused audit, to avoid a high-risk simultaneous architecture move. The logical responsibility map above is recorded for that follow-on change.
- Real QNN/HTP/NPU hardware execution remains unavailable/unintegrated; only declared refusal/capability behavior is verified.

## 既知の数値smoke問題の現行再評価

- 監査開始時に履歴上の問題として記録されていた「期待値7に対して75」は、旧チェックポイント/旧測定の結果であり、現行チェックポイントでは再現しなかった。
- `checkpoints/dc_m01_tiny.pt`と`checkpoints/dc_m01_tiny_best.pt`はともにepoch 102。`data/valid_random_holdout.jsonl`に対する実測は双方18/20（90%）、completion lossはそれぞれ0.1035 / 0.1054。
- 現行実行チェックポイントを直接ロードした生成結果は `数値 7 ...`→`7`、`数値 12 ...`→`12`。この結果は数値コピー経路の成立を示すが、一般推論能力の証明ではない。
- ランダムholdoutの失敗は `82`→`88`、`95`→`99`。したがって数値の未見値一般化は未完成だが、旧`75/7`問題は現行チェックポイントの論理不具合として扱わない。

## Runtime health integration result after AdaptiveMemory migration

- The actual `python -m src.runtime_cli health CPU 1` route now completes after loading the existing schema-v1 `archive: []` memory file. Final post-fix run: `DC_MEMORY` + CPU, 656 inference runs, 0 failed attempts, expected `7`, actual `7`, exact match PASS.
- The health route writes learning/context telemetry by design. To keep the audit from leaving test-run memory artifacts, the entire `memory/` state was restored from `backups/2026-11-04/memory.pre-health-smoke.tar.gz` after the smoke check.
