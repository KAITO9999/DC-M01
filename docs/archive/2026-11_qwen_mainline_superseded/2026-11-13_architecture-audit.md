# DC-M01 Architecture Audit — 2026-11-13

> **System-level supersession (2026-11-28):** this audit retains implementation evidence from its audit date. Its Native GRU and Qwen-priority conclusions are historical, not permanent DC-M architecture constraints. Qwen remains the currently configured route during migration, but after native/UICL acceptance it is to leave resident production inference and automatic fallback; keep it only as an isolated test/reference/teacher route if useful and permitted. The current upper inference design is docs/2026-11-28_unified-inference-architecture.md; training dependencies are in docs/2026-11-28_unified-inference-learning-sequence.md.
> **優先順位の訂正 (2026-11-13):** 本監査作成時はQwen providerの起動条件を先行課題に置いたが、ユーザーの意図と `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md` を照合した結果、Qwenは現段階の低優先度な外部参照/教師候補とする。Qwenのmmproj・常駐・ネイティブstate移植はNative GRUの主線をブロックしない。現在の統合優先順位は [`2026-11-13_design-implementation-reconciliation.md`](2026-11-13_design-implementation-reconciliation.md) を参照。以下のQwen状態記述は調査時点の実行ルート観測として残す。

## 目的と範囲

今後の追加候補（コード理解、モデル主導のツール選択、読み取り専用Web検索からページ取得への拡張、仮想Linux実行、単一GRUのマルチモーダル化、長文脈、PC側GPU実行）を前提に、現行Active Path・モデル・ツール境界・データ経路・計算基盤・保存方式を探査した。

今回のコード変更はNCM日本語キーワード二重加点の修正と回帰テストのみ。全体探査ではコード/設定/モデル/データの置換を行っていない。

## Active Path と現在の実行状態

- 公開入口は `npx DC-M` / `cli/dc-m.js`。Pythonの `src/runtime_cli.py` はコマンド実装を担当する。
- `configs/runtime.json` の `provider_id` は `qwen35-memory`。`model_id` の `tiny-char-gru` は学生モデル側の識別子であり、provider選択とは別項目。
- Qwen GGUF本体は存在する（約529 MB）。一方、`qwen35-memory.json` の `runtime.mmproj_path` は存在せず、同ディレクトリ内にも代替projectorは見つからなかった。
- `LlamaServerRunner.__init__` はmmprojの存在とSHA-256を起動前に検証する。`create_session()` はvision設定をそのまま渡すため、現状のQwen providerはmmproj欠落で起動前に `FileNotFoundError` となる。Visionを使わないテキスト起動にする場合も、profileのvision/mmproj設定を明示的に整える必要がある。今回は変更していない。
- `node cli/dc-m.js core status` は停止中にTinyCharGRU側の値を表示する。これはQwen providerが実際に稼働している証明ではない。provider選択・停止時fallback・native modelの識別をCLI表示で分離すると誤認を防げる。
- 現行 `LlamaServerRunner` は `-ngl 0` を指定し、Qwen provider factoryもCPU以外を拒否する。PC GPUオフロードは未接続。
- ローカル `llama-server` は0.9.0、build 0 / commit unknown。実行時に使うバイナリの再現性は弱い。

## P0 — 追加機能の前に解消・設計すべき制約

### 1. TinyCharGRUのattention経路が逐次生成に不利

- 現行checkpointは `vocab_size=26`, `embedding_dim=32`, `hidden_dim=64`, `attention_io_mode=true`。総パラメータ数は約21,338。
- `decode_outputs()` はGRU全系列に対して因果self-attentionを計算するため、系列長Nに対しattention部がO(N²)。
- `generate_cached()` はattention有効時に `generate()` へfallbackし、各生成tokenごとにprefix全体を再計算する。prompt長P、生成長Gならattention計算は概ね O(Σ(P+i)²)。PとGが同程度に伸びる条件では生成長に対して三次的に増える。
- `forward_step()` は `attention_io_mode` を拒否し、既存Vulkan GRU backendも同モードを未対応として拒否する。つまり現行attention設定は逐次状態cacheとVulkan経路の両方を塞いでいる。
- 対応案：まずGRU-onlyの逐次cache経路を基準にする。attentionが必要なら、全系列attentionをそのまま残さず、有限windowまたは明示的state cacheを持つ方式を別checkpointで比較する。単に `MultiheadAttention` / SDPAへ置換してもKV/state cacheなしでは長系列の計算量問題は解消しない。

### 2. 現行TinyCharGRUはコード理解用の基盤モデルではない

- 現行 `experiment.json` はtokenizer種別を指定しておらず、checkpointは26文字の文字語彙。
- 現在のtrain/validは80/20件で、例は「数値1に対して応答せよ→1」のような数値応答タスク。checkpointはepoch 102、validation exact match 18/20。
- `ByteTokenizer` は実装済みだが現行checkpointでは未使用。コード・未知の日本語文字を扱う次checkpointではbyte tokenizerかBPE系を比較する必要がある。byteは未知文字に強い一方、系列が長くなる。
- 21K parameter級のモデルへ少量のコード例を追加するだけで一般的なコーディング能力が生まれるとは見込まない。Qwenを教師にした実行trace蒸留は有効だが、まず狭いコードタスク群を定義し、モデル容量と汎化を別々に評価する。

### 3. 現行の画像経路は画像再構成であり、画像からの言語理解ではない

- `TinyCharGRU.forward_image()` は画像patchをvisual adapterで埋め込み、共有GRUへ通し、pixel patchを再構成する。
- `return_states=True` でGRU stateは返すが、画像stateを使ったテキスト生成/質問応答の統合APIや、画像・文章を同一系列へ混在させる経路はない。
- checkpointはmultimodalを有効化していない。
- 共有GRU方針は維持可能。次段階は画像stateをテキスト生成へ渡す明示的なmultimodal interface、modality境界/位置情報、画像-文章ペア教師、画像QA/groundingの検証。再構成lossだけを画像理解の成功指標にしない。

### 4. 長文脈の上限が複数層で不一致

- Qwen profile / runtime configは4,096 tokens。
- `DCM01MemoryRuntime.MAX_PROMPT_BYTES` と `MAX_OBSERVATION_BYTES` は各8 KiB、`MemoryReasoningCore.MAX_CELL_TEXT_BYTES` は16 KiB、同coreのcontext数上限は8。
- runtime本体のcontext validationは最大32,768だが、`LlamaServerRunner.set_context_size()` は最大8,192。
- したがって32Kを設定できる層があっても、provider・prompt・memory cellの各境界が揃っておらず、実際の32K運用にはならない。
- まずchunk/retrievalと出典参照を設計し、その後にtoken budget、byte budget、server context、slot KV予算を一つの契約へ揃える。単にcontext sizeだけ増やさない。

### 5. コマンド実行枠はあるが、隔離実行環境ではない

- Qwen profileは内部tool loopを有効化し、1ターン最大3回。内部で利用できるのはmemory search/read、readonly web search、safe calculator、duplex defer/status等の限定機能。
- `agent.autonomous_tools` はfreeze、`tools.command.execute` もfreeze。Qwen providerの `CommandToolRunner` は空allowlist、`remote_tools` は未接続。モデルがhost shellを実行できる状態ではない。
- `CommandToolRunner` は `shell=False`、argv prefix allowlist、timeout、stdout/stderrの表示上限を持つ。ただし `capture_output=True` で全出力を先にメモリへ取り込んでから64 KiBに切り詰めるため、64 KiBは実メモリ上限ではない。子プロセス群のkill、CPU/RAM/disk quota、cwdのworkspace confinementがなく、cwdは任意指定できる。`env`も渡していないため親プロセスの環境変数を継承する。
- `configs/sandbox_profile.json` は `validated_request_only`。memory 1,024 MB / CPU 2 cores / storage 1,024 MB等の要求値を保存しているが、process isolation・memory/CPU/storage quota・GPU制限はいずれもfalse。PRootはLinux userland互換には使えるがkernel security boundaryではない。
- したがって、現状のCommandToolRunnerをそのまま解凍して仮想Linuxと呼ぶのは不可。bounded output streaming、process-group cleanup、cwd/FS境界、環境変数allowlist、CPU/RAM/disk/time上限、network policyを持つExecutionBackendが必要。

## Web・Linux・ツール基盤の再利用案

### Web

- `web.search.readonly` は有効。固定Bing hostへのHTTPS GET、public IP確認、TLS hostname、redirectなし、cookie/credentialなし、512 KiB上限の検索経路がある。
- `web.http` はhard freeze。`acquisition_sources.json` のsourcesは空で、`AcquisitionBroker.acquire_jsonl()` に承認済みnetwork transportはない。検索結果はuntrusted reference dataとして返り、destination pageの自動取得はしない。
- このtransportは単なる独自HTTP clientではなく、固定host・DNS pinning・redirect拒否を含む安全境界なので、汎用requestsへ単純置換しない。拡張するなら同じpolicyの下に `search` と `fetch` を分け、host/path allowlist、MIME、byte/time上限、SSRF/DNS rebinding、redirect、文字コードを別々に検証する。

### Linux実行

- AndroidではPRootを機能上のLinux userlandとして使う案はあるが、任意のモデル生成コードに対する隔離境界として扱わない。
- Android app層へ進むなら、`android:isolatedProcess="true"` のServiceは権限を持たないisolated processで動き、Service API経由で通信する。これは候補だが、Linux distroの実行可否・FD共有・resource enforcementは別途実機検証が必要。
- Linux PC側ではrootless Podman等のcontainer backendを優先候補にする。ExecutionBackend interfaceを先に固定し、Android PRoot（非安全）/Android isolated helper/PC Podman/SSH remoteを差し替え可能にする。
- ローカル `llama-server --help` に `--tools`, `--tools-runtime docker/podman/ssh`, `--jinja`, `--json-schema` が存在する。上流server docsではbuilt-in toolsはexperimentalでuntrusted environmentでは有効化しないよう警告されている。Qwen3.5はfunction-calling docsのnative handler一覧に明示されていないが、generic handlerはある。したがって、llama.cppのOpenAI-style function calling/JSON schemaを試す価値はあるが、現行0.9.0 buildとQwen3.5でsmoke testしてから採用する。
- 推奨はbuilt-in `--tools all` を直接有効化することではない。DC-M側のhost brokerを権限の唯一の判定者にし、実行backendだけPodman等へ委譲する。これならapproval、audit、TaskTree、memory traceを保持できる。

## P1 — 既存標準実装へ寄せる候補

### SFT data pipeline

- `train_sft.py` は `Path.read_text().splitlines()` でJSONL全件を読み、list化してtokenizer・fingerprint・shuffle・evaluationへ渡す。`TeacherDataset` もlist読み込みとファイル全体のrewriteを行う。
- 取得をstream化するだけではRAM問題は解消しない。`ByteTokenizer`の固定語彙を使う経路では、PyTorch `IterableDataset` + `DataLoader(num_workers=0)` + bounded shuffle buffer + custom collate/loss maskが候補。dataset fingerprintは逐次hashにする。
- 現行のcompletion-only mask、evidence weights、sample weights、task-family別evaluationは維持する。DataLoaderへ移すこと自体を成果にせず、peak RSS・epoch time・再現性を比較する。

### 永続化と検索

- 現在のQwen runtime memoryはTaskTree約17 KiB、Workbench static約2.3 KiB、cold manifest 43 bytes程度。現状でJSON snapshotをSQLiteへ一括移行する理由はない。
- 教師候補やcold memoryが増えた段階では、Python標準 `sqlite3` + FTS5を候補にする。現環境のSQLiteはFTS5とtrigram tokenizerを利用可能。trigramは日本語substring検索に適するが、3文字未満の検索はfallbackが必要。BM25も標準搭載。
- JSONLは学習データのexport/import形式として残し、mutable candidate stateやindexだけSQLiteへ移す段階的移行がよい。
- 現行の複数lexical scorer（runtime overlap、specialist hash sketch等）は、同じ用途かを分類してから共通retrieval interfaceへ寄せる。用途が異なるものは無理に統合しない。

### 既存実装を維持するもの

- `safe_calculate()` はAST allowlistで安全に演算する。`CalculatorCharacterReader` はこの関数を呼ぶtrace bridgeであり、計算器を二重実装しているわけではない。
- `torch.nn.GRU` はユーザーの単一GRU方針に合うため維持し、PyTorch標準機能を使って学習/演算する。Transformerへ全面置換する提案はしない。
- Qwen3.5のforward/KV/GDNを独自実装せず、llama.cppを外部runtimeとして使う方針を維持する。
- 固定host readonly search transportは安全境界を含むため維持。汎用HTTP化は別設計・別検証。
- JSON snapshotは小さな状態の保存に適する。SQLiteへ全面移行しない。

## P1 — 状態管理と構造の整理候補

### TaskTree と MemoryWorkbench

- `MemoryReasoningCore` は同一turnについてTaskTree planとWorkbench task/checklistを両方作成・更新する。
- TaskTreeは依存関係・ready state・approval・evidence・execution authorizationを持つ。WorkbenchはFACT/INTENT/HYPOTHETICAL等の型付き記憶とtask stage/checklistを持つ。
- task lifecycleを二重に永続化すると状態ずれが起きやすい。TaskTreeをcanonical workflow stateにし、Workbenchはtyped memoryとモデル提案の保存・表示に寄せ、checklistはTaskTreeから投影する案を推奨。統合時は既存snapshotを変換するmigration testが必要。

### 大きなファイル

| ファイル | 行数 | 判断 |
|---|---:|---|
| `src/ai/native/train_sft.py` | 1,429 | `main()`が約884行。dataset / losses / evaluation / checkpoint / trainerへ分ける候補 |
| `src/ai/external/dcm_memory_runtime.py` | 1,284 | 1クラスにprompt、tool dispatch、memory、vision、duplexが集中。facadeを維持し責務分割する候補 |
| `src/problem_solving.py` | 1,075 | SpecialistMemory、VirtualMoERouter、character input、calculator benchmarkが混在。機能単位に分割候補 |
| `src/runtime_cli.py` | 954 | command groupごとのmodule化候補。公開CLI facadeは維持 |
| `src/benchmark_dashboard.py` | 945 | control handlerが約438行。route handler / service分割候補 |
| `src/foundations/memory/workbench.py` | 841 | MemoryWorkbenchとWorkspaceEconomicsを分離候補 |
| `src/foundations/planning/task_tree.py` | 828 | 一つのstate machineとしての凝集度は高い。行数だけを理由に分割しない |

分割は今すぐ実施しない。先にActive Path、責務、公開API、テスト境界を固定し、facadeを残して段階的に行う。

### Backend registry

- `runtime_backends`（model inference）、`backend_stack`（benchmark/route）、`ComputePlacementPlanner`（memory compute）、`capability_routing`（reward-based backend choice）は責務が異なる。
- 全routerを一つへ統合するのではなく、hardware capability snapshot/probeを共有し、その上に用途別policyを残すのが適切。

## 計測・環境・再現性

- Android実測ではRust in-place vector pathは約64要素付近からPythonより速くなる。一方、通常list FFI pathは小規模処理で遅い。Rust化はzero-copy pathに限定して採用し、memory reasoningのような少数要素処理を一律Rust化しない。
- 128要素GPU vector pathはCPUより遅く、OpenCL platformなし、WGPU adapterなし、NNAPIはreference CPU deviceのみ、QNNは利用可能な実行経路を確認できなかった。現端末でGPU/NPUが使える前提にしない。
- `native/dc_m01_core/target` は約1.4 GiB。debug約992 MiB、release約401 MiBで、runtimeが参照するshared library自体は約8 MiB。build cache削除で容量回収できる余地はあるが、今回は削除していない。
- リポジトリ直下に`.git`がなく、Git差分・履歴・rollbackが使えない。大きな移行前に、生成物を除外したGit baselineか同等のsnapshotを作る。
- Python依存manifest（requirements/pyproject等）が見当たらない。現環境はPython 3.14.10 / PyTorch 2.15.0 / NumPy 2.5.4。Node側は依存なし、Rust側はCargo.lockあり。新規依存を増やす前に、Termux/Androidでの配布可能性を確認し、Python環境を再現可能にする。

## 推奨実装順

1. Git baselineと依存/Active Pathの再現性を確保。
2. Qwen provider起動条件（mmprojの配置または明示的なtext-only設定）とcontext budgetの不一致を解消。
3. TinyCharGRUのattention/cache方針を決定し、GRU-only incremental baselineと比較。
4. TaskTreeをworkflow stateの唯一の正本にし、Workbenchのtask stateを投影へ寄せる。
5. Tool schema / approval / provenance / budget / auditを共通契約にし、Qwen function callingの互換性を検証。
6. Webは既存readonly searchを維持し、必要なら安全なpage fetchを別capabilityとして追加。
7. Linux execution backendをAndroid/PCで差し替え可能にする。Androidはisolated helper等を実機検証、PCはPodman等を優先。PRoot単体をsecurity boundaryにしない。
8. 実際に検証済みのtool tracesを集め、streaming SFT + byte tokenizer + task-family evaluationへ接続。
9. 画像stateからテキスト生成へつなぐmultimodal training pathを追加。
10. memoryが増えた段階でFTS5/SQLite、PC GPU backend、monolith分割を個別に測定・移行。

## 今回の変更と検証

- 変更: `src/ai/duplex_inference.py` から日本語キーワードを英語ACTION regexより除去し、`JAPANESE_ACTIONS`側で一度だけ計上。`tests/test_duplex_inference.py` に二重加点回帰テストを追加。
- 変更前ファイル: `backups/ncm-japanese-score-fix-20261113/` に退避。
- 対象テスト、ruff、全体unittestを実行。全体は1,039 passed / 7 skipped、終了コード0。
- 全体テスト中にAndroid SNPE namespaceとPython forkに関する警告は出たが、失敗ではない。
- 今回、Qwen設定、HTTP freeze、モデルcheckpoint、学習データ、tool allowlist、sandbox profile、runtime挙動は変更していない。

## 外部仕様の確認先

- llama.cpp function calling: https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md
- llama.cpp server / tools runtime: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- SQLite FTS5 / trigram / BM25: https://www.sqlite.org/fts5.html
- PyTorch IterableDataset / DataLoader: https://docs.pytorch.org/docs/stable/data.html
- Android isolatedProcess Service: https://developer.android.com/guide/topics/manifest/service-element
