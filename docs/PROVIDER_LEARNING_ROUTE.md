# Provider・学習基盤の統合導線

更新日: 2026-11-05

## 完了条件

- Providerは契約（manifest + factory + session）を通じて選択・起動され、`src.agent_runtime` にProvider固有分岐を持たない。
- 実行サービスの起動は推論基盤のみを開始し、学習・自省は独立したJobとして起動・停止・評価できる。
- 外部モデルの実データをTermuxへ複製せず、既存配置を参照する。状態ファイルのみDC-M管理領域に置く。
- llama.cppの状態保存はAPI実装・ローカル実機試験・互換条件がそろった範囲だけを「検証済み」とする。
- 教師出力はprovenanceを保持し、合議は候補の優先度付けに使う。合議だけで正解扱い・昇格させない。
- 候補checkpointは隔離領域で学習・評価し、回帰がない場合にのみ原子的に昇格する。rollbackは直近の昇格ハッシュが一致する場合のみ行う。
- HTMLではデータ一覧・raw表示・削除・合議状況を閲覧できる。学習投入はapprovedだけに限定する。
- AI選択はシステムSAFが唯一の正本になる。SAF APIが検出できない場合は、他の仕組みをSAFと偽装せず明示的に未接続にする。

## 最初の導線（初案）

1. `src.agent_runtime` からnative/externalの分岐をProvider Registryへ移動する。
2. RegistryにJSON manifestとPython entrypointを登録できるようにする。
3. 常駐socket・status・chat・stopをProvider非依存のSupervisorに集約する。
4. `llama-server` のslot save/restoreを状態アダプターにする。
5. TeacherDatasetに複数Teacherの集約、検証、昇格を足す。
6. 学習ジョブ管理、checkpoint評価・昇格・rollbackを実装する。
7. TinyCharGRUのデータ取得を自律化する。
8. HTMLに学習データ管理とモデル試験画面を増設する。

## 批判的レビュー

### 1. Provider manifestを読めるだけでは動的Providerではない

実行コードを無制限にimportする方式は任意コード実行の入口になる。登録と実行許可を分け、配置可能ディレクトリを固定し、コードハッシュを明示承認する必要がある。manifestを置いただけでは実行不可にする。

### 2. サービスと学習workerを分けないと、startの意味が壊れる

実行基盤のstartが自律学習まで開始する現状は、副作用が大きく、停止・再起動・チェックポイントロックを曖昧にする。Core Supervisorはchat/status/stopのみを受け持つ。学習・自省・データ取得はJob Manager側に置く。

### 3. llama.cpp状態はTinyCharGRUの内部状態へ変換できない

llama.cppのsequence stateはモデル固有のKV/recurrent cacheなどを含む不透明な実行状態であり、TinyCharGRUのGRU hidden stateや重みとは表現が異なる。保存・復元で保証できるのは同じGGUF・互換ランタイム・同等context/slot条件での外部セッション継続まで。層ごとの全hidden activationや、TinyCharGRUの学習可能な重み変換を意味しない。外部状態は外部モデルの状態として保持する。

### 4. 外部Transformerからchar-GRUへのlogit蒸留は標準経路にしない

Tokenizerも出力空間もモデル構造も異なるため、そのままlogit KL/JSDを適用できない。実験ルートで、文字列デコード→文字レベル再符号化、トークン境界のマッピング、teacher logitsからTiny側文字集合への確率集約を比較する。仕事ルートはteacherが生成したテキスト対をprovenance付きで取り込み、検証後にTinyCharGRUのSFTへ流す。成功率と汎化を比較できない手法は仕事ルートへ昇格しない。

### 5. Teacher多数決は真実の証明ではない

同一基盤・同一学習データ・同一誤りを共有するモデル群は、同時に間違える。独立性・モデル版・source・task・回答ハッシュを記録し、合議は一致率・不一致・候補優先度の計算に留める。自動承認は決定的な検証器で確認できるタスクだけに限り、一般知識・意見・出典を要する回答は人間確認または独立ソース照合を要求する。

### 6. 自律取得は「モデルがURLを自由に開く」ことではない

TinyCharGRUは取得対象の候補を提案する役割に留める。取得実行はホスト側のsource allowlist、最大byte数、content-type、timeout、robots/利用条件、ライセンス記録、重複排除、prompt injection隔離、候補状態管理を通す。許可ソースが定まらない状態で無制限crawlを実装しない。

### 7. UIに全操作を詰めると再び肥大化する

既存Inference Consoleに学習管理を詰め込まない。Model TestingとLearning Data/JobsはAPI境界を分ける。UIのraw閲覧は明示操作、削除はID指定・確認・監査記録とする。テスト用endpointを本番runtimeの状態変更経路に流用しない。

## 改訂後の実装導線

A. **基盤分離**: Provider contract → trusted dynamic registry → provider-neutral supervisor。Core startは推論サービスのみ。自省workerの自動起動を撤去し、学習Job Managerが所有する。

B. **外部状態の実証**: llama-serverをloopbackに限定してsession保持。モデルファイルは既存パス参照。`/slots` とslot save/erase/restoreをローカルで実測。snapshot metadataにmodel SHA-256、runtime version、context、slot id、created_atを記録し、互換性不一致はrestore拒否。状態は外部モデルのopaque stateとして保持する。

C. **教師データの品質制御**: Candidate → aggregate report → deterministic evaluation → Approved/Rejected。合議で自動approvedにしない。HTMLにlist/raw/deleteを追加。削除と学習投入を別操作にする。

D. **蒸留とjob**: Work routeはtext-SFT、Experiment routeはtoken/logit/state/quantizeなどを個別ベンチ。jobごとにconfig・dataset fingerprint・seed・checkpoint・評価を隔離。candidateとactive checkpointを分離し、評価ゲートを越えた場合だけ昇格・rollback可能にする。

E. **データ取得**: SAFが役割・実行AIを選び、TinyCharGRUは取得ギャップや質問案を提案。host-side acquisition brokerだけがallowlist sourceから取得する。SAFのAPIが現在のHyAI公開面から確認できなかったため、SAF adapterは契約境界を作っても実接続扱いにしない。

F. **テスト分離**: Provider適合試験、実行Backend試験、蒸留変換試験、学習/評価試験を別suiteにする。実モデル・stub・pure unitを明示してレポートの混同を防ぐ。

## 依存と停止条件

- 動的Providerは明示trustされるまで実行しない。
- SAFの実APIが判明するまで、外部AIの自動選定・複数Teacher呼出しを自律稼働させない。
- llama.cpp stateはローカルAPI確認済みだが、異なるbuild/model/context間互換性を保証しない。
- Token-level KDはTinyCharGRUのchar vocabularyとの対応可能性が確認できなければExperiment止まり。
- 初期データは検証可能な決定的タスクから開始し、train/validation/testをtask generator単位で分離する。


## External specification evidence and live verification (2026-11-05)

- Official llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Upstream server implementation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp
- llama.cpp server exposes slot save/restore/erase. This is server-managed opaque slot state, not a general API to enumerate or extract arbitrary Transformer-layer hidden activations. The public embedding endpoint does not establish availability of arbitrary post-block residual-stream tensors.
- Local runtime: llama-server 0.8.0 (build 0, commit unknown); SmolLM2-360M-Instruct IQ4_NL, 229,119,360 bytes, SHA-256 1d26867b87c32c334f7b9568fde0d169d6ee7120ade6e3d0a7226d902deafe78.
- Live run on 2026-11-05 with context=256: generation smoke → slot save (19 tokens / 779,364 bytes) → erase (19 tokens) → restore (19 tokens) → snapshot delete succeeded. Restore took about 1.003 ms; the full test took about 2.487 s. The configured model was referenced in place, not copied.
- generated_text was “The output should be:” and did not correctly answer the requested number 19. State round-trip success and answer correctness are separate metrics; the test report separates generation smoke, state round-trip, and output-content verification.

## Initial dataset candidates

Start with tasks whose answers can be checked by an independent deterministic evaluator, whose character output space is small, and whose train/valid/test splits can be made by generator rule or seed.

1. **Exact short-string copy and delimiter retention** — establish input/output formatting and EOS/SEP basics. Include a controlled fraction of symbols, whitespace, and newlines.
2. **Small integer arithmetic** — use the existing 1–100 set as a baseline, then stage addition/subtraction, comparison, carry, and borrow. Validate with Python integer arithmetic.
3. **min/max, ascending/descending sort, and duplicate removal** — lists of 2–5 short integers. Separate evaluation groups for length, duplicates, and negative values.
4. **Deterministic string transforms** — reverse, selected-character replacement, and character-count. Measure rule generalization separately from surface memorization.
5. **Small finite-state transitions** — bit toggles, simple counters, and direction movement. Validate state, action sequence, and expected state with a generator and reference interpreter.
6. **Structured key extraction** — return one requested field from a fixed-schema short input. Include key order, missing keys, and extra keys in evaluation.

Avoid free-form general knowledge without source verification, automatically labeling self-generated answers as correct, or randomly splitting near-duplicate template rows across train/valid/test. External teacher outputs belong in a separate provenance-tagged candidate dataset and require deterministic evaluation or human review before approval.
