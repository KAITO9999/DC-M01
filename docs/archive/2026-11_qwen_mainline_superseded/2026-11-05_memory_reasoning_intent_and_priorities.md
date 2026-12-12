# DC-M01 メモリベース推論の意図と優先実装ロードマップ

- 作成日: 2026-11-05
- 文書の役割: 長期構想の意図を固定し、実装時の意味ずれを防ぐ。`docs/core_design_philosophy.md` を上位設計思想として、ここでは今回の推論基盤の優先順と受け入れ条件を具体化する。
- 状態表記: **既存**=コード上に存在、**拡張**=現機能を接続/強化、**未実装**=将来目標。存在するAPIや論理プロトタイプを、モデルが自律的に使える機能と同一視しない。

> **Priority-history notice (2026-11-21):** この文書は当初の意図・非目標・初期Priority 1〜5の判断履歴を保持する。ここにある優先順はプロジェクト全体の現行予定表ではない。単一共有GRUを主モデルとする過去の判断は初期Native baselineの選択履歴であり、現在の最終architecture制約ではない。現在の実装順序・設計優先度は `docs/2026-11-13_master-implementation-plan.md` と `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md` を正本とする。意味・設計意図の参照には引き続き利用する。

## 1. 目的の原文意図（設計判断の基準）

DC-M01の出発点は、AIをCPU/GPU/NPUのどれかへ「配置する」ことではなく、**メモリ配置・参照・履歴の構造を変更することで推論経路を変える**ことにある。

目標は次の通り。

1. **計算器とAIの作業状態を分離する。** CPU・GPU・NPUは計算機/実行器に徹する。AIの状態・作業世界・履歴の本体は、特定計算器の内部に閉じず、メモリ空間と状態遷移として管理する。特定バックエンドを利用できない場合も、同じ論理状態を別の実行器で扱えることを目指す。
2. **AIが内部に構築する作業世界へ介入可能にする。** AIの内部状態・履歴が構成する仮想的な作業世界に、ツール側から観測した「静的概念」や確定状態を、型付きの値・参照・履歴として導入できるメモリ空間を設ける。これにより、単発の次トークン予測だけに依存する現在の「予想で動く」挙動を越え、外部観測に基づく連続性・状態変化を扱えるよう強く支援する。これは現実世界の完全再現を意味せず、モデルの内部状態と外部検証の対応を追跡する設計目標である。
3. **可変配置で推論経路を効率化・圧縮する。** メモリ配置を変えることで、単純な二値的/固定的な思考経路に依存する度合いを部分的に外し、必要な参照・遷移を短縮または再利用する。効率化は推論の正しさ・再現性を保った条件で測定し、配置変更そのものを正解扱いしない。
4. **外部観測ルートから自律学習へ進む。** Web検索などの「見るための経路」とツールを与えたとき、観測・状態化・履歴・検証・学習を繰り返し、AI自身が学べる状態を目指す。既存LLMに対し低コスト・高効率であることは目標であり、現段階で達成済みとはしない。
5. **ハードウェア非依存の論理動作を目指す。** AIがメモリ内の状態・参照・命令を移動/再配置して働く設計により、CPU/GPU/NPU固有の思考配置に依存しない。論理メモリの移動と、OSの物理RAMページ・GPU/NPUメモリの物理移動は明確に分ける。
6. **自省と意図理解を重視する。** 内部表現の言語は、AIが扱いやすい形式へ統一・変換可能とし、外部で話す言語は入出力アダプタで分ける。内部言語をAIが自由に扱うことは研究目標であり、現状の小型モデルが自律的に発明/統一できるという前提は置かない。
7. **再帰的自己改善ループへ到達する。** 観測→状態構築→計画→操作/実行→検証→履歴→改善候補→評価→採用/rollbackを反復できるようにする。評価器や保護上限をAIが自己採点で無制限に書き換えることは許容しない。

## 2. 設計上の非目標・意味ずれ防止

- 「メモリベース推論」は、単にモデル重みをRAMへロードすること、CPU/GPU/NPU間でモデルを切り替えること、プロンプトを長くすることだけを意味しない。
- 論理スロットの並べ替え・参照切替は、物理メモリ移動やニューラル演算の変更を証明しない。各効果は別々に測る。
- 現在のLLMの内部表現が、外部から直接介入可能な完全な世界モデルであるとは仮定しない。外部ツールの観測は、由来・時刻・信頼度・検証状態を伴う明示的な状態として導入する。
- `unknown`、未観測、未検証、`not_proven`を`false`や失敗確定へ変換しない。
- 報酬、正誤、進捗、資源費用、損益/予算は別々に記録する。報酬を損益穴埋め予算として扱わない。効率報酬は正しさの検証を通過した結果に限る。
- 自己改善は「候補を作る」ことと「実運用へ適用する」ことを分離する。検証・差分・rollbackを必須にする。

## 3. 優先度1〜5 実装予定

優先度は依存関係を含む順序。後段を先に実装しても、前段の検証・状態記録がない限り統合しない。

### Priority 1 — ReAct + Plan-and-Execute + Failure Escalationを検証可能な制御基盤へ

- **狙い:** AIの意図や気合いに失敗時の高度化を任せず、システムの制御ループとして実装する。
- **既存:** 適応型推論コントローラ、計画/観測/評価の反復、読出し予算拡張、メモリ配置候補の段階試行、独立した経路検証。
- **拡張:** 失敗状態の分類と次アクションを履歴化し、`unknown`と「提供された事実から証明できない」を分離。各反復で目的・計画・実行・観測・評価・資源消費を追跡する。
- **受け入れ条件:** 予算不足時は予算を拡張し、完全探索後の未証明時は配置変更等へ進む。独立検証器が証明を受け入れた時のみ成功終了。重複した同一条件の試行を再実行しない。

### Priority 2 — 観測に応じた動的メモリ再配置

- **狙い:** 固定されたレイアウト候補を順番に試す段階から、現在の探索で得た情報を利用して、メモリ領域・セル・参照・作業状態の配置を変更する段階へ進む。
- **入力:** 現在の状態、到達可能性/参照頻度、競合・矛盾、未探索領域、過去の試行、読出し費用、検証結果。
- **出力:** 変更理由付きの配置差分。変更前後の参照整合性と状態同一性を検証し、失敗時はrollback。
- **受け入れ条件:** 同じタスク群で固定配置より正答率を落とさず、参照回数・読み出し費用・経路長のいずれかを改善。学習/評価/test分割はタスク例単位で分離する。

### Priority 3 — 複数配置/推論枝の比較・選択・枝刈り

- **狙い:** 1本の逐次経路だけでなく、候補配置・操作計画・仮説を必要時に分岐し、評価して不要枝を閉じる。ToT/GoT/LATS等の考え方は、現行のメモリ操作意味論に合う範囲で段階導入する。
- **前提:** Priority 1の試行履歴とPriority 2の安全な差分適用が使えること。
- **評価:** 正しさ/独立検証、見込み進捗、未解決条件、メモリ/実行費用を分離して採点。自己評価だけで正解確定しない。
- **受け入れ条件:** 単一経路ベースラインと比較し、固定資源予算下で成功率または正しい解への到達率を改善。枝数・最大深度・計算費用に上限を持つ。

### Priority 4 — LKMM/状態遷移・履歴の連続性を明示化

- **狙い:** メモリを単なる静的配置ではなく、状態・履歴・時間的依存を保持する作業世界として扱う。観測された静的概念を、状態の由来と有効時点を持つ形で導入する。
- **内容:** typed state、状態遷移、イベント履歴、参照/依存関係、時刻/版、スナップショット、復元、差分検証を明確なデータ契約として整理する。既存のQwen tensor state操作や履歴基盤は、対象モデル固有の層と汎用状態モデルを分離して接続する。
- **受け入れ条件:** 保存→別プロセスで復元→同一操作を再実行した際、状態・履歴・出力の整合性を検証できる。時間順序や未観測区間を推測で補完しない。

### Priority 5 — 経験/自省/学習ループを既存記憶基盤へ接続

- **狙い:** 成功・失敗・部分進捗・観測・配置選択の結果を、Curiosity、SpecialistMemoryStore、VirtualMoERouter等の既存構成へ接続し、同じ失敗の再発を減らし、再利用可能な経験へ変える。
- **内容:** 実行軌跡の保存、失敗箇所の局所化、経験の検索/再利用、候補方針の評価、報酬/費用分離、採用・棄却・rollback。最初はSmolLM2-360Mを環境観測・説明・候補生成に使い、ホスト側検証器を正誤の根拠とする。
- **受け入れ条件:** 学習・記憶利用あり/なしのpaired testで、正答率、同一失敗再発率、誤検索率、レイテンシ、メモリ費用を比較。未検証出力を正解データへ自動登録しない。

## 4. 実装・検証時の共通計測

- 正答率/独立検証成功率、拒否の適切さ、`unknown`/`not_proven`率
- 配置差分、参照/読み出し回数、推論経路長、候補枝数
- p50/p95遅延、ピークRAM、ストレージ、計算器別実行時間と転送費
- 同一失敗の再発率、経験検索の有用率/誤検索率、rollback率
- モデル/トークナイザ/ランタイム版、入力・観測の由来、履歴と設定のハッシュ

成功・進捗・資源効率は独立したフィールドで記録する。結果を単一スカラーへ早期に潰さず、採用判定に用いる重みは別途校正する。

## 5. 初期検証モデルを実際にメモリ配置型へ変換する

- 初期モデル: `Download/AI_models/SmolLM2-360M-Instruct-iq4_nl.gguf`
- **正しい実験目的:** 現在のDC-M01のAI実装/モデルをSmolLM2-360Mへ置き換え、SmolLM2をメモリ配置型推論基盤へ変換・接続して、このTermux環境で実際に推論させる。SmolLM2は設計書を読むだけの外部レビュアーではなく、メモリ配置型AIの最初の実動作モデルとする。
- **変換の意味:** GGUFをllama.cppで通常推論するだけ、環境説明をプロンプトに注入するだけ、既存の小型GRUに置き換えて同じロジックメモリAPIを呼ぶだけでは完了としない。SmolLM2の実際の推論状態/実行経路とDC-M01のメモリ配置・状態・履歴を、モデルの生成処理中に意味のある形で接続する必要がある。
- **初期の実装境界:** まずはモデル重み自体を任意に物理再配置することを前提にせず、モデルの推論ステップ/内部状態がDC-M01の管理する可変メモリ状態を読み書き・参照できる論理統合を実現する。物理RAM/GPU/NPU上の移動や、推論の全演算が置換されたことは別途証明する。
- **AI自身への問い:** 実際に変換されたSmolLM2を稼働させ、その実行環境・現在のメモリ状態・履歴・操作可能な機能を観測させる。そのうえで「何を理解したか」「どの状態/挙動に問題を感じるか」「どう改善すべきと考えるか」を尋ね、回答をユーザーへ提示する。観測できない項目は推測させず、unknownとして扱う。
- **検証:** 通常のSmolLM2 llama.cpp推論をベースラインにし、メモリ配置型統合経路での応答・状態遷移・履歴の保存/復元・実測コストを比較する。モデル自身の説明は観測事実や正誤判定の根拠とせず、ホスト側計測・独立検証器と照合する。
- **制約:** 初回の外部レビュー試行（下記記録）は目的を取り違えた補助実験であり、SmolLM2のメモリ配置型変換や実動作の達成を意味しない。

## 6. 進行状況

- [x] メモリベース推論の意図・非目標を明文化
- [x] 優先度1〜5の範囲・依存関係・受け入れ条件を文書化
- [x] メモリベース推論の意図・優先度1〜5を文書化
- [x] 初回の「外部レビュアーとして環境説明を渡す」試行を記録（ただし本来の目的とは異なる経路）
- [ ] 現行AI/モデル実装を確認し、SmolLM2を実際に置き換え対象として載せる境界を特定
- [ ] SmolLM2の生成中にメモリ配置・状態・履歴を接続する最小実動作経路を実装
- [ ] 変換済みSmolLM2に環境/自身の観測可能状態を検査させ、回答を保存
- [ ] 通常GGUF推論とメモリ配置型経路を同一入力・予算で比較し、意図との整合を評価


## 7. 初回の外部レビュアー試行（目的誤認の記録）

- 実行: Termux `llama-cli`、指定GGUF、seed `20261105`、temperature `0.3`、4 threads、single-turn。CLI exit code 0。
- 実行時の診断: `ggml_opencl: platform IDs not available`。OpenCL/GPU経路は確認できず、通常のGGUF推論で文章を生成した。
- この試行はSmolLM2に環境説明を渡して外部レビュアーとして回答させたもので、ユーザーが求めている「現行AIをSmolLM2へ置き換え、メモリ配置型へ変換して実際に推論させる」実験ではない。
- よって、起動/生成のスモークテスト結果だけを参考ログとして残す。モデル回答の質や自己内省を、メモリ配置型推論の実証として採用しない。
- 生ログ: `reports/2026-11-05_smol_environment_review.txt`。評価メモ: `reports/2026-11-05_smol_environment_review_assessment.md`。

## 8. Clarified foundation split and long-term learning direction (2026-11-05)

The intended split is not just a naming split between a native model and a third-party model. It establishes separate ownership boundaries while keeping DC-M's shared foundations reusable:

- **Native-learning foundation**: DC-M-owned AI/model, model-specific state, training, multi-teacher distillation, and future AI-proposed learning-material acquisition. TinyCharGRU is the first instance, not the final architectural limit.
- **External-AI intake foundation**: adapters and runtime-specific access for externally produced models. The near-term experiment is direct integration into DC-M-managed memory/state to evaluate how much inference continuity can be retained, rather than treating the external model as a reviewer.
- **Shared foundations**: model-independent memory semantics/persistence, compute executors, bounded execution/actions, and feedback/evaluation records. Shared feedback does not imply every model can be trained by DC-M.

For external integration, separately report (a) prompt/context/history bridge, (b) runtime-managed session/KV continuity, (c) verified DC-M-managed inference state, and (d) physical memory placement. These are distinct evidence levels. The current SmolLM2 bridge is at level (a); it must not be described as direct internal-state import. The next technical task is to inspect the llama.cpp interface and determine whether a verifiable level-(b)/(c) path is feasible; if not, preserve the experiment as a measured baseline and document the runtime limitation.

TinyCharGRU's longer-term path may use external models as teachers and may propose or gather new material itself. Acquisition must retain provenance and be gated by permissions, resource budgets, source validation, independent evaluation, and rollback. Teacher-generated content is not automatically ground truth.

## 8. SmolLM2 memory bridge implementation checkpoint (2026-11-05)

- Added `src/smol_memory_runtime.py`: the actual SmolLM2 GGUF inference callback is invoked after DC-M01 memory-graph context selection/composition. Host-observed state is JSON-validated and size-bounded; the generated answer is committed through `MemoryReasoningCore`; turn history and the graph snapshot are atomically persisted through `MemoryStore` and restored by a new runtime instance.
- Added `python -m src.runtime_cli smol-memory PROMPT [--state JSON_OBJECT]` as an explicit CPU route. If state is omitted, it captures runtime/model identity and known capability flags; unverified GPU/NPU claims remain false.
- Added tests for graph composition and commit, observation validation, empty-generation refusal without persistence, and persistence/reload of history.
- **Active Path impact:** no change to the default resident `npx DC-M start` route. The new `smol-memory` route is an explicit experimental integration entry; TinyCharGRU remains the configured default and its existing paths are unchanged.
- **Scope limit:** this establishes model-backed inference with DC-M01-managed logical memory and persistent state. It does not yet replace the TinyCharGRU inside the resident learning/self-reflection service, expose llama.cpp's internal KV cache as mutable DC-M01 memory, or prove physical memory relocation. Training/reward adapters remain model-specific and are not connected to SmolLM2.
- **Live smoke observation:** the installed 229,119,360-byte GGUF completed CPU inference (about 9.5 s in one run), and the graph commit/persistence path completed. The small model's answer largely echoed the supplied observation/prompt rather than giving a useful self-audit; successful execution is not evidence of semantic quality. The default llama.cpp build reported no usable GPU/OpenCL device. This is a known quality/route limitation, not a pass on self-reflection.
- [x] Implement and test the bounded SmolLM2-to-logical-memory bridge and explicit CPU CLI entry
- [ ] Integrate SmolLM2 as a selectable resident-agent model while disabling incompatible TinyCharGRU training hooks safely
- [ ] Establish a genuine model/runtime state interface (including inference cache/state where supported), not only prompt/context composition
- [ ] Run repeated, controlled self-observation and compare model answers against host-observed facts and independent checks
