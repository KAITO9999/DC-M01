> **System-level supersession (2026-11-28):** this is an audit/history document. Its single shared-GRU conclusion and 2026-11-13 model hierarchy are historical decisions, not current DC-M architecture authority. The current target is UICL above independently selectable inference methods, including the BLT-D → NCM → H-Net method family; see docs/2026-11-28_unified-inference-architecture.md. Learning dependencies are ordered in docs/2026-11-28_unified-inference-learning-sequence.md. Preserve implementation evidence and model/memory/tool safety boundaries; use the current Master Plan for priorities.

> **Audit time boundary:** sections 1–10 describe the repository state at the initial 2026-11-13 audit and are retained as evidence/history. Later corrections in sections 11–13 and the master schedule supersede updated status rows. The cross-track master schedule is `docs/2026-11-13_master-implementation-plan.md`.

# DC-M01 設計目標・実装乖離の統合整理 — 2026-11-13

Status: architecture reconciliation / implementation planning. No model, runtime, policy, dataset, or checkpoint behavior is changed by this document.

## 0. 結論

この監査時点では、Qwenの内部state/KV/GDNを移植する案から、Native modelと型付きメモリ・作業世界・検証済み操作を組み合わせる案へ整理していた。これは2026-11-13時点の判断記録であり、現在の主線は単一GRU固定ではなく、Canonical Dynamic Memory / Spatial Worldの上にUICLを置き、BLT-D/NCM/H-Net等の方式をtask・品質・資源に応じて選択/合成する構造である。

2026-11-13時点では、2026-11-11のGRU共有方針をNative候補の優先根拠としていた。これは当時の判断記録として残すが、現在のメインモデル構造を拘束しない。TinyCharGRUは比較baseline/専門経路の候補として保持し、モデル容量・tokenizer・head・学習方式・他方式との合成はUICL配下で品質/資源/汎化を測って選択する。

Qwen/llama.cppは、必要に応じた外部実行・教師・比較・蒸留候補として残す。Qwenの起動/量子化/ネイティブforward・KV/GDNを完成させることは、現段階のメイン開発のP0ではない。`configs/runtime.json` が `qwen35-memory` を選んでいるという運用上の事実と、最終的な自作モデルの設計目標を混同しない。

メモリベース推論の核心は、LLMへ長い作業説明を毎回渡すことでも、ホスト側Pythonが推論を代行することでもない。**モデルが参照・配置・状態・操作を扱える型付き作業世界を用意し、モデル提案→ホスト検証→実行→結果の再入力→検証・履歴化を一つの学習可能な循環へ接続すること**である。

## 1. 設計文書の優先関係と旧方針の扱い

| 文書 | 役割 | 現在の扱い |
|---|---|---|
| `docs/core_design_philosophy.md` | メモリ内作業世界、型付き配置、命令、計算器/AI分離、報酬・安全境界の上位思想 | 上位の設計思想として維持 |
| `docs/TERMINAL_GOALS_memory-world-checklist-hyai.md` | 世界モデル/実効ニューロン仮説、モデル側チェックリスト、sandbox、環境フィードバック、引き継ぎの終盤目標 | 長期目標の正本。実装済みと混同しない |
| `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md` | TinyCharGRU共有coreの歴史的なネイティブ・マルチモーダル候補設計 | **比較候補/履歴。最終構造はUICL設計に従う** |
| `docs/2026-11-11_tinychargru_unified_multimodal_status.md` | その方針の実装済み部分と未実装境界 | 現在のモデル差分の証拠 |
| `docs/2026-11-11_shared-model-duplex-iterative-refinement-inference.md` | Qwen 2-slot Duplex/NCMとNative GRU routing-contextの実験 | Qwen側は外部routeの任意実装。bounded background work/complexity routingの意味論と評価軸のみNativeへ選択的に再利用 |
| `docs/2026-11-09_memory-first-implementation-roadmap.md` | メモリ意味論、device residency、HOT/WARM/COLD、計測の実装順序 | 共通メモリ/計算基盤のロードマップとして維持。モデル主線は本書で補正 |
| `docs/2026-11-09-memory-first-workbench-expansion.md` | Workbench、ツール、Remote、SceneGraph、Qwen state移植などを含む歴史的拡張計画 | 共通基盤・安全境界は有効。Qwenを最初の主モデルとする決定は2026-11-11のGRU方針で superseded |
| `docs/2026-11-09_memory-first-implementation-roadmap.md` の2026-11-12追記 | 言語学習前に計算器・型付きメモリ・検証器・tool traceを用意する方針 | P0の考え方を維持。ただし外部Qwenへの依存ではなく、native model向けの契約/traceを先に整える。旧P3の外部vision encoder経由案はnative mainlineとして superseded |
| `docs/2026-11-05_memory_reasoning_intent_and_priorities.md` | ReAct/Plan-and-Execute、動的配置、枝刈り、状態履歴、経験学習の優先事項。SmolLM2を使う初期実験も記録 | 推論の意味論・評価条件は有効。SmolLM2初期統合は外部intake実験として扱い、メインモデル選定とは切り離す |
| `docs/2026-11-08-recurrent-model-conversion.md` | Qwenのrecurrent state移植/蒸留検討 | 別個の研究枝・参考資料。メインモデルの必須経路ではない |
| `docs/2026-11-05_foundation-and-access-implementation-plan.md` | Native Learning / External Intake / Shared Foundationsの所有権分離 | モデルと共有基盤の責務分離の根拠として維持 |
| `docs/2026-11-05_hyai-mutual-auth-integration-plan.md` | HyAI双方向連携・暗号認証・scope設計 | 外部連携の将来仕様。Remote contractだけで接続済みとしない |
| `docs/ACTIVE_PATH.md` | 現在の実行入口・設定・provider・実験境界 | 運用事実の正本。最終設計とは別レイヤーで表示する |
| `docs/FOUNDATION_ARCHITECTURE.md` | Native Learning / External Intake / Shared Foundationsの所有権分離 | モデル/基盤の境界は維持し、native modelの具体形は11-11 GRU方針を反映 |
| `docs/2026-11-09_memory-first-implementation-status.md` | 11-09/10のmemory/compute/Qwen実装証拠 | 外部Qwenの運用テスト記録として保持。現行のmain-model選択とは区別 |

### superseded扱いにする内容

- 本書の「一つのDC-M所有GRUモデルを中心にする」という結論と、11-11 GRU計画をメインモデル構造の現行方針とする表は、2026-11-28のUICL上位構造により superseded。GRUは候補baseline/専門経路として評価する。

- 2026-11-09 Workbench expansionの「最初のモデル変換先はQwen3.5 hybrid state port」という選択は、メインモデルについては2026-11-11のnative GRU方針で置換された。
- 2026-11-08 recurrent conversionのQwen state APIや移植計画は、その研究成果・外部モデル比較として残すが、ネイティブモデルの必須工程にはしない。
- Qwen providerの`mmproj`欠落はQwenルート単体の起動条件の問題であり、native GRUの設計・学習を開始できない理由にはしない。
- 前回の `2026-11-13_architecture-audit.md` がQwen起動ブロッカーを最初の実装順に置いた部分は、ユーザーの優先意図と11-11のモデル方針を十分に反映していなかった。本書の順序を優先し、Qwen整備は低優先度へ戻す。

## 2. 目指すシステムの構造

```text
外部入力（日本語 / code / image / later video）
        │
        ▼
モダリティ別 input adapter / tokenizer / observation parser
        │  同じlatent/state契約へ変換
        ▼
唯一のNative GRU Core ─────── GRU recurrent state / model revision
        │
        ├── text/code response head
        ├── structured action / memory-operation proposal head
        └── visual / scene-graph / layer output heads
        │
        ▼
Typed Cognitive Workspace（Model-independent shared foundation）
  FACT / INTENT / HYPOTHETICAL
  ORIGINAL / PREDICTED / evidence / provenance / refs
  DYNAMIC / STATIC × HOT / WARM / COLD（独立した軸）
  Task / stage / checklist / intermediate values / history
        │
        ▼
Model proposal → schema/precondition/capability/budget validation
        │
        ▼
Command Queue / Trusted Operation Broker
        │
        ├── Memory operations / safe calculator / verifiers
        ├── Local tools / read-only Web / document & media adapters
        └── Isolated execution backend (Android helper / PC container / remote)
        │
        ▼
Typed result + source + verification + measured resource events
        │
        ├── Workspace / recurrent contextへ戻す
        ├── VERIFY → COMMIT / rollback
        └── provenance付き経験trace → evaluation → candidate training data
```

### 2.1 モデル状態・認知メモリ・履歴は同じものではない

最低限、次の所有権を分ける。

| 領域 | 保持するもの | 変更主体/境界 |
|---|---|---|
| Model Core | GRU重み、入力/出力adapter、tokenizer、model revision | 学習jobとhost promotion gate |
| Recurrent State | GRU hidden state、生成中の状態 | native inference runtime。model revisionと紐付ける |
| Cognitive Workspace | FACT/INTENT/HYPOTHETICAL、値、関係、参照、task状態、中間結果 | typed memory API。モデルは提案し、検証済み操作で更新 |
| Command Queue | 型付きoperation proposalと実行要求 | モデル提案は未認可。host brokerだけが認可/dispatch |
| History / Experience | 入力、観測、提案、実行、結果、検証、失敗、コスト、採否 | 追記型・provenance保持 |
| Physical Memory | RAM/SSD/GPU/NPUの実バッファやcache | OS/backend executor。論理配置変更だけで物理移動を主張しない |

**一つのGRUを使うことは、全データをGRU hidden state一つに押し込むことではない。** GRU stateは逐次的なモデル内部状態、Workspaceは参照可能・永続化可能な型付き作業世界として別々に管理し、明示的な境界/APIで相互に利用する。

### 2.2 Memory deskと物理tierを混ぜない

- DYNAMIC / STATICは寿命・再利用・永続化審査の区分。
- HOT / WARM / COLDはアクセス頻度・遅延・保存媒体の区分。
- 例として、STATIC/HOTの固定schema、STATIC/COLDの低頻度知識、DYNAMIC/HOTの現在turn、DYNAMIC/WARMの再開待ち作業があり得る。
- Deskとtierを一つの六分類へ固定せず、寿命・再利用性とアクセス配置を直交した属性として扱う。

## 3. 現在の実装と目標の乖離

### 3.1 Native GRUの実際のターン間メモリ経路

現在のNative `PersistentAgentRuntime.respond()` は、モデル自身が過去のhidden stateやWorkspaceを直接走査する方式ではない。実際の経路は次のとおり。

1. `MarkdownHistoryCache.retrieve_sessions()` が過去の会話を最大8件取得する。
2. `MemoryRegionReasoner.prepare()` が入力を検査し、履歴候補を語句overlap/importanceなどで選別する。`MemoryReasoningCore.rank_contexts()`、`MemoryComputeSpace`、`MemoryWorkspace`の論理slotをホスト側で使う。
3. 選択した履歴を文字列へ整形し、token budget内でtrimして現在のpromptへ連結する。
4. `PersistentAgentRuntime`はその合成promptを`infer()`へ渡し、NativeProviderは`TinyCharGRU.generate_cached()`を呼ぶ。
5. 回答後、`MemoryRegionReasoner.complete()`がanswer slotとmemory graphのreadbackを確認し、Markdown historyへ追記する。

この経路でモデルが受け取るのは**ホストが選んだ履歴を含む文字列prompt**である。モデル自身がMemoryWorkspaceのcellを直接load/storeしたり、次のturnにhidden stateを持ち越して操作する経路ではない。

さらに、現在のcheckpointは`attention_io_mode=true`。そのため`generate_cached()`はfull-prefix `generate()`へfallbackし、NativeProviderが作る`KVStateCache(capacity=64)`はこの構成では実質利用されない。仮にattentionを無効にしてcacheが使われても、cache keyはprompt/routing context/tokenizerとmodel revisionに結び付くprefix再利用であり、異なる会話turnのGRU hidden stateを継続するpersistent conversational stateではない。

したがって現状は、**ホスト側の外部メモリ検索＋prompt composition＋通常のモデル生成**であって、目標とする「モデルが型付き作業世界を参照し、操作proposalを発し、その結果を自分の状態へ取り込む」構造とは段階が異なる。これは現在の基盤が無価値という意味ではなく、上記の履歴検索・provenance・予算管理・検証を将来のModel I/O/Action contractへ接続する必要があるという意味である。

実装上は次のメモリを別々に保持しており、同じ「memory」という名前で統合してはならない。

- `MarkdownHistoryCache`: 会話履歴の永続保存・検索。
- `MemoryWorkspace`: 最大8 slotのPython管理key/value workspace。論理slotの並べ替えであり、物理RAM移動ではない。
- `MemoryReasoningCore` / `MemoryComputeSpace`: typed operationとprompt/answerのhost-side処理。
- `MemoryWorkbench`: FACT/INTENT/HYPOTHETICAL、evidence、model proposal等のtyped placement。
- `TaskTree`: dependency・ready/blocked・approval・execution lifecycle。
- GRU recurrent hidden state: 本来はNative inference側が所有するモデル内部state。現在のturn間共有は未接続。

### 3.2 その他の実装差分

| 領域 | 現在あるもの | 目標との差 / 次に必要な境界 |
|---|---|---|
| Native model | 21,338 parameter級のTinyCharGRU、単一`nn.GRU`、26-token character checkpoint | 現行checkpointは数値文字列80/20の小規模実験。ByteTokenizerはあるが既定はchar。コード/言語汎化を示していない。次モデルは新checkpoint lineageで設計し、旧checkpointを完成形として延命しない |
| One-GRU multimodal | `forward_image()`にConv2d patch adapter、2D sin/cos位置、同一GRU、RGB reconstruction headがある | production caller・native SFT trainerとの接続が見つからない。画像stateをテキスト生成へ引き継ぐ共通sequence API、modality境界/位置/region情報、画像-文章共同lossが未接続。現状は画像再構成の実験であり視覚理解ではない |
| Code/language | ByteTokenizerとbyte-SFT smoke test | `experiment.json`はtokenizer_kindを指定せずcharが既定。コード構文/型/制御フロー/API/デバッグを学習した証拠なし。コードと日本語を同じ語彙で扱えることと、意味を理解することを分ける |
| Native action | `NativeProviderSession`にhost呼び出しのreadonly `web_search`、Native model statusで`model_tool_selection_connected=false` | TinyCharGRU発のAction Decoder/tool loopは未接続。外部Qwenの`<dcm_tool_call>` loopは別実装で、native modelへ転用済みと扱わない |
| Memory workbench | JSON placement、FACT/INTENT/HYPOTHETICAL、ORIGINAL/PREDICTED、evidence、DYNAMIC/STATIC、proposals、snapshot | モデル内部tensorへ直接注入される経路ではない。Qwen等の外部モデルにはbounded JSON/context bridge。Native GRUに対してはprompt preparation/host-side memory APIの段階 |
| Task tracking | `MemoryReasoningCore`が同一turnでMemoryWorkbench task/checklistとTaskTree planを両方生成し、両方を更新 | task/stage/checklist状態が二重に保持され、同期コードが必要。TaskTreeをworkflow DAG/stateの正本にし、Workbenchはtyped placements/evidence/proposalsを保持、ChecklistはTaskTreeから投影する案を比較する |
| Memory operations | `MemoryComputeSpace`のbounded typed operations、CPU executor、transaction、`MemoryLayoutReasoner`のspecialized fact-graph BFS | `MemoryLayoutReasoner`は最大64 factsの限定symbolic proofで、主にdashboard/adaptive reasoning経路。汎用LLM/GRUの思考を置換したものではなく、native modelの自主的なoperation proposal loopとも未接続 |
| Effective Neuron runtime | `EffectiveNeuronRuntime`: contiguous IDs、SoA arrays、CSR edges、ACTIVE/PARTIAL/DORMANT/SUPPRESSED、event/dense/auto CPU reference | P0 algorithmic substrate is implemented and parity-tested, but it is not connected to the DC-M GRU, recurrent ModelState, model-generated ActionProposal, or TaskTree. No physical memory pinning or GPU/NPU CSR kernel; `ResidentMemoryStore` remains vector-buffer only. See `docs/2026-11-13_effective-neuron-research-plan.md` |
| Iterative refinement / Duplex | hostのdeterministic `IterativeRefinementPlanner`、Qwen外部runtimeの2slot/shared weights、Native GRUの`generate_refined` | 学習済み階層モデルではない。Nativeはrouting contextを渡す経路。QwenのDuplex toolとは実装境界が異なる。必要な独立検証やbranchingへ意味を揃えてから共有API化する |
| Scene representation | `SceneGraph`にTEXT/PATH2D/MESH3D/ANIMATION、basic SVG export | layer/region/palette/contour/z-order/occlusionの意味スキーマが不足。production model/training integrationなし。rendererもbasic SVG範囲。11-11 planのvisual targetと一致させる拡張が必要 |
| Training/data | completion-only JSONL SFT、teacher candidate/provenance/approval、QAT/reward/elite gates | 学習データは数値string task familyの80/20。`read_jsonl()`が全件をlistへ読む。画像学習trainer/scene labelsなし。Tool tracesも実行器のverified outputを使うnative学習集合として未接続 |
| Web / acquisition | 固定host readonly query search、local JSONL candidate intake、provenance/license checks | `acquisition_sources.json`は空、generic HTTP hard freeze、任意URL/page fetch/downloadなし。検索権限と学習候補取得/昇格を別capabilityに保つ |
| Execution / sandbox | typed file gateway、argv-only command runner、sandbox profile validation、FeatureFreeze | command allowlist empty、command/files-write/delete/Remote/autonomyはfrozen。resource profileは要求値の検証のみでOS-level isolation/quotaは未適用。PRootをsecurity boundaryとみなさない |
| Compute | CPU reference、Vulkan/Rust resident/batch/fused primitive、OpenCL/NNAPI/QNN probes | current phone Vulkan resolves to llvmpipe software; OpenCL platformなし、NNAPI acceleratorなし。論理placementとphysical residency、microbenchmarkとmodel inferenceを分けて扱う。PC GPU/NPUは別hostで再測定 |
| Reward / improvement | event-local reward/cost、verified feedback stores、checkpoint reserve/rollback、student freeze | まだnative model learning loopへの意味的なmemory/tool trace学習接続が不十分。reward policyのヒューリスティックを学習済み認知と呼ばない |

## 4. 先に統合したい設計契約

### 4.1 Model I/O contract

Native modelの一つのpublic contractを用意する。少なくとも以下を明示する。

- `ModelInput`: modality、token/patch/structured payload、source、position/region metadata、recurrent-state reference、budget。
- `ModelState`: model revision、tokenizer/schema revision、GRU hidden state、sequence/session identity。
- `ModelOutput`: text、structured scene output、ActionProposal、refusal、uncertainty/unsupported flags。
- 同じGRU coreへ入ったこと、state continuity、checkpoint restore、modality間のstate引継ぎはテストで証明する。
- Qwen/llama.cppは別ExternalProvider adapterで同じhost contractへ近づけるが、opaque internal stateがあるときはそれをnative ModelStateと偽装しない。

### 4.2 Typed memory / planning contract

- Workspace placementを唯一の型付きdata/provenance/evidence storeにする。
- TaskTreeを依存関係、ready/blocked/approval、実行/検証/commitの唯一のworkflow-state ownerにする。
- Workbenchはtyped placement、desk/tier、model proposal、evidence、static promotion候補を所有し、同一task lifecycleのstage/statusを別系統で再管理しない。
- Model-facing checklistはTaskTree stateのbounded projectionとし、モデル提案はpending/non-executableで保存する。
- Dynamic cleanup、static promotion、HOT/WARM/COLD移動は各々異なる状態遷移として記録する。

### 4.3 Action / execution contract

モデルが出すのは実行要求ではなく、schema-bound proposalとする。

`ActionProposal = {operation, typed_arguments, memory_refs, expected_result, preconditions, rationale_ref}`

Host brokerはschema、参照先、事前条件、capability、approval、resource/time/output budgetを検証し、許可されたexecutorだけを呼ぶ。実行結果は`ToolResult`としてsource、measurement、verificationを付けてWorkspaceへ戻す。失敗、拒否、retry、repair、rollbackは別状態にする。

最初から任意shellや任意Pythonを与えない。calculator、memory read/copy/follow/compare、path search/verify、scene operationsなど、決定的で独立検証できる小さなoperationから始める。

### 4.4 Experience / training trace contract

少なくとも次の要素を1 traceとして関連付ける。

- task family、input/intent、observation/source/version/hash/license
- pre-state/memory references、モデルrevision、tokenizer/schema revision
- model proposal、accepted/rejected理由、tool/operation、typed arguments
- execution result、independent verifier outcome、final response
- attempts、failure class、retry/fix/rollback、human correction
- latency p50/p95、peak RSS、transferred bytes、device/backend、temperature/energyが測れた場合の値

教師ラベルの正しさは実行器/独立検証器/出典から得る。モデル自己採点やWebからの未検証取得を自動的にground truthへ昇格しない。

### 4.5 複数予定表の順序を統合する

11-11のGRU visual planは「SceneGraphのlayer/region/contour拡張→deterministic renderer→synthetic exact labels→同じGRUでvisual task」の縦切りを最初のvisual実装sliceに置く。一方、11-12のmemory-first roadmapはcalculator/typed memory/verifier/tool schema/verified traces/streaming SFTをP0にし、画像/SceneGraphをP3に置く。これは設計目標の矛盾というより、**モデル共通の認知・操作基盤の優先順**と**視覚モダリティの最初の実装slice**を別の尺度で並べている。

統合案:

- モデル共通基盤では、Model I/O/state revision、typed Workspace/TaskTree、ActionProposal/ToolResult、verified trace provenanceを先に固定する。これは日本語・コード・画像のどのtask familyにも必要になる。
- Visual側では、モデル学習を始める前にSceneGraph schemaと決定的renderer、synthetic dataset generatorを独立した小さな縦切りとして作れる。これらはQwen/外部vision encoderを経由せずに正解ラベルを作る基盤であり、11-11計画の初期成果物として残す。
- 両方の契約が揃った後、verified tool tracesとsynthetic visual tracesを同じNative GRU training/evaluation frameworkへ別task familyとして接続する。最初から全taskを混ぜず、単独baseline→統合ablationで進める。
- 旧roadmap P3の「Qwen vision/別encoder→SceneGraph」はNative mainlineには使わない。外部教師/比較に限る。

この整理なら、memory-based reasoningを後回しにせず、同時に視覚計画の最初の検証可能な成果も失わない。

## 5. 推奨する再編・実装順

### Phase A — 設計正本とActive Pathを同期

- 本書と`core_design_philosophy.md`、`TERMINAL_GOALS...`、`GRU-native multimodal rebuild plan`、`ACTIVE_PATH.md`の責務を固定する。
- Qwen/SmolLM2はExternal Intake/Teacher/Referenceの任意ルートとして明記し、Native mainlineの工程表から外す。
- 実際に動くRuntime Providerと最終Native model targetを別欄で表示する。
- Git baselineがない現状では、まず生成物を除外するsnapshot/version-control baselineを作ってから大規模移動を行う。

### Phase B — Native model coreの次checkpoint契約

- 旧26文字checkpointをbaselineとして不変保存し、次checkpointを新lineageで作る。
- ByteTokenizerをコード/日本語の初期候補にする。context length、未知byte、UTF-8往復、code token costを測る。必要なら後でBPE等と比較。
- `attention_io_mode`の役割を決める。現行はGRU全系列後にparameter-free causal attentionを行い、`forward_step()`は拒否、`generate_cached()`はfull-prefix fallbackする。新モデルの長文/逐次stateに必要かを測定し、旧checkpointの互換性を壊さず別lineageで判断。
- Text/code/vision adapterが同じGRU stateを共有できるModel I/O contractを作る。

### Phase C — Workspace / TaskTree / Tool contractを一本化

- TaskTreeとWorkbenchの重複task stage/statusを整理する。TaskTree=workflow、Workbench=typed memory/evidence/proposalsを基本案とし、既存snapshot migrationと回帰テストを先に作る。
- Typed ActionProposal / ToolResult schemaとcapability gateを固定する。
- Native Action Decoderをまだないものとして扱い、host側で検証できる小さなtrace generator/reference policyを先に作る。

### Phase D — Verified tool traces と逐次学習

- calculator、memory operation、independent verificationを用いた日本語traceを生成する。ツール不要/必要、引数不正、失敗、矛盾、検証不能、再試行、拒否を含める。
- SFTのcompletion-only loss、source weighting、task-family split、checkpoint promotion/rollbackを維持しながら、bounded streaming data pathへ改修する。streaming intakeだけでなくtokenization、shuffle、evaluation、dataset fingerprintまでRAM上限を考慮。
- 「モデル単独」「memory支援」「tool支援」「combined」のquality/costを分離測定する。

### Phase E — Native visual/world curriculum

- `SceneGraph`にcontour、closed region、region identity、palette、line/flat/shadow/highlight layer、z-order/occlusion、adjacency/containmentを追加。
- まずローカルsynthetic generatorとdeterministic rendererを実装し、既知の正確なscene→image/labelを生成する。
- 画像→structured scene/layer、line-art+palette→flat-color、scene→render、render→sceneのround-tripを同一GRUで学習する。RGB reconstruction lossだけを理解度判定にしない。
- text/code/visual tokensが同一GRU stateを使うこと、modality間state continuation、held-out scene topologyを検証する。
- 外部image dataset acquisitionはlocal synthetic data/provenance/rendererが機能した後の別gateとする。

### Phase F — Isolated executionとRemote

- Tool GatewayをExecutionBackend interfaceから切り離し、Android isolated helper、PC rootless container、authenticated remoteを選択可能にする。
- 現行CommandToolRunnerをそのまま解凍しない。実出力上限、process-tree cleanup、workspace confinement、environment allowlist、CPU/RAM/disk/time/network quotasが必要。
- HyAI mutual authenticationは別のsecurity projectとして鍵管理・scope・replay・revocation・E2Eを通すまで未接続扱い。

### Phase G — 最適化・配置・学習済み自己調整

- NCM/Memory/duplex/MoE/branchingは一度に有効化せず、単独ablation。
- Memory placementの改善はlogical access count/route/latencyの改善をまず証明し、physical RAM/VRAM residencyとは区別。
- GPU/NPU選択は実デバイス・正確性・end-to-end transfer/setupを測定してから。今のTermux llvmpipe結果を物理Adreno/PC GPUの性能と扱わない。
- 学習で自己調整するのは検証済みの範囲に限り、policy/permission/host ceilingsはhost-ownedのまま。

## 6. いま優先しないもの

1. Qwen native forward/KV/GDN移植やQwen provider起動・mmproj再整備。ユーザーが再利用/比較を必要とした時に扱う。
2. 4B級モデルの常駐最適化をメインモデル開発の前提にすること。
3. GPU/NPUへ一律に移すこと、物理PIMを先に実装すること。
4. 学習済みでないLatent MoE、NCM、expert specializationを性能改善として有効化すること。
5. 既存巨大ファイルの一括分割、src全体の再配置、JSON→SQLite全体移行。API/ownerが固まった機能単位で行う。
6. PRootの中に任意shellを公開して仮想Linux完成とすること。

## 7. 今回の根拠と未確認

確認済み:
- `configs/runtime.json`のprovider選択は`qwen35-memory`。これは現行設定値であって、最終モデル方針を決めない。
- `checkpoints/dc_m01_tiny.pt`はvocab 26 / embedding 32 / hidden 64 / attention I/O mode、約21,338 parameters、数値応答80/20データに対応する。
- ByteTokenizer、`forward_image()`、GRU `forward_step()`、NCM routing、LatentExpertPoolは実装済み。ただしそれぞれの学習/統合/実行条件は限定される。
- `forward_image()`の検索上の実利用callerはモデル本体とtestのみで、native SFT trainerやproduction providerへの画像→文章/SceneGraph pathは見つからなかった。
- SceneGraphは検証/serialization/basic SVG exportまでで、scene generation trainingやimage modelとの接続は見つからなかった。
- MemoryReasoningCoreは一turnについてWorkbench task/checklistとTaskTree planを別々に生成/更新する。
- NativeProviderSessionのWeb searchはhost actionで、statusに`model_tool_selection_connected=false`。Action Decoderは未接続。
- `MemoryLayoutReasoner`はbounded symbolic graph taskであり、Native GRUの思考を置換する経路ではない。
- Full test suiteは前回修正後に1,039 tests passed / 7 skipped、exit 0。NCM日本語keyword二重加点は修正済み。

未確認/未実施:
- 新Native GRU設計の最終parameter budget、tokenizer最終決定、train curriculum、hidden-state schemaは未確定。
- 現在のprovider runtimeがこの瞬間に正常起動・稼働しているかは別途live statusで確認していない。設定選択を稼働証明としない。
- GRU一つで全modalitiesを実用品質にできるか、必要な学習量/速度/メモリは未実測。11-11 planは目標設計であり性能保証ではない。
- OS-level sandbox、HyAI cryptographic MCP、native model tool selection、multimodal semantic understanding/generationは未完成。

## 8. Effective Neuron P0 implementation status (2026-11-13)

- Implemented the CPU reference runtime in `src/foundations/compute/effective_neuron_runtime.py`, benchmark in `src/foundations/compute/effective_neuron_benchmark.py`, CLI benchmark harness in `scripts/benchmark_effective_neurons.py`, and 14 targeted unit tests. `src/foundations/compute/__init__.py` exports the public reference API.
- SoA/CSR storage, active-frontier event propagation, dense reference scan, configurable density-based auto selection, bounded resume, suppression and state counters are implemented.
- Interleaved synthetic benchmark report is `reports/effective_neuron_cpu_baseline_20261113.json`. State reset is measured separately. All scheduler outputs matched the dense reference for the recorded workloads. Event mode avoids full-state scans; dense mode uses explicit full scans.
- At approximately 0.1% input density, event median execution was about 2.00 ms vs dense 2.18 ms; at approximately 1%, 8.64 ms vs 9.49 ms. At 10–40% the sample did not establish a stable crossover. These are single-device synthetic CPU-reference results, not DC-M model inference measurements.
- Per-process CPU time and CPU-core-equivalent load are available. `/proc/stat` aggregate system utilization was unavailable in this environment (`None`); do not infer it. GPU/NPU were not dispatched.
- Fresh target probe: 8 logical CPUs; Vulkan sees `llvmpipe` (software CPU adapter), OpenCL has no platform, NNAPI exposes only `nnapi-reference` CPU with zero accelerators, and Termux cannot open `/dev/fastrpc-cdsp`; QNN HTP/System client libraries are not loadable. This describes the current Termux execution boundary, not absence of physical GPU/NPU silicon.
- This is a CPU graph-state prototype, not trainable effective-neuron cognition and not integrated with DC-M's GRU/model action path. Existing Vulkan/ResidentMemoryStore APIs only support float32 vector operations/buffers, not CSR state updates. Physical residency, NPU memory domains and accelerator parity remain future phases.

## 9. 今回の実施範囲

この文書は文書間の優先関係と実装境界を整理したもの。Native model、provider、runtime config、HTTP freeze、tool permissions、checkpoint、training dataには変更を加えていない。

Related:
- `docs/2026-11-11_gru-native-multimodal-rebuild-plan.md`
- `docs/2026-11-11_tinychargru_unified_multimodal_status.md`
- `docs/2026-11-09_memory-first-implementation-roadmap.md`
- `docs/TERMINAL_GOALS_memory-world-checklist-hyai.md`
- `docs/ACTIVE_PATH.md`

## 10. Effective Neuron system-level decision and state persistence (2026-11-13)

The research comparison, selected architecture, interaction between dynamic sparsity / SoA-CSR / locality / hardware placement / MoE, and staged implementation gates are now consolidated in `docs/2026-11-13_effective-neuron-system-plan.md`. The CPU reference runtime gained versioned `state_dict`/`load_state_dict` and atomic NPZ save/load snapshots. Restore validates the exact topology fingerprint, array schema, finite values, suppression map and pending frontier before mutating live state. This snapshot covers only the Effective Neuron runtime, not GRU weights, tokenizer, Workspace, or full agent state. Native GRU integration and device placement remain later phases.


## 11. Cross-track schedule consolidation and visual structured-learning implementation (2026-11-13)

Overall priorities, phase dependencies, adopted replacements and completion gates are consolidated in `docs/2026-11-13_master-implementation-plan.md`. The 2026-11-05 priority document is retained as intent/history; the memory-first roadmap and Effective Neuron plan are sub-track documents, not competing global schedules.

The Native visual path now includes SceneGraph schema v2 (LAYER/PALETTE/CONTOUR/REGION), deterministic SVG rendering, legacy v1 loading, seeded exact-label scene generation, atomic JSONL output/fingerprint, RGB rasterization, compact structured target encoding, `TinyCharGRU.forward_image_tokens`, and a visual batch training step. All visual patches enter the existing single GRU and are decoded by the shared text output head. Unit smoke tests verify deterministic generation/rendering and gradient updates to the shared GRU/output head. Multi-epoch training, held-out evaluation and image→structure→render cycle consistency remain unverified.

No second recurrent model, external vision encoder, or checkpoint promotion was introduced.


## 12. Task lifecycle single ownership migration (2026-11-13)

The previously identified duplicate lifecycle in `MemoryReasoningCore` has been removed. The core no longer calls `MemoryWorkbench.create_task`, `complete_stage`, `skip_stage`, or `update_checklist_item`; it creates and transitions the inference workflow only through `TaskTree`. `MemoryWorkbench` remains the owner of FACT/INTENT/HYPOTHETICAL placements, source/evidence links and pending non-executable model proposals.

`MemoryWorkbench.model_context(workflow_state=...)` receives the current TaskTree context as input and emits only a compact read-only projection (`root_id`, revision, node count, pending count) plus completion drive derived from those nodes. The full TaskTree node list is emitted once by `MemoryReasoningCore.model_context`. This avoids both duplicate persisted state and duplicate prompt payload. The generic Workbench task API remains for unrelated/legacy consumers, but the inference core no longer uses it.

Compatibility: `workbench_task_id` remains temporarily as an alias to the TaskTree root ID because the external memory runtime and callers previously consumed that field. `workflow_id` is now the preferred name. The Qwen memory runtime's malformed-metadata fallback checks the TaskTree decomposition node instead of reading a Workbench stage. Regression tests cover lifecycle transitions, proposal storage, drive projection, persistence and the external Qwen runtime.


## 13. Typed action proposal contract (2026-11-13)

`SafeAgentActionGateway` now exposes `proposal_schema()` (strict JSON Schema 2020-12), `validate_proposal()` and `execute_proposal()`. The schema fixes exact top-level fields, proposal ID, allow-listed action enum, action-specific argument constraints, bounded justification and evidence. The audit includes `proposal_id` so a future model output can be correlated with the host decision. The existing feature-freeze gate remains unchanged and defaults frozen. This does not connect an Action Decoder to TinyCharGRU, enable model-owned tool selection, or authorize arbitrary shell/network/file operations.


## 14. Verified execution trace substrate (2026-11-13)

`VerifiedToolTraceStore` now persists append-only JSONL records containing request, validated `SafeAgentActionGateway` proposal, host decision/result, explicit verification/verifier/evidence and optional resource metrics. PASS is accepted only for an accepted and executed action with evidence. `iter_training_samples()` and atomic `export_training_jsonl()` include only accepted+executed+PASS records; rejected and unverified records remain out of training. Corrupt/incomplete lines fail with a line-numbered error. This is a reusable trace substrate, not a live integration: no Native Action Decoder/tool loop is connected and no real execution traces have been collected.


## 15. Final validation and rollback evidence (2026-11-13)

- `ruff check` passed for every source/test file modified in this consolidation.
- `python -m compileall -q src tests` passed.
- `python -m unittest discover -s tests -q`: **1,084 passed, 7 skipped**, exit code 0.
- A repository-wide `ruff check src tests` still reports 90 findings in files outside the modified-file set; those unrelated files were not mass-edited.
- Termux emitted an inaccessible `/vendor/lib64/libSNPE.so` linker warning and a multiprocessing `fork()` deprecation warning. Tests still passed. This is not evidence of an operational NPU backend.
- No model checkpoint was saved/promoted and no autonomous tool execution was enabled.
- The pre-change source/docs/tests snapshot is `backups/20261113-pre-schedule-consolidation/project-source-before.tar.gz` (SHA-256: `1ec812d85a2281d94cb131994f7cdf4a552263ce9aa9d4e2f0341e79b79529e1`). The repository had no Git metadata, so this archive is the rollback baseline for this work.

## 16. P0–P2 action contract, language curriculum, Virtual Linux policy and demo-learning schedule (2026-11-13)

### P0 — Explicit model proposal and logical command boundary

- Added src/ai/native/action_decoder.py and connected it to NativeProviderSession through the explicit propose_action request. The decoder checks whether the active tokenizer represents the JSON protocol; both current checkpoints were measured at vocab26 and lack required JSON punctuation, so the decoder currently fails closed before inference.
- A valid proposal is schema-validated through SafeAgentActionGateway and appended to VerifiedToolTraceStore as pending, executed=false, UNVERIFIED. This route does not autonomously invoke itself from normal chat, approve the proposal, execute it, or create a PASS training example.
- Added src/foundations/execution/virtual_linux.py and configs/virtual_linux_policy.json. The provider now exposes virtual_linux_plan and virtual_linux_policy for policy decisions and allowlist/denylist switching. Default policy is allowlist; denylist mode still requires a known command and retains immutable hard-deny entries.
- Command classification rejects shell control characters/operators, command substitution, direct shell interpreters, history commands, privilege escalation, network clients, destructive commands, absolute/home paths, parent traversal and sensitive host paths. policy_allowed=true is only a future runner eligibility decision; execution_allowed=false remains invariant.
- Added an input-language registry for C/C++/Rust/Shell/Python/Java/JavaScript/TypeScript/WebGPU-WGSL/mcaddon. The registry is not a claim that all languages are already learned or executable. First external access remains read-only search.

### Isolation decision and runtime evidence

- The local environment is Android 16 under PRoot. bwrap and nsjail were not detected in the invoked execution layer. A Landlock ABI probe alone did not prove confinement; a PRoot-backed filesystem test still read a file outside the proposed workspace. Thus PRoot and the logical workspace cannot be called a security boundary.
- We deliberately did not add arbitrary process execution. The policy object itself rejects any attempt to set execution_enabled=true or claim os_sandbox_status=verified.
- Future candidate comparison: Android isolatedProcess Service provides a separate low-privilege app process/broker boundary; bubblewrap constructs an explicit mount-namespace filesystem view; nsjail combines namespaces, seccomp-BPF and resource controls; Landlock is an additional filesystem/network rights restriction and does not replace process/resource isolation. Candidate documentation: Android Service manifest (android:isolatedProcess), https://developer.android.com/guide/topics/manifest/service-element#isolated ; bubblewrap, https://github.com/containers/bubblewrap ; nsjail, https://github.com/google/nsjail ; Linux Landlock, https://docs.kernel.org/userspace-api/landlock.html . Availability, privilege and kernel support must be tested in the actual deployment environment before selection.
- The execution gate requires both major-task-family blind code accuracy at or above 90% and demonstrated OS-level filesystem/process/network/resource isolation. Neither condition substitutes for the other.

### P1 — Code language curriculum

- Added src/ai/native/language_curriculum.py. Stage A mixes Python, Java and Rust from the beginning and includes UTF-8 byte proportions in train-visible targets.
- Superseded by the 2026-11-13 Stage A–D curriculum correction below: Stage B now rotates unknown labels across Python / Java / Rust / C while keeping C++ always unknown. The earlier single hidden-C++-only Stage B is historical and no longer authoritative.
- The SFT writer atomically emits train/valid/test datasets and separate evaluation sidecars. No external Exercism source content has yet been copied into the repository or dataset. Exercism is only the initial candidate index; track repositories have distinct license terms, so each actual source file and exercise must be checked independently for license/provenance before ingestion.
- No model training has started and no 90% generalization result is claimed. Both current action-decoder checkpoints were directly inspected: vocab size 26 and missing JSON protocol punctuation; current proposal generation is therefore unavailable until a tokenizer/output-head migration and retraining are validated.

### P2 — Visual evaluation contract

- src/ai/native/visual_training.py now includes a no-gradient evaluate_visual_batch() that excludes PAD tokens from token accuracy, computes per-sample exact sequence accuracy, and restores the model's initial train/eval mode.
- This evaluator uses the existing single GRU / shared text output head. It adds no second recurrent model and does not promote a checkpoint.
- Visual learning remains at the synthetic micro-smoke level (12 train / 4 validation, 3 epochs; validation loss 5.5602 to 4.7147). Meaningful-scale training, held-out seed/shape generalization and image-to-structure-to-render cycle consistency remain open.

### Schedule migration

- The master plan now inserts P4 after Effective Neuron integration (P3): natural-language understanding/utterance/semantic decomposition, web evidence truth/suspicion generalization, and demonstration-based process snapshot learning.
- Demo records are restricted to observable goal/action/observation/result/evidence/state deltas, not hidden chain-of-thought. First-snapshot self-proposal, host-side approval, event-driven capture, deduplication, stability-based retention/consolidation and reward decay with redundancy/storage penalties are planned but not yet implemented.
- Former P4 Dynamic Activation/MoE becomes P5; former P5 Placement/Backend/OS Isolation becomes P6; former P6 Integrated Evaluation becomes P7.
- Detailed schedule: docs/2026-11-13_master-implementation-plan.md and docs/2026-11-13_language-virtual-linux-demo-learning-plan.md.

### Current focused validation

- python -m unittest tests.test_virtual_linux_policy tests.test_virtual_linux_provider tests.test_native_action_decoder tests.test_native_action_provider tests.test_native_provider_budget tests.test_language_curriculum tests.test_native_visual_training -q: 37 tests passed.
- Full-suite, compileall and Ruff validation for the current revision remain pending.


## 17. Stage A–D generalization curriculum, P5 completion gate and P6 research preparation (2026-11-13)

### Stage A–D implementation

- Reworked src/ai/native/language_curriculum.py and its tests.
- Stage A: Python / Java / Rust mixed from the start; completion targets per-fragment language labels and UTF-8 byte proportions.
- Stage B: Python / Java / Rust / C / C++ mixed. C++ is always unknown; a second language among Python / Java / Rust / C is rotated to unknown by mask round. The mask order is Python → Java → Rust → C → repeat. The true labels, round and masked language stay in the evaluation sidecar, not the SFT row.
- A–C prompts include language_label metadata; Stage B replaces C++ and one rotating language with unknown. Stage B evaluation checks each masked fold for both task correctness and correct unknown-label prediction, plus C++ unknown-label accuracy and per-language task/label accuracy. A–C label accuracy measures metadata preservation/unknown handling; Stage D is the first true code-only language identification stage. A model that solves a task but reveals the hidden language label does not pass the masked-label gate.
- Stage C: C++ label is exposed only after Stage B. Hard-task promotion requires each of the five languages to reach at least 95% task correctness and language-label accuracy, at least 100 examples per language, across three consecutive independent holdout windows. The hard-record builder validates the measured report (not a caller-set boolean) and writes the report only to the evaluation sidecar.
- Stage D: seven languages (Python / Java / Rust / C / C++ / JavaScript / TypeScript), no language names or mask hints in the input prompt, and two task families: language_prediction and hard_code_challenge. Both require hard difficulty; the latter combines language identification/byte proportions with solving the difficult task.
- Stage A/B/D use at least 90% per-language task and label correctness, at least 100 examples per language, and two independent holdout windows. Stage boundaries rely on held-out generalization rather than training repetition.
- A–C prompts include language_label metadata; Stage B replaces C++ and one rotating language with unknown, while Stage D removes all language tags and measures true code-only identification. A–C label accuracy therefore measures metadata/unknown handling, not blind language inference. The 22 focused tests pass, including Stage-C hard-record promotion-evidence validation. External exercises have not yet been ingested, model training has not started, and no measured generalization or stage promotion is claimed.

### P5 completion before P6

- Added a mandatory DC-M v1.0 whole-project completion gate after full P3/P4/P5 implementation and before P6.
- The gate covers Active Path ownership, separation of experimental paths, only necessary structure cleanup, model/tokenizer/dataset/tool/memory/workflow lineage, restore/rollback, Dense/Effective Neuron/MoE baselines, full regression and reproducible benchmark evidence.
- DC-M v1.0 at this checkpoint means the pre-P6 functional/research baseline. It does not claim GPU/NPU placement, physical memory migration, or OS-enforced sandbox completion. P6 must not begin before this gate is completed.

### P6 learning-method review

- Added docs/2026-11-13_p6-learning-method-review.md.
- Research indicates there is no universal best curriculum ordering. A small-code-LM study supports potential benefits of hybrid curricula especially on medium/hard execution tasks, while wider LLM curriculum evidence varies with the task and difficulty measure. These studies do not prove that the current DC-M schedule is superior.
- Candidate comparisons include raw-code next-token warmup, CodeT5-style span/identifier objectives, hybrid/adaptive difficulty, prior-language replay, unit-test execution feedback/RL, language-ID auxiliary objectives, and tokenizer variants.
- The current method remains the baseline, not a proven winner. P3–P5 work and the P6 research dossier proceed in parallel; after the P5 completion gate, controlled equal-budget ablations determine which alternatives merit replacement.


## 18. P3–P5 deterministic implementation slices (2026-11-13)

### P3 Native state bridge

- Added `NativeMemoryStateBridge`: recurrent GRU state and Effective Neuron graph state have separate owners and schemas. Cached generation can report the live GRU hidden state through a callback; provider CPU inference attaches the bridge where the GRU-only path is supported.
- Read is non-mutating. activate/suppress/unsuppress/connect/reweight require a host-issued, one-use approval token and exact proposal fingerprint; approval and execution both check topology/state versions and a neuron budget. Runtime snapshot supports rollback.
- The bridge snapshot is not a full model checkpoint. `NativeCheckpointManifest` tracks ten artifact classes and their SHA-256 hashes, and specifies restoration order; the full-state flag requires every artifact. Current project does not yet provide every snapshot/artifact or an integrated restore coordinator.

### P4 semantic/evidence/demo primitives

- `semantic_evidence.py` creates structured semantic frames and evaluates evidence by explicit relation and independent source group. `demo_snapshots.py` accepts only host-executed, evidence-backed PASS traces, captures observable process data, deduplicates, scores utility, and validates three independent retention windows before consolidation.
- No web corpus was imported, no natural-language SFT was run, and no model competence is inferred from these deterministic validators.

### P5 dynamic topology/ablation primitives

- `effective_neuron_learning.py` provides per-channel threshold calibration with quality guard, per-source top-K edge prune/grow candidate generation, and a strict four-variant ablation report contract with shared dataset/seed/update budget.
- The learner is not a gradient-based RigL implementation and is not yet integrated into training. No model-level quality/performance/energy/thermal ablation has been performed.

### Current validation and boundary

Final validation for this slice: 1,165 unit tests passed, 7 skipped; `python -m compileall -q src tests` passed; `git diff --check` passed; Ruff passed on all changed Python files. A repository-wide `ruff check src tests` still reports 87 findings in other existing files; those were not mass-reformatted as part of this phase work. These implementation slices do not meet P3/P4/P5 research completion gates. P6 remains unstarted until trained holdout evidence and real P5 ablation results exist and the DC-M v1.0 whole-project gate is passed.

## 19. P3 restore orchestration follow-up (2026-11-13)

- `NativeCheckpointRestoreCoordinator` now preflights hash-verified manifest contents, expected revision/architecture, and exact callback coverage before changing live state.
- It snapshots all target components before loading and restores attempted components in reverse order after a loader exception. The failing component is included because a loader may mutate before raising.
- The coordinator is intentionally codec-agnostic. Actual TinyCharGRU/tokenizer/optimizer/Workbench/TaskTree/Effective-Neuron/config/dataset/trace adapters and a real restart round-trip remain necessary before claiming full P3 restore completion.
- `tests.test_checkpoint_manifest`: 8 passed; changed-file Ruff, compileall, and `git diff --check` passed.

### P3 bridge snapshot persistence follow-up

- Added atomic `NativeMemoryStateBridge.save_snapshot()` / `load_snapshot()` using NPZ with pickle disabled on load. The runtime topology must be restored separately and match the embedded fingerprint before mutable state can be applied.
- GRU hidden and Effective Neuron state remain distinct fields/state owners; no model weights or tokenizer are embedded in this file.
- `tests.test_effective_neuron_bridge`: 13 passed; changed-file Ruff and compileall pass.

## 20. P4 semantic dataset export follow-up (2026-11-13)

- Extended semantic SFT record creation with optional complete provenance/lineage fields; incomplete provenance is rejected.
- Added `write_semantic_splits()` with problem/template split leakage checks, target-frame/completion consistency, source/license/hash validation, SFT-compatible output and evaluator-only target sidecars.
- This is dataset infrastructure, not a real training corpus or model-performance evidence. `tests.test_p4_semantic_learning`: 13 passed; changed-file Ruff/compileall pass.

### P5 scheduler CPU smoke follow-up

- Added a reproducible raw benchmark report for a 256-neuron/507-edge graph, event/dense/auto, 2 warmups and 7 interleaved repeats. All output states matched Dense parity.
- One host run: p50 event 4.492 ms, dense 6.976 ms, auto 6.608 ms; mean neuron scans 41, 6,656, 41. No energy/thermal or GPU/NPU metrics were collected, and no architecture winner or universal threshold is inferred.
- Report: `reports/experiments/p5_effective_neuron_scheduler_smoke_20261113.json`. P5's four-variant model ablation remains open.

### P2 expanded visual training evidence

- A 20-epoch shared-GRU run on 32 synthetic scenes and 8 independent-seed validation scenes completed in 13.033 s. Train loss 5.401→3.115; validation token accuracy 16.49%, exact sequence 0/8; train exact sequence 0/32.
- This exposes the current quality gap: the visual training path executes and improves loss but does not yet decode complete scene structures. Report: `reports/experiments/p2_visual_shared_gru_smoke_20261113.json`.

## 23. P1 Stage-A code data and tokenizer migration follow-up

- Added a deterministic repo-disjoint code corpus builder for Python/Java/Rust. Eight GitHub-CC0 shards (592,590 source rows scanned) yielded 200 train + 100 valid + 100 test rows per language. Valid/test repository sets are disjoint from train and each other. The split manifest records shard SHA-256 hashes and selected repository counts.
- Dataset license status is a publisher claim (CC0 or Unlicense); per-repository LICENSE files were not individually checked. Do not present this as independently verified legal provenance.
- Added CharTokenizer→ByteTokenizer transfer: specials and one-byte ASCII rows copy; multibyte characters are explicitly left unmapped. Existing checkpoint smoke: 15 rows reused, 245 target rows new, 11 multibyte tokens reported.
- Training attempt on device was terminated after thermal sensors reached ~49–50 °C; no checkpoint was written. The active checkpoint was not changed. Full SFT and Stage-A 90%/100-sample/two-window gates remain open.

### P1 Stage-A reduced training smoke follow-up

- A balanced 30/15 subset (10/5 per language) completed one SFT epoch with ByteTokenizer and migrated initialization. Train loss 13.2993→10.9008; validation loss 13.5813→8.7119; exact matches 0/15; no elite checkpoint was selected.
- Candidate checkpoint is isolated; active checkpoint and persistent freeze policy were not changed. This is only a pipeline smoke and cannot satisfy the 100-sample/language independent holdout gates. See `reports/experiments/p1_stage_a_training_smoke_20261113.json`.

### P1 tokenizer comparison follow-up

- Extended CharTokenizer and ByteTokenizer were compared on the same 30/15 Stage-A subset, one epoch and batch 4. Both reduced loss but both scored exact 0/15. CharTokenizer preserved 26 old rows and added 113; ByteTokenizer reused 15 and added 245.
- No promotion and no tokenizer winner. The active checkpoint remains unchanged; report updated at `reports/experiments/p1_stage_a_training_smoke_20261113.json`.
