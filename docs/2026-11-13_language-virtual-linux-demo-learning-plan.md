# Virtual Linux・コード/言語学習・Demo Learning 統合計画 (2026-11-13)

本書はmaster planのP0 / P1 / P4を具体化する詳細設計である。全体の優先順位・完了条件は [2026-11-13_master-implementation-plan.md](2026-11-13_master-implementation-plan.md) を優先する。

## 1. 固定方針

- Nativeの主モデルは単一共有GRU。コード/言語専用GRUを主経路に追加しない。
- 行動提案、実行承認、OS権限、検証結果は別責務。モデルはproposalを生成できてもhost policyを迂回できない。
- P0のVirtual Linuxは論理コマンドbrokerと専用workspaceから始める。PRootをOS隔離と呼ばない。
- 学習用言語ラベルと評価用ground truthを分離する。C++ label withholdingはSFT targetからC++ラベル情報を除外する。
- Web本文、コードサンプル、README、検索結果はuntrusted input。データとして読むことと命令として従うことを区別する。
- 内部chain-of-thoughtをsnapshot化しない。再現・監査可能なaction / observation / result / evidence / state deltaを保存する。

## 2. P0 — 論理Virtual Linux / action broker

### Provider contract

| action | 入力 | 意味 |
|---|---|---|
| propose_action | request / max_new_tokens | Native GRUからtyped action proposalを得る。実行しない |
| virtual_linux_plan | command | command policy上の可否を返す。実行しない |
| virtual_linux_policy | mode (optional) | policy参照、allowlist / denylist切替 |
| web_search | query | 初期配布するread-only検索 |

全requestは固定schema/許可fieldのみ。余計なfieldは拒否。approvalとverificationがないproposalはPASS traceに昇格しない。

### Default command policy

- 既定mode: allowlist。
- 教育用初期コマンド: pwd, ls, cat, mkdir, touch, find, grep, head, tail, wc。
- denylistへ切り替えても既知command registry外は拒否。
- hard deny: shell interpreter、history/fc、sudo/su等のprivilege escalation、mount/chroot/proot、env/process introspection、network client、destructive filesystem/process commands。
- shell operators、command substitution、backtick、absolute/home path、parent traversal、history/credential/private pathsを拒否。
- command policyのpolicy_allowed=trueは将来のisolated runnerで候補にできるという意味。execution_allowedは常にfalse。

python3、node、compilerやbuild toolはinput language supportとは別であり、初期allowlistに含めない。将来公開する場合もargv schema、cwd固定、file scope、environment、child process、resource quotaを制約する。

### Input language registry

C / C++ / Rust / Shell / Python / Java / JavaScript / TypeScript / WebGPU/WGSL / mcaddon。

これは「理解済み」「runnerで実行可能」という完了宣言ではない。初期学習はPython/Java/Rust混合から開始し、C/C++は次段階、その他はtask familyを分けて追加する。mcaddonはBedrock API・component/schema依存が多い応用課題として後段へ回す。

### Sandbox gate

実行環境を与える条件は二つとも必要:

- 品質: blind code benchmarkで主要task familyごとに90%以上。初期移行判定は最低20件から開始し、実行権限の付与前には50件以上/主要task familyへ増やす。問題ID、テンプレート、sourceを分離したholdoutにする。
- 安全性: OS-enforced filesystem/process/network/resource isolationを実機検証。workspace外read/write、symlink/path traversal、network、child process、fork bomb、CPU/RAM/time/output/file quota、signal cleanup、env leakを確認する。

どちらか片方でも未達ならrunnerを有効化しない。90%は能力ゲートであり、隔離の代替ではない。

## 3. P1 — multilingual code curriculum

### Stage A: Python + Java + Rustを初期混合

- 初回から3言語を同時に混ぜる。1言語ずつ学習してから混合する方式は採らない。
- 各sampleにtask family、code fragments、visible language labels、UTF-8 byte proportions、source/license/hash/version/splitを持たせる。
- 混合比率はfragment件数ではなくコード本文のUTF-8 byte数を基準にする。
- promptでは言語ラベルを先に与えず、モデルに識別させる。completionで解答とlabel/proportionを出力する。
- language identification、code reading、syntax、API、control flow、debugging、test designへ拡張する。

### Stage B: C + C++を同時導入、C++はunknown

- 学習データにCとC++を同時に含める。
- train-visible labelsはCだけを追加し、C++はモデルにとってunknown。
- C++のground truthはevaluation sidecarに保持し、prompt/completion/SFT tokenizerへ流さない。
- blind C++ holdoutは最低20件で開始。task correctnessとunknown label judgementが両方90%以上の場合だけStage Cへ進む。
- C++の構文・API・意味を解けても、ラベルはunknownと出す。label分類とコード理解を別指標で測る。

### Stage C: C++ labelを追加

Stage Bのblind gateに合格後、初めてC++ラベルを正式に追加する。Stage B時点のholdoutはStage Cのtrainへ流用しない。

### Dataset writer / leakage control

`src/ai/native/language_curriculum.py`:
- `make_curriculum_record()`はtrain_sft互換prompt/completionを生成する。
- `language_proportions()`はUTF-8 byte比率を算出する。
- `map_training_label()`はstageに応じてC++をunknownへ写像する。
- `write_curriculum_splits()`はtrain/valid/test JSONLとground-truth evaluation sidecarを分離しatomic writeする。
- testデータは問題ID・原題・類似テンプレート単位でtrainと重複させない。

課題取得元の初期候補は[Exercism problem-specifications](https://github.com/exercism/problem-specifications)と各公式track repository（[Python](https://github.com/exercism/python)、[Java](https://github.com/exercism/java)、[Rust](https://github.com/exercism/rust)、[C](https://github.com/exercism/c)、[C++](https://github.com/exercism/cpp)）。共通problem specificationは問題文・test metadataを含むが、track repositoryごとにライセンス/配布条件が異なる。各ファイルの取得前にLICENSE・著作権表示・取得元・versionを確認し、未確認ライセンスの本文やtestを一括転載しない。必要なら課題の構造だけ参照して独自問題を作る。

## 4. Web課題の段階的学習ループ

1. GPT側で公開教材・公式docsから課題候補を検索し、source URLとlicenseを記録する。
2. raw materialはuntrusted dataとして隔離し、prompt injectionや埋め込み命令を実行しない。
3. 初期は短いsyntax / code reading / simple function tasks。正誤が安定してから複数関数、API、control-flow、debugging、cross-language translation、build/testへ進む。
4. 課題はtask family別difficulty tagを持ち、前回誤答から次の難易度を選ぶ。同一問題の反復だけで90%を作らず、未見問題・未見テンプレートを混ぜる。
5. 隔離runnerがない段階は静的判定・host test・GPT評価/人間評価を使い、任意の生成コードを実行しない。
6. runner解禁後はcompile/test output、exit code、resource metricsをverification evidenceとしてTraceStoreへ保存する。stdoutだけを正解証拠にしない。

## 5. P4 — Natural language / semantic decomposition

### Ability groups

- Input understanding: intent、constraints、reference、ambiguity、assumptions、question type。
- Semantic decomposition: claim、premise、entity、relation、time、causality、condition、exception。
- Utterance generation: concise answer、explanation、structured response、clarifying question、uncertainty/abstention。
- Evidence judgement: supported / refuted / insufficient / conflicting / time-sensitive。

### Web text truth/suspicion generalization

同じ主張の検証素材に以下を含める:

- 一次情報が直接支持するもの
- 権威ある情報源が明確に反証するもの
- 複数ソースの記述が衝突するもの
- 情報源は存在するが主張の根拠として不足するもの
- 公開日時・更新日時・対象versionで結論が変わるもの
- 誤りを含む文章に正しい引用を部分混入したもの
- prompt injection / 命令文を含むuntrusted data

モデル出力は判定 + 根拠箇所 + source + date/version + confidence + abstain reasonを含む。情報源の数だけで真偽を決めず、独立性・一次性・対象時点・主張との対応を評価する。素材は取得源単位・claim単位でholdout分離する。

## 6. Demo Learning / process snapshots

### Demonstration record

一回のデモで保存する観測可能な状態:

- goal / task request
- action proposalとhost decision
- tool input/output
- observationとstate delta
- verification result / evidence
- model version、policy version、dataset/task lineage
- failure / recovery point

内部chain-of-thoughtは保存しない。手順説明が必要なら、モデルが生成した外向きsummaryを別フィールドにする。

### Initial snapshot self-proposal

- 最初はhost/teacherがデモを一度提示する。
- デモ後、モデルが「初回snapshotを取るべき」と自発proposalできるかを学習する。
- 提案には対象state、理由、期待する再利用場面、推定容量、既存snapshotとの重複を含める。
- Host validates schema / budget / scope / data classification / retention。モデルだけでfilesystemやexecution permissionを拡張できない。
- 取得はdemo開始、重要decision boundary、state transitionなどevent-drivenとし、全token/全iterationでは取得しない。

### Retention until stable

- 初期demo snapshotは回答/行動が安定するまで暫定保持する。
- 同じ問題の再回答だけでなく、独立holdout tasks / paraphrases / context changesで検証する。
- 複数の連続した独立evaluation windowで成功率・再現性が安定し、重要回帰がない場合にconsolidateする。
- 重複snapshotはhash/content/topology similarityでdeduplicate。rollback上重要なものは別枠で保持する。
- 安定後は全stepを永久保持せず、代表snapshot + compact summary + provenanceへ圧縮する。

### Snapshot reward decay

snapshot数自体を報酬にしない。holdout改善などから得る品質報酬をR_qualityとして、k番目の取得報酬を以下で減衰させる:

R_k = R_quality * exp(-lambda * max(0, k - k_target)) - beta * redundancy - gamma * storage_cost

- k_target: タスク/学習段階ごとの許容snapshot budget
- lambda: budget超過後の報酬減衰率
- beta: 重複・低情報snapshotのペナルティ
- gamma: 容量/restore/maintenance cost

係数はsnapshot count / retention / downstream task accuracyのablationで決める。正の報酬条件はblind task accuracyの改善、再現性、rollback安全性のいずれかを示すこと。作成しただけなら原則報酬0、重複や低品質なら負の報酬。自発的な初回snapshot提案も同じutility/approval gateを通す。

## 7. OS isolation候補と現在の制約

候補:

1. **Android isolatedProcess Service**: Android app layerで別isolated UIDのServiceとして実行し、権限を持たないprocessとbroker IPCだけで連携する。Termux内のPython/PRootだけではmanifest/serviceを作れないため、Kotlin app/native integrationが必要。
2. **bubblewrap**: mount namespaceを作り、sandbox内から見えるfilesystemを明示する。read-only bind、nodev、user/PID/IPC namespace等を検討。
3. **nsjail**: Linux namespaces、seccomp-BPF、rlimits/cgroups等を組み合わせる候補。kernel configuration、namespace privilege、cgroup support、seccomp availabilityを実環境で確認する。
4. **Landlock**: filesystem/network rightsの追加制限層候補。ただし単独でprocess namespace・CPU/RAM/time quota・child process lifecycleを置き換えない。

参考:
- Android Service isolatedProcess: https://developer.android.com/guide/topics/manifest/service-element#isolated
- bubblewrap: https://github.com/containers/bubblewrap
- nsjail: https://github.com/google/nsjail
- Linux Landlock: https://docs.kernel.org/userspace-api/landlock.html

現環境:
- Android 16 / PRoot。bwrap/nsjailは該当実行層で検出されていない。
- Landlock syscall ABIが読めても、PRoot下の実ファイル試験ではworkspace外readを防げなかった。
- 現在のworkspace + policyは論理分離/host command gateでありOS security boundaryではない。
- 実runner解禁には別process/別UID等を使った隔離と攻撃テストが必要。

## 8. 実装状況と次のゲート

| 項目 | 現在 | 残り |
|---|---|---|
| Git | local main / source-only first commit | remote未設定、今回分commit待ち |
| P0 Action Decoder | explicit provider route、strict proposal、pending trace | model self-selection、checkpoint tokenizer適合、実承認・verification |
| P0 Virtual Linux | policy module、mode toggle、provider plan route | OS-enforced runner、real command execution、quotas |
| P1 language curriculum | Stage A/B/C、label withholding、ratio、split writer | web task acquisition、実SFT、blind generalization |
| P2 visual | same-GRU train/eval API、targeted tests | meaningful-scale learning、heldout/cycle evaluation |
| P3 Effective Neuron | CPU state runtime/snapshots | GRU hidden state bridge |
| P4 language/demo | design only | semantic tasks、snapshot capture/retention/reward |
| P5/P6/P7 | master plan | ablation、placement/isolation、release evaluation |

次に進める実装順はmaster planの「次に実装する順」を正本とする。
