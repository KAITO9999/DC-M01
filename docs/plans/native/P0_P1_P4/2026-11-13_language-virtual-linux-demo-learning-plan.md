# Virtual Linux・コード/言語学習・Demo Learning 統合計画 (2026-11-13)

> **System-level amendment (2026-11-21):** TinyCharGRU/single-GRU is the current Native implementation baseline for this track, not a permanent DC-M architecture constraint. Keep this plan's P0/P1/P4 command, training and verification details; align system goals with the unified Spatial World, cost-aware curriculum and Host-bounded learned placement in the master plan and `docs/2026-11-21_dynamic-memory-system-architecture-amendment.md`.
本書はmaster planのP0 / P1 / P4を具体化する詳細設計である。全体の優先順位・完了条件は [2026-11-13_master-implementation-plan.md](2026-11-13_master-implementation-plan.md) を優先する。

## 1. 固定方針

- 現在のNative基準実装は共有GRUのTinyCharGRU。コード/言語専用GRUを別の常駐モデルとして追加することを既定にせず、他のmodel topologyは同一quality/cost/integration条件で比較する。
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

- 初回から3言語を同時に混ぜる。1言語ずつ習得してから混合する方式は採らない。
- 各sampleにtask family、code fragments、language targets、UTF-8 byte proportions、source/license/hash/version/splitを持たせる。
- 混合比率はfragment件数ではなくコード本文のUTF-8 byte数を基準にする。
- A〜Cのpromptには各fragmentのlanguage_label metadataを入力として含める。completionで課題解答・提示ラベルの保持・byte proportionを出力する。
- language identification、code reading、syntax、API use、control flow、debugging、test designへ拡張する。
- Stage Aのlanguage_labelは入力metadataとして与えるため、label accuracyは提示ラベルを保持する能力の指標であり、コードのみから識別する能力とは区別する。昇格gate: Python / Java / Rustの各言語について、独立holdoutでtask correctnessと言語label accuracyの両方90%以上、各100件以上、problem/templateが独立したwindowを2回連続で通過する。

### Stage B: Python + Java + Rust + C + C++と回転式unknown

- 5言語を同時に混ぜる。
- C++は全mask roundで常にunknown。C++の真の言語名はSFT prompt/completion/visible metadataに入れず、evaluation sidecarに保存する。A〜Cではfragment headerにlanguage_labelを明示し、masked fragmentだけunknownを見せる。
- 追加でPython / Java / Rust / Cのうち**各mask roundで1言語を交代でunknownにする**。mask orderはPython → Java → Rust → C → repeat。隠されない3言語は通常の言語labelを出す。
- Mask roundはdataset builderがsample単位で指定する。Stage Bの1レコード内に複数言語fragmentがある場合、指定された言語の全fragmentをunknownにする。C++も常にunknownにする。
- 評価sidecarにground-truth languages、mask round、masked languageを保持する。これらはSFT training JSONLへ含めない。
- 1つのmask roundだけに過学習しないよう、全4 roundをtrain/valid/testそれぞれで分散させる。
- 昇格gate: 5言語それぞれでtask correctness / visible label correctnessが90%以上、各言語100件以上。加えて4種類のmask roundそれぞれで、隠された言語のtask correctnessと言語label unknown accuracyが90%以上・100件以上。C++についてもunknown label accuracy 90%以上・100件以上。すべての条件を2つの独立holdout windowで連続通過した場合のみStage Cへ進む。これにより「unknownラベルを正しく保持しながら、コード課題を解く」ことを測る。

### Stage C: C++ labelを追加してから継続的な高正答を確認

- Stage Bのblind gateに合格後、初めてC++ラベルを正式に追加する。Python / Java / Rust / C / C++をvisibleにする。
- Stage Cでは通常課題を継続し、5言語のtask correctnessと言語label accuracyが**各95%以上**、各100件以上の独立holdout windowを**3回連続**で通過した場合のみ、hard challengeの比率を本格的に上げる。hard教材の生成関数はこの評価レポートを検証し、単なるstage_c_hard_gate_passed=Trueの自己申告では通過できない。
- 難関化の対象には未見API、複数モジュール、異なるアルゴリズム、境界値、複数概念の組合せ、debugging/refactoring/test designなどを含める。
- 学習済みの同一問題・同一templateの再回答は汎化の根拠にしない。window内の問題ID・template/source familyを独立させる。
- 1回でも95%を割ったwindowがあればhard promotionを保留し、通常課題での評価を続ける。

### Stage D: 全入力ラベルを除去し、JavaScript / TypeScriptを追加

- 対象言語はPython / Java / Rust / C / C++ / JavaScript / TypeScriptの7言語。
- promptとfragment metadataから言語名・mask hintをすべて除去する。A〜Cまでのlanguage_label metadataもStage Dでは渡さず、モデルがコードだけから推測するblind language identification段階とする。
- Stage Dでは二つのtask familyを並行する:
  1. language_prediction: コード片ごとの言語種類とUTF-8 byte proportionを当てる独立問題。
  2. hard_code_challenge: 言語ラベルのない複数fragmentを識別し、割合を推定したうえで難関課題を解く複合問題。
- 全sampleをhard difficultyとする。language_predictionだけに答えてhard coding taskを省略することは認めず、両方を別々に採点する。
- 昇格/完了gate: 7言語ごとのtask correctnessと言語label accuracyを別々に報告し、各言語100件以上の独立holdout windowを2回以上通過する。未知API・見慣れない記法・混在fragment・prompt wording変化も含める。

### 全Stage共通の評価規則

- Stage A/B/Dは各言語task correctness / language-label accuracyが90%以上、各言語100件以上、2つの独立holdout windowで確認する。Stage Cのhard promotionだけ95%・100件・3連続windowへ引き上げる。
- evaluate_stage_generalization()はStage A/B/Dのper-language accuracyとindependent-window gateを確認する。Stage Bではさらに4つのrotating-mask foldのtask accuracy / unknown-label accuracy、およびC++ unknown accuracyを別々に判定する。
- evaluate_stage_c_stability()は5言語それぞれのtask correctnessとlanguage-label accuracyを3連続windowで確認する。Stage C hard record builderは95%/100件/3window/全言語passを満たした評価レポートだけを受け入れ、根拠レポートはSFT JSONLから除いてevaluation sidecarへ保存する。
- holdoutは問題ID・template family・source/repository単位で分ける。翻訳・言い換え・同一testの再包装をtrain/valid/testへ跨がせない。
- A〜Cのlabel accuracyは入力metadataの保持/unknown処理を測り、Stage Dのlanguage accuracyはコードだけからのblind identificationを測るため、別の指標として報告する。コード正答とlabel予測も別メトリクスにし、per-language accuracy、macro-F1、unknown accuracy、task correctness、confidence/calibration、誤り分類を記録する。
- UTF-8 byte proportionは初期基準。tokenizer移行後は実token数でも割合を記録し、byte比率・token比率の有用性を比較する。
- Web教材はlicense / usage policy / source hashを確認し、benchmarkの正解やhidden testをtrainへ混ぜない。

実装状況: src/ai/native/language_curriculum.pyにStage A〜D、Stage B rotating mask、C++常時unknown、Stage C 95%/3-window gate、Stage A/B/Dのindependent-window gate、Stage D language_prediction / hard_code_challenge、UTF-8 proportions、ground-truth sidecar、atomic split writerを追加済み。Stage A–D focused tests 22件。Stage C hard-record promotion evidenceの検証テストも含む。教材収集・実学習・汎化達成は未実施。

## 4. Web課題の段階的学習ループ

1. DC-M/Hostの取得経路で公開教材・公式docsから課題候補を検索し、source URL・license・terms・hashを記録する。GPTは一般研究の検索・query案・公開source map探索には残すが、DC-M training materialを目的とするsource検索・候補選択・filtering・validationは適用契約に明示許諾がある場合のみ条件付きとする。GPTの検索結果をtraining candidateへ直結させない。
2. raw materialはuntrusted dataとして隔離し、prompt injectionや埋め込み命令を実行しない。
3. 初期は短いsyntax / code reading / simple function tasks。正誤が安定してから複数関数、API、control-flow、debugging、cross-language translation、build/testへ進む。
4. 課題はtask family別difficulty tagを持ち、前回誤答から次の難易度を選ぶ。同一問題の反復だけで90%を作らず、未見問題・未見テンプレートを混ぜる。
5. 隔離runnerがない段階は静的判定・host test・決定的verifier・人間評価を使い、任意の生成コードを実行しない。GPTの採点・順位・評価結果を学習sample/trajectoryの選別やreward/labelへ転用しない。GPTは一般研究検索・設計相談・一般的なソフトウェア開発/実装デバッグの補助に残す。DC-M用training materialの選別用途は契約上の明示許諾がある場合のみ条件付きで扱う。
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
| P1 language curriculum | Stage A/B/C/D、Stage B rotating unknown、Stage C 95%/3-window、Stage D unlabeled JS/TS hard tasks、ratio、split writer | web task acquisition、実SFT、blind generalization |
| P2 visual | same-GRU train/eval API、targeted tests | meaningful-scale learning、heldout/cycle evaluation |
| P3 Effective Neuron | CPU state runtime/snapshots | GRU hidden state bridge |
| P4 language/demo | design only | semantic tasks、snapshot capture/retention/reward |
| P5 / v1.0 gate / P6 / P7 | master plan | dynamic activation/MoE、全体整理と最終検証、学習方法比較後のplacement/isolation、release evaluation |

次に進める実装順はmaster planの「次に実装する順」を正本とする。


## 9. P6進入前の学習方法比較

docs/2026-11-13_p6-learning-method-review.mdに、現行train_sft.pyの実装事実、small code LMに直接関係するcurriculum研究、CodeT5型identifier/span objective、unit-test feedback/RL、dataset dedup/replay、tokenizer variant等の比較をまとめる。

現時点で現行方式が既存方式より優れているとは結論していない。P3〜P5の本格実装と並行して候補を集め、P5後にDC-M v1.0 baselineを同一dataset・token budget・seedで評価し、改善が実測された場合だけ方式を置換する。大規模modelの論文結果を21K GRUへ直接外挿しない。

P5完了後には全Active Path / 実験経路 / model-state lineage / restore・rollback / full test・benchmarkを一度統合し、P6へ進む前のDC-M v1.0 baselineを固定する。P6はこのbaselineから始める。
