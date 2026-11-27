# 独立研究予定表：FlowAgent型 Continuous Tool-Path Planning

- 作成日: 2026-11-28
- 状態: **PLAN ONLY / candidate track**
- 対象: DC-M Native tool selection / multi-step planning
- 位置づけ: 外部ツールを使う長期タスクの計画・引数grounding・再計画を改善する独立track。Coconut/PEARL等の内部推論方式とは別の対象。
- 今回の範囲: 調査・予定化のみ。コード変更、dataset生成、tool実行、学習は未実施。

## 1. 研究の要点

FlowAgentは、長期tool-use taskで次の操作を選ぶためにcontinuous flow-matching plannerがstate-conditioned priorを提案し、LLMがstrict JSONの次tool callまたはstop decisionを出し、grounding層が現在のtool stateとfeedbackから実行可能な引数を補う構成を示す。

DC-Mに適用する場合、重要なのは「潜在vectorを直接toolへ渡す」ことではない。潜在計画は内部の候補priorに留め、実行境界では既存のtyped proposal、allowlist、host approval、verificationを維持する。

## 2. 現在のDC-M資産・不足

| DC-M資産 | 現在地・使い道 |
|---|---|
| **src/ai/native/action_decoder.py** | strict JSON proposal decoder。ただし明示的propose_action専用 |
| **src/foundations/execution/actions.py** | SafeAgentActionGateway、型・allowlist・host approval境界 |
| **src/foundations/execution/trace_store.py** | append-only verified execution trace |
| **src/foundations/memory/workbench.py / workbench_tools.py** | typed state・evidence・read-only search/read |
| **src/foundations/planning/task_tree.py** | workflow lifecycleの正本 |
| **src/ai/native/tool_demo_dataset.py** | tool_selection / tool_interpretationを分離するsynthetic v3 dataset |
| **src/ai/duplex_inference.py: DuplexTaskManager** | 現在はbounded fixed worker pool。動的peer-slotではない |
| **src/foundations/execution/tool_gateway.py** | bounded file/command/Remote capability interface。write/command/Remoteは既定で凍結または未接続 |

不足・制約:
- Native provider status上、model_tool_selection_connected=false、task_plan_state=not_connected。
- 記録済みTinyCharGRU checkpointはJSON必須文字が不足し、decoderがfail-closedとなる。
- tool_demo v3はsynthetic。accepted + executed + PASS + evidenceの実trace corpusが十分にあるとは確認できない。
- Command allowlistはempty、Remote peerも未接続。ここで任意shellや外部操作を解禁しない。

## 3. 個別実施予定

### FA0 — Tool/state contract baseline
- 利用可能なtool、引数schema、capability、precondition、expected result、stop条件を列挙する。
- WorkbenchのFACT/INTENT/HYPOTHETICAL、TaskTreeのworkflow status、tool observation、model proposalを混ぜない。
- actionの実行前後にstate revision/fingerprintを記録し、古い観測に基づく引数を拒否できるようにする。
- 現在のAction GatewayとTrace Storeを正本として使用し、第二のtool registry/trace ledgerを作らない。

**完了条件:** 実際に利用可能なcapabilityと、モデルが提案できるだけのcapabilityが分離され、各操作に検証可能なprecondition/resultがある。

### FA1 — Verified trajectory dataset
各trajectoryに次を保持する。
- request / goal / constraints / TaskTree node
- stepごとのobserved state・tool catalog
- chosen action・arguments・grounding source
- host decision（accepted/rejected/pending）
- execution result・state delta・verifier・evidence
- stop / continue / replan decision
- latency / queue / resource cost / model revision
- provenance / source family / split / hash

既存tool_demo v3からは、tool selectionとinterpretationの区分、host-computed results、stable family split方式を再利用する。ただしsyntheticデータをreal tool trajectoryと偽らない。失敗・不要tool・引数誤り・stale state・予想外result・安全拒否・stop判断も含める。

**完了条件:** datasetの各成功actionが実結果/evaluator/evidenceに結び付き、未実行proposalや未検証結果が成功例へ混入しない。

### FA2 — Non-flow baseline
Flow matchingを導入する前に以下のbaselineを作る。
- direct next-action SFT
- retrieved demonstration / nearest trajectory
- current heuristic TaskTree or hand-authored plan
- tool-useなし（no-tool）と停止判断の対照

これらを同じtool catalog・state context・holdout・execution budgetで評価する。

**完了条件:** Flow priorによる改善を比較できる明確なnon-flow baselineがある。

### FA3 — State-conditioned continuous plan prior
- TaskTree state、WorkBench evidence、available capability summary、observed tool feedbackをconditionとして、次の操作候補列またはplan latentを生成する。
- 初期段階はbounded fixed-horizonまたは短いplan prefixとし、長期horizonを最初から無制限にしない。
- flow modelの予測対象、時間条件、trajectory representation、noise schedule、solver step、stop/continue表現を独立したconfig軸として固定・記録する。
- TinyCharGRUのshared coreをcondition encoderとして使う案と、small candidate headを使う案を比較する。第二の常駐LLM/Transformerを追加しない。
- continuous priorはproposalの根拠候補であり、権限・実行内容そのものではない。

**完了条件:** plan priorが再現可能に生成され、state/goal/plan lineageと予測誤差を追跡できる。

### FA4 — Local executor + grounding
- LLM/Action decoderは一度に次のtyped actionかstopのみを提案する。
- 引数は可能な限り最新のtool state / Workbench read / typed observationからgroundingし、モデルが古い値を自由に創作しないようにする。
- 既存SafeAgentActionGateway.validate_proposal()とpending traceを通す。
- host approval後の実行も、FeatureFreeze・tool-specific permission・resource limitに従う。実行結果は次stepのstateとして再入力する。
- predictionと実測が異なる場合はplanをそのまま続けずreplanする。

**完了条件:** 不正schema・権限外action・stale argument・duplicate request・予期しない結果が安全に拒否または再計画される。

### FA5 — Closed-loop replan / stop evaluation
- static plan、Flow prior、Flow+grounding、Flow+replanを段階的に比較。
- short horizonから始め、task family holdoutでgeneralizationを測る。
- end-to-end task success、step success、replan recovery、unnecessary call、invalid argument、premature/late stop、p50/p95 latency、compute/resource costを計測する。
- peer-slotで並列subtaskを扱うのはP0.5のslot identity/lifecycle/typed inbox/idle floorが実装・検証された後。初期のsingle-slot plan実験にpeer-slot依存を持ち込まない。

**完了条件:** flow priorが単なる模倣や追加遅延に留まらず、matched computeで成功率・回復性・操作効率のいずれかを再現性を持って改善し、他指標を不当に悪化させない。

## 4. 非目標・禁止する短絡

- latent planをJSONやtool APIへ直接渡さない。
- FlowAgentのRetail/Telecom database benchmarkをDC-Mの一般tool-use性能と同一視しない。
- CommandToolRunnerのempty allowlist、Remote未接続、autonomous tool freezeを本trackだけで解除しない。
- proposal生成をhost approvalやexecution proofと同一視しない。
- DuplexTaskManagerを動的peer-slot機構と誤認しない。

## 5. 共通ゲート・成果物

P0のprotocol-capable checkpoint、trace/host decision/verification、P1のdata provenance・family split・reproducibilityを前提とする。実行traceの学習適格性はaccepted + executed + PASS + evidenceのみ。計画だけのproposalは教師ラベルではなくdiagnosticとして扱う。

成果物案:
- dataset: **data/demonstrations/flowagent_trajectories_***
- run: **learning/experiments/flowagent_plan_***
- candidate head / flow prior: **learning/candidates/**
- manifest: tool catalog version、state schema、evaluator revision、source family splits、model/checkpoint hash
- trace: step-by-step request/action/decision/result/state delta/verification/resource costs

## 6. 研究上の根拠・参照

- Paper: https://arxiv.org/abs/2605.07339
- Official repository: https://github.com/Tairan-Terrian/FlowAgent
- READMEはNeurIPS 2026 acceptedとし、flow-matching prior → strict JSON next action/stop → state/result groundingという構造を説明する。repository metadata上、licenseは明示されていないため、コード再利用前に確認する。
- DC-M action/runtime: **src/ai/native/action_decoder.py**, **src/foundations/execution/actions.py**, **src/foundations/execution/trace_store.py**, **docs/ACTIVE_PATH.md**。
- P0.5 slot contract: **docs/2026-11-13_master-implementation-plan.md** §19.4–19.5。

**状態:** 予定のみ。trajectory収集・flow model・tool dispatch・学習は未実施。
