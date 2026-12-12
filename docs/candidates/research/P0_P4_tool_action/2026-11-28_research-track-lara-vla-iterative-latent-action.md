# 独立研究予定表：LaRA-VLA型 Iterative Latent Reasoning for Actions

- 作成日: 2026-11-28
- 状態: **PLAN ONLY / candidate track**
- 対象: DC-M Native action proposal / multimodal state reasoning
- 位置づけ: 観測・状態から操作proposalを出す前の反復潜在推論。PEARLのtool-result internalizationとは別目的。
- 今回の範囲: 調査・予定化のみ。コード変更、学習、Action実行は未実施。

## 1. 研究の要点と適用仮説

LaRA-VLAは、VLAにおける明示的なmultimodal CoTをcontinuous latent reasoningへ移し、action prediction前にhidden statesをreasoning slotsへfeedbackする反復推論経路を扱う。公開コードにはforward_latentを用いるiterative forward pathと、通常forwardへのfallbackがある。論文・READMEの主対象はロボット制御であり、DC-Mのtool/action proposalへ適用する場合は離散的な意味操作へ翻訳する必要がある。

**DC-Mで検証する仮説:** tool操作やWorkbench操作を予測する前に、入力状態・制約・過去結果をlatent spaceで複数回更新することで、長い可視CoTを省きつつaction proposalの正確性を維持できる可能性がある。

LaRA-VLAのDiT等の連続ロボットaction headを移植するのではない。DC-Mが扱うのは、まずSafeAgentActionGatewayの許可済み離散proposalである。

## 2. 現在構造・接続境界

| DC-M資産 | 状況 |
|---|---|
| **src/ai/native/model.py** | text/code/visualで同一GRUを共有。visual adapterあり |
| **forward_step()** | GRU stateを明示管理できるがtoken ID入力。Attention履歴のある経路では非対応 |
| **src/ai/native/action_decoder.py** | model outputをstrict JSON proposalとして読み、Gatewayで検証しpending traceへ保存。実行はしない |
| **src/foundations/execution/actions.py** | SafeAgentActionGatewayの型・allowlist境界 |
| **src/foundations/execution/trace_store.py** | proposal / host decision / result / verification / evidenceを追記 |
| **src/foundations/memory/workbench.py** | FACT / INTENT / HYPOTHETICALと証拠の分離 |
| **src/foundations/planning/task_tree.py** | workflow lifecycleの正本 |
| **src/foundations/memory/model_actions.py** | external memory/action blockの検証経路。Native TinyCharGRUの自律action能力を意味しない |

既知の問題:
- Native providerのmodel_tool_selection_connected=false、task_plan_state=not_connected。
- 対象のTinyCharGRU checkpointではJSON必須文字が不足し、NativeActionDecoderはfail-closedになる状態が記録されている。
- したがって、latent action reasoningの本学習や自律dispatchより先に、P0のprotocol-capable tokenizer/checkpointとproposal評価を成立させる必要がある。

## 3. 個別実施予定

### LARA0 — Action/state contract再監査
- Action ID、schema、引数、事前条件、host-only fields、拒否理由を一覧化。
- TaskTreeのworkflow状態、Workbenchのevidence state、Observed environment、tool outputを明確に区分する。
- action targetは既存SafeAgentActionGatewayのproposal schemaを用い、別のAction Registryを増やさない。
- 初期対象はread-only / state inspection / bounded logical actionに限定する。

**完了条件:** 観測状態とproposalの対応が再現可能なfixtureで定義され、未知操作・不明引数・古い状態はfail-closedになる。

### LARA1 — Explicit reasoning/action baseline
- 入力state → 明示的な短いreasoning annotation → typed action proposalのcandidate dataを作る。
- action結果は実行済みtraceまたは独立fixtureに基づき、model self-ratingで生成しない。
- tool_demo_v3は既存のtool-selection / interpretation構造の参考にするが、現在のsynthetic casesを長期workflow成功例と見なさない。
- token coverage、JSON schema-validity、proposal exact-match、evidence引用精度を評価する。

**完了条件:** baseline modelが十分なprotocol vocabularyを持ち、holdout proposalを測定できる。現行vocab26 checkpointを無理に使用しない。

### LARA2 — Iterative latent reasoning adapter
- 同一GRUのhidden stateをreasoning slotとして反復更新するcandidate pathを設計。
- latent update回数とstop conditionをhost側で上限管理し、モデルの自己停止判断はcandidate outputとして記録するだけにする。
- 画像入力を使う場合は、既存visual patch adapter / SceneGraph v2を再利用する。
- hidden-state feedbackの位置・更新回数・conditioning順序を別々にablationする。
- 追加projectionやaction readoutはcandidate-onlyとし、既存checkpoint・tokenizer schemaを無変更に保つ。
- LaRA-VLAのKV-cache設計はTransformer/VLM固有部分を含むため、TinyCharGRUにそのまま移植しない。

**完了条件:** latent reasoning有無でstate alignment、gradient、cache、checkpoint restoreの挙動が説明でき、反復上限とfallbackがテストされる。

### LARA3 — Action proposal conditioning
- latent stateから直接OS操作を実行させず、既存NativeActionDecoderへ渡せるproposal表現を生成する。
- latent action readoutと通常text-to-JSON decodeを比較する。
- proposal生成後は必ずSafeAgentActionGateway.validate_proposal()、pending trace、host approval、独立verificationの順に通す。
- proposalにはstate revision/fingerprintまたは参照evidenceを結び、観測後にstateが変化した場合はstaleとして拒否する。
- ToolGatewayのfile write/delete、command execution、Remote actionはこのtrackで解禁しない。

**完了条件:** latent経路でも通常経路と同じallowlist・host approval・trace要件を守り、許可外操作が提案段階またはGatewayで拒否される。

### LARA4 — Short / long-horizon evaluation
- 1-step、複数step、観測更新を挟むタスクを別群で評価。
- no-CoT / explicit CoT / single latent / iterative latentを比較。
- action exact match、precondition validity、state-delta correctness、proposal schema validity、host rejection率、failure recovery、latency、resource costを測る。
- Peer slotを利用した並列subtaskは別途P0.5のslot lifecycle / typed inbox gate後。単一slotの試験をpeer-slot実装の代替にしない。

**完了条件:** multi-step holdoutで成功率と効率の両方に再現可能な改善があり、危険操作率・stale action率が増えない。

## 4. 非目標・禁止する短絡

- ロボット用の連続座標・速度・関節角をDC-Mのtool action schemaへ持ち込まない。
- LaRA-VLAのDiT action head、DINO/Qwen-VL二重encoder、ロボットdatasetを必要なく組み込まない。
- latent stateからhost approvalやtool permissionを迂回しない。
- WorkbenchとTaskTreeの責務を複製しない。
- Native providerの自律tool selectionが接続済みだと表現しない。

## 5. 共通ゲート・成果物

P0 protocol/trace/host approval gate、P1 shared data/reproducibility gateを前提とする。実操作を含む学習traceはaccepted + executed + PASS + evidenceの要件を満たすものだけ学習候補とする。

成果物案:
- dataset: **data/demonstrations/lara_action_***または既存curriculum系の適切なsubdir
- run: **learning/experiments/lara_latent_action_***
- candidate head / adapter: **learning/candidates/**
- trace: state revision、proposal、host decision、execution result、verifier、evidence、latency/resource metadata
- candidate promotion: 既存checkpoint manifest・restore・rollback gateを使用

## 6. 研究上の根拠・参照

- Paper: https://arxiv.org/abs/2602.01166
- Official repository: https://github.com/LoveJu1y/LaRA-VLA
- READMEではICML 2026採択、iterative latent reasoning、公開training/evaluation codeを説明。repository LICENSEはMITだが、上流StarVLA等の由来・個別素材も確認する。
- DC-M current action path: **src/ai/native/action_decoder.py**, **src/foundations/execution/actions.py**, **docs/ACTIVE_PATH.md**。
- P0.5 peer-slot ordering: **docs/2026-11-13_master-implementation-plan.md** §19。

**状態:** 予定のみ。latent action adapter・training data・action executionは未実施。
