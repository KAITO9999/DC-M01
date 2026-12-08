> **2026-12-09 alignment:** HMDLM replaces the former NCM generation plan. Coconut remains an independent latent-thought candidate; it does not replace or implement HMDLM.

# 独立研究予定表：Coconut型 Continuous Latent Thought

- 作成日: 2026-11-28
- 状態: **PLAN ONLY / candidate track**
- 対象: DC-M Native TinyCharGRU
- 位置づけ: P1共通データ・再現性ゲートの後に進める独立研究。HMDLMとは独立したlatent-thought研究である。
- 今回の範囲: 調査・設計・予定化のみ。コード変更、学習、checkpoint生成・昇格は未実施。

## 1. 研究の要点とDC-Mへの適用仮説

Coconutは、通常の自然言語Chain-of-Thoughtを連続潜在状態へ置き換える研究である。公式実装は、CoTで初期化した後に段階的にlatent thought数を導入する学習構成を持ち、CoT・no-thoughts等の比較経路も備える。中心機構は、推論途中のhidden representationを次のモデル入力embeddingとして戻すことにある。

**DC-Mで検証する仮説:** TinyCharGRUの同一GRUコアを保ったまま、可視テキストを生成せずに内部推論ステップを進める候補経路を作れる可能性がある。これが成立すれば、長いCoTを出力トークンとして生成・再入力する負荷を減らせるかもしれない。

ただし、現在のTinyCharGRUはGRUのhidden stateを明示的に受け取るforward_step()を持つ一方、入力はtoken IDであり、任意のcontinuous embeddingを直接受け取るAPIではない。hidden stateを次のGRU状態として保持するだけではCoconutと同じ実装にならない。embedding次元とhidden次元が異なる構成もあり得るため、直接接続を仮定しない。

## 2. 現在のDC-M資産・変更対象候補

| 既存資産 | 本trackでの用途 |
|---|---|
| **src/ai/native/model.py: TinyCharGRU** | 同一GRU・embedding・output headを維持する対象 |
| **TinyCharGRU.forward_step()** | 明示的なGRU state境界。現状はtoken ID入力であり、continuous embedding入力は未提供 |
| **generate_cached()** | 通常token生成との比較基線 |
| **src/ai/native/attention.py** | Attention有効経路との互換性・非対応条件の確認 |
| **src/ai/native/checkpoint_manifest.py** | 候補モデル・追加parameterのcheckpoint lineage |
| 既存P1 Byte/BPE baseline | 同一データ・token/compute予算の比較基線 |

新規候補は既存クラス全体を置き換えず、明示的な実験設定でのみ有効化する。Tokenizer IDを増やすことを初期条件にしない。latent thoughtはまずtensor上の別入力として扱い、JSONや特殊tokenの語彙拡張とは分離する。

## 3. 個別実施予定

### C0 — 基線と接続仕様の確定
- TinyCharGRUのembedding_dim / hidden_dim、GRU state shape、dtype、device、cached生成、checkpoint schemaを記録する。
- 同一入力に対する通常生成・既存IterativeRefinementPlanner・通常CoT SFTの基線を保存する。
- attention_io_modeの有無、batch、padding、可変thought数、停止条件、勾配伝播の制約を表にする。
- Coconut論文・公式コードの該当箇所をDC-Mの単一GRU制約へ写像し、未対応機構を明示する。

**完了条件:** hidden stateとinput embeddingの役割・shape・更新順を説明でき、既存checkpointを変更せずに再現できるbaselineがある。

### C1 — Continuous Thought I/Oの候補設計
次の候補を**別々のablation**として定義し、一つに決め打ちしない。

1. hidden outputをembedding空間へ射影し、次のthought inputとして投入する方式。
2. GRU hidden stateの継続だけで内部stepを進める方式（Coconutそのものではない対照群）。
3. hidden-to-embedding projectionと明示的なrecurrent stateを併用する方式。二重に状態を数える危険を含めて比較する。

- 新しいAPI案はforward_latent_step(inputs_embeds, hidden_state, ...)相当とするが、正式名・引数は設計監査後に決める。
- projectionが必要な場合のみ小規模な候補parameterを追加する。
- latent step数、初期化、停止、finite check、最大反復数、gradient境界を定義する。
- 既存のforward_step()契約を破壊せず、通常経路は完全に既定のままにする。

**完了条件:** 3候補の数式・状態遷移・parameter差分・計算量が説明でき、forward/backward parityとcheckpoint復元のテスト仕様が確定している。

### C2 — 段階的latentization学習
- explicit CoTを用いる初期教師段階と、latent thoughtを導入する後続段階を分ける。
- thought数を段階的に増減させる。短い推論・長い推論・推論不要の例を混ぜ、latentを常時強制しない。
- 最終回答のnext-token lossと、利用可能な場合の中間状態学習信号を分けて記録する。根拠のない擬似latent教師を作らない。
- train/valid/testをproblem/template/source-family単位で分離し、既存Stage-Aデータやactive checkpointを上書きしない。
- 中断再開ではmodel / optimizer / scheduler / RNG / sampler cursor / dataset・config・code fingerprintを保存する。

**完了条件:** 同じcandidate runを連続実行と中断再開で再現でき、各stageのデータ・loss・checkpoint lineageを追跡できる。

### C3 — 推論品質と効率の比較
最低限、次を同条件で比較する。
- no-thought / direct generation
- 通常の可視CoT
- Coconut型latent feedback
- C1の各feedback ablation
- 現在のIterativeRefinementPlanner（これは別のheuristic refinement baseline）

評価対象は算術だけに限定せず、複数段の論理、制約充足、途中で方針修正が必要な問題、言語横断課題を含める。正答率、校正、latent step数、token数、p50/p95 latency、peak memory、計算量、seed間分散を記録する。

**完了条件:** 同一holdout・同一compute budgetで改善が再現され、latent feedbackが単に推論時間を増やしているだけではないと確認できる。

### C4 — 候補採用判断
- 改善が出なければ不採用または条件付き保留とする。
- 採用する場合も専用candidate profile/checkpointに留め、active modelへの昇格は既存のhost approval・rollback gateを通す。
- 通常GRU生成へ戻せるfallbackと、Attention経路での非対応条件を残す。

## 4. 非目標・禁止する短絡

- HMDLMのjoint token/hierarchy corruption・hierarchy-first reverse denoisingをCoconut latent feedbackで置き換えない。両者は異なる目的関数として独立評価する。
- hidden stateの継続をCoconut実装済みと表現しない。
- 既存Byte/BPE tokenizer IDやactive checkpointを直接変更しない。
- latent thoughtを実行権限・メモリ書込権限として扱わない。
- 別Transformerや第二常駐LLMを追加することを前提にしない。

## 5. 共通ゲート・成果物

P1共通ゲート（provenance/license、family-heldout、manifest/hash、独立test、resume equivalence、candidate restore/rollback、resource preflight）を通過するまで本学習を開始しない。

成果物案:
- dataset: **data/curriculum/coconut_latent_***（manifest必須）
- run: **learning/experiments/coconut_latent_***
- candidate: **learning/candidates/**またはcheckpoint manifestで隔離
- trace: hidden CoT本文ではなく、task id・latent step count・入力/出力fingerprint・evaluator結果・資源計測を記録

## 6. 研究上の根拠・参照

- Paper: https://arxiv.org/abs/2412.06769
- Official implementation: https://github.com/facebookresearch/coconut
- 公式実装はJSON形式のquestion/answer/steps、stagewise training、CoT/no-thoughts対照を用意している。実験環境は複数GPUを想定するため、DC-Mへスクリプトをそのまま移植しない。
- DC-M側の現行hierarchical-generation boundary: **docs/2026-12-09_hmdlm-integration.md**。既存refinement utility: **src/ai/duplex_inference.py:IterativeRefinementPlanner**。

**状態:** 予定のみ。実装・学習・評価は未実施。
