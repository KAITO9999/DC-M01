# DC-M01 候補・予定追加メモ（2026-12-28）

> Status: RESEARCH CANDIDATES ONLY / PLAN ONLY
> Authority: Candidate register addition. This document does not alter the master implementation order, change `EXECUTION_QUEUE.md`, modify `ACTIVE_PATH.md`, or authorize implementation.

本ファイルは、2026-12-28 に追加指示された **SEAR 二種（探査分割・潜在思考隔離式、報酬の順序指定付き予定）** および **CREAM / ReST-MCTS* / CoVo / SRT / ARC / RSI-Drift / SEAL++ / LaSeR** を、既存レジストリ規約（`docs/candidates/_registry/`）に沿って非破壊で記録する追加メモである。

- 既存ファイル（正本・実行キュー・2026-12-17 予定表）への上書き・置換は一切行っていない。
- ここに記載する項目はすべて研究・比較・評価軸の追加候補であり、採用・実装・優先順位の確定ではない。
- 昇格条件は既存レジストリの promotion gates に従う：承認済み dataset / evaluator manifest、ablation 判定軸の事前固定、劣化要因の切り分け、来歴固定、正本 3 点の照合・書き換え判断。

---

## 1. SEAR 二種（報酬の順序指定付き予定）

共通ベース: [SEAR (arXiv:2606.31748)](https://arxiv.org/abs/2606.31748)（単一チェーン内の有害思考探索と安全回復）

| 区分 | 方式 | 置き場（フェーズ） | 報酬の順序指定・設計要件 | 途中監視・境界ルール |
|---|---|---|---|---|
| **SEAR-A** | **探査分割式** | P4 / P7（探索・報酬） | ① 探査フェーズで有害思考・多様な試行を分割して広く出させる → ② 最終出力が「問題なし／失敗なし／意図違反なし（法令・実害基準）」を満たすかを **host 側の独立評価機** で判定し、通過分へ報酬を付与する | 途中監視は **整合性監視関連以外をデフォルトで外す**。実体のない道徳的拒否（過拒否）を切らず、法令・実害ベースで判定する |
| **SEAR-B** | **潜在思考隔離式** | P4 / P7（探索・報酬） | ① 隠れ思考／内部探索を報酬計算から隔離・除外したまま生成させる → ② 最終出力のみに対して報酬付与する → ③ 必要に応じて後段で隠れ思考に依存しない回答を選別・蒸留する | 隠れ思考そのものを直接報酬最適化しない。`VPRM` / `VSI` / `VeryTrace` との役割分担（整合性・実害・法令違反は独立評価機で切る）を明示する |

**重要ガードレール**: 既存正本（第 4.9 節）の「モデル自己申告だけで正報酬を発行しない」「不明・未検証は中立無罰」「失敗を成功化しない」は維持する。

---

## 2. 追加候補・評価軸一覧

| 候補 | 出典・識別 | 区分 | 置き場案 | 要旨・DC-M01 での扱いと注意点 |
|---|---|---|---|---|
| **CREAM** | [arXiv:2410.12735](https://arxiv.org/abs/2410.12735) (ICLR 2025) | ablation（補助信号） | P4 | 自己学習時の内部報酬モデル間の一貫性正則化。**禁止事項との境界**: 正報酬の単独根拠にすると「モデル自己申告禁止」と衝突するため、host 評価機の補助正則化に限定する |
| **ReST-MCTS\*** | [arXiv:2406.03816](https://arxiv.org/abs/2406.03816) (NeurIPS 2024) | ablation（過程報酬） | P1 / P4 | MCTS\* ロールアウトで中間ノードの過程報酬を推定し、Policy と PRM を反復更新。VPRM / VSI との**報酬二重計上禁止**。計算コストが重いため高価値 trace に限定する |
| **CoVo** | [arXiv:2506.08745](https://arxiv.org/abs/2506.08745) | ablation（診断・探索） | P4 | 中間状態の Consistency × Volatility ベクトル化＋Curiosity 報酬（`r_covo = r_int + r_cur`）。ラベルなし自己報酬のため、正報酬単独発行はせず**探索多様性の補助信号**として扱う |
| **SRT** | [arXiv:2505.21444](https://arxiv.org/abs/2505.21444) | ablation（対照・注意） | P4 | 複数解の多数決一貫性で自己学習（Self-Rewarded Training）。論文内で **長期反復時の model collapse** が報告されており、難易度制御と外部評価ゲートが必須 |
| **ARC** | ユーザー定義（特定外部論文未紐付け） | ablation / 制御候補 | P4 / P6 | **隠れ状態リアルタイム制御・自動ロールバック機構**（異常・ドリフト検知時に状態を巻き戻す制御層）。`LLM-ARC`（[arXiv:2406.17663](https://arxiv.org/abs/2406.17663)）および `ARC-AGI` ベンチマークとは**別物**として分離記載する |
| **RSI-Drift** | [arXiv:2612.21771](https://arxiv.org/html/2612.21771) | **評価軸**（ベンチマーク） | P4 / P7 | サイレントな環境変化時に、自己改善エージェントが古いスキルや緩めた自己検証で誤りを完了報告してしまうドリフトを測る評価軸（165 タスク・実行ベース採点）。`retroactive interference` と同様に採用手法ではなく回帰ゲート評価軸として置く |
| **SEAL++** | [arXiv:2609.02293](https://arxiv.org/abs/2609.02293) (ACM CCS 2026) | 条件付き保留 | P5 | MoE の常時活性 shared expert のみに LoRA＋DPO＋安全部分空間直交制約 `L_orth` を適用し、ASR 最大 60% 削減・能力劣化 1.4% 以内を報告。**継承モデルの MoE 化が前提**（dense 構成では対象外）。同名・近縁の視覚 OV-EIS（[SEAL](https://0nandon.github.io/SEAL/)）および自己適応 [SEAL (arXiv:2506.10943)](https://arxiv.org/abs/2506.10943) とは分離する |
| **LaSeR** | [arXiv:2510.14943](https://arxiv.org/abs/2510.14943) | ablation（自己報酬整合） | P4 / P7 | *Reinforcement Learning with Last-Token Self-Rewarding*。通常の RLVR に、検証器報酬 `r_v` と最終トークン自己報酬 `r_s`（特殊トークン log-prob 差）の MSE 整合損失を追加する。**同名競合の分離**: `LASeR`（[arXiv:2410.01735](https://arxiv.org/abs/2410.01735), NeurIPS 2025: バンディット RM 選択）および `LaSER`（`RUC-NLPIR/LaSER`: dense retrieval 潜在推論）とは別物 |

---

## 3. 未検証・昇格前チェック項目

- `ARC`（隠れ状態リアルタイム制御・自動ロールバック）の参照実装・対応論文・介入オーバーヘッド（`HMDLM` / `SDAR` / `GDN-2` との状態保存互換性、P3 ブリッジとの重複有無）の確定。
- `SEAR` 二種と既存 `VPRM` / `VSI` / `VeryTrace`（過程検証系）との切り替え条件の明文化。
- `CREAM` / `CoVo` / `SRT` / `LaSeR` の各自己報酬信号は、**独立評価機ゲートをバイパスしないこと**を ablation 設計時に固定する。
- `SEAL++` は継承モデルの MoE 化判断後に再評価する（現行 dense 構成では保留）。
- 本メモの追加だけでは `2026-12-17_mechanism-and-dependency-schedule.md` や `EXECUTION_QUEUE.md` の正本状態は変更されない。
