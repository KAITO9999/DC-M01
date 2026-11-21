# Reward Control / 報酬管理仕様

本書はDC-M01の報酬管理の実装仕様・履歴・制約を記録する。最上位の設計判断は [core_design_philosophy.md](core_design_philosophy.md) を参照する。

## 目的と役割分離

「報酬を保険として溜める」は、過去の報酬値を次回の報酬へ加算することではない。次の5つを独立して保持する。

1. **生報酬**: 現在の検証/実行で実際に得た値。改変しない。
2. **平滑報酬・分散**: 曲線の状態を推定し、異常変動時に更新幅を抑える。
3. **EMA基準値**: REINFORCEのAdvantageを安定化する参照値。
4. **報酬準備金**: 過去に検証された高品質チェックポイントを復旧可能にする。
5. **進捗報酬残高**: 改善の高水位を保持する非負の補助評価。悪化で減らさない。

これらを混ぜずに記録し、正確性を最優先とする。

## 4方式の統合

| 方式 | 実装 | 更新対象 |
|---|---|---|
| Reward Smoothing | EMA、EWMA分散、直近5点傾向、上下両方向の異常検知 | 次epoch/stepの学習率スケール |
| EMA Baseline / Advantage | データセットfingerprintに紐付けて永続化したrollout reward baseline | REINFORCEのAdvantage |
| Conservative Policy Update | exact/reward/lossガード、拒否時のモデル重みとOptimizer状態の復元 | REINFORCE候補方針 |
| Potential-based shaping | 片側クリップと高水位進捗残高 | 検証損失由来のタスク単位記録は稼働。行単位はverified_signals APIのみ用意し、通常学習へのEvaluator接続は未実装 |

加えて、SFTの参照チェックポイントはRewardReserveとbest-validation rankで保護する。SFTの各勾配更新をREINFORCE用の候補ゲートで毎回停止させるのではなく、学習率の適応とチェックポイント保険を使う。

## 曲線監視

src/reward_control.py の RewardCurveController はデータセットfingerprint単位で状態を分離する。

保持値:

- observations
- ema_reward
- variance
- recent_rewards
- lr_scale
- rollout_baseline / rollout_observations
- progress_reserves（進捗高水位と残高）

報酬の異常変動はwarmup後、次の閾値を超えた場合に検出する。

- absolute_drop_floor
- sigma_threshold × sqrt(previous_variance)
- 0.75 / validation_sample_count（少数検証セットの1件差を異常扱いしにくくする解像度補正）

上昇・下降の両方を検出し、anomaly_direction に spike / drop を記録する。異常時は lr_scale を半減し、minimum_lr_scale を下限とする。異常がない観測では recovery_step ずつ1.0へ戻す。

異常と判定した観測は分散推定の更新から除外する。異常点自身が分散を膨らませて次の異常を正常化することを防ぎ、安定した観測だけから通常変動幅を学ぶ。生報酬は変更せず、EMA/分散は更新制御用の推定値としてのみ使う。

## EMA Baseline

RewardCurveController.update_rollout_baseline() はrollout報酬の指数移動平均を保存する。reinforce_step() はこの基準値との差からAdvantageを計算する。

- 初回は現在のrollout報酬を基準値にする。
- 以後は rollout_ema_alpha で更新する。
- 学習プロセスを再起動しても同じデータセットfingerprintなら継続する。
- データセットが変わった場合は異なる課題の基準値を流用しない。

Validation曲線のEMAとrollout baselineは別の値であり、異なる分布を不用意に混ぜない。

## 報酬準備金

RewardReserve は checkpoints/reward_reserve/ に以下を保持する。

- champion.pt: 現在の保護対象
- manifest.json: fingerprint、評価値、epoch、checkpoint SHA-256
- previous.pt: 直前のchampion
- previous.json: 直前のmanifest

現在の数値課題では少なくとも1件の完全一致を要求するElite Poolとは別に、RewardReserveは検証ランキングのchampionを保持する。比較順序はexact validation matches、total reward、validation loss。データセットfingerprintが異なる準備金は現在の候補に使わない。

更新は一時ファイルへcheckpointとmanifestを先に作り、前championとmanifestを退避してから置換する。置換途中に失敗した場合は、前championと前manifestを復元する。読み込み時は1 MiB単位のストリーミングSHA-256で検証し、モデルファイル全体をRAMへ展開しない。champion/manifestが破損・欠落した場合はprevious/previous manifestを両方検証し、正常なら原子的にchampionへ復元する。

SFT開始時のbest-validation rankは既存RewardReserveから初期化する。これにより、再実行の最初のepochが過去の保護済み結果より低品質でも、best checkpointを無条件に上書きしない。REINFORCE開始時は検証済みchampionを読み戻して参照方針にし、候補が回帰した場合は更新前のモデル重みとOptimizer状態を復元する。

## 保守的更新

conservative_update_decision() は候補を参照方針と比較し、以下をすべて満たす場合のみ採用する。

- 完全一致数が参照より減らない。
- total rewardが許容差以内で悪化しない。
- validation lossが許容差以内で悪化しない。
- 3指標のうち少なくとも1つが改善する。

REINFORCEでは各更新前にモデル重みとOptimizer状態を複製し、更新後に同一Validationで判定する。拒否時は両方を戻す。候補を受け入れた場合は参照値を更新する。

SFTは既定の主学習方式なので、毎epochの勾配更新をこのRL候補ゲートで全て止めない。代わりに曲線監視が次epochの学習率スケールを調整し、RewardReserveとEliteSnapshotPoolに良い検証状態を保存する。Validationを何度も調整に使うと過学習するため、将来のLLMでは独立したTest評価を必須にする。

## 進捗報酬と0.00下限

RewardCurveController.observe_progress() は0〜1のポテンシャルをタスクキー単位で保存する。現在のtrain_sft.pyは、SFT/REINFORCEの検証後にvalidation lossから potential = 1 / (1 + max(0, valid_loss)) を作り、validation_loss_potentialキーの高水位残高を記録する。これは学習損失の推移を表すタスク単位の代理指標であり、意味理解・事実性・回答正確性を直接保証するものでも、各rolloutへ加算する報酬でもない。将来の言語学習ではタスクファミリー別Evaluatorの結果を別信号として用いる。

各キーで次を保持する。

- potential_high_water: 過去に観測した最大ポテンシャル
- progress_reward_balance: 一度上がったら下がらない進捗報酬残高
- progress_reward_delta: 今回新たに増えた分だけ。常に0以上

概念式:

\[
H_t = \max(H_{t-1}, \max(0, \Phi_t)), \qquad
B_t = B_{t-1} + w \max(0, \gamma \Phi_t - H_{t-1}), \qquad
\Delta B_t = B_t - B_{t-1}
\]

したがって progress_reward_balance >= 0.00 かつ非減少となる。状態が悪化・停滞した場合も残高は保持し、新しい進捗報酬だけを0.00にする。スケールは既定0.05。データセットfingerprintにより異なる学習課題の進捗を混ぜない。

progress_reward_from_potential(previous, current) はREINFORCE向けの一段階の片側ポテンシャル差分であり、負の差分を0.00へ切り上げる。train_sft.py の build_progress_rewards(rows, controller, config, verified_signals=...) は、独立したEvaluator/Toolから別引数で渡される信号だけを行単位の進捗報酬へ変換する。verified_signalsはデータ行と一対一で対応し、key/task_family/evaluator/potentialの形式・長さ・範囲を検査する。JSONLのprogress_potential / progress_keyはメタデータとして保持されるが、報酬の根拠にはならない。verified_signalsを省略した通常の学習呼び出しは、各行に0.00を返す。現状このEvaluator/Toolは通常学習経路へ未接続である。キーはtask_family:keyで名前空間を分け、既存高水位・残高を削除せず、新規キーだけを上限で制限する。

現在の数値データセットに行単位Evaluator信号はなく、通常のbuild_progress_rewards()呼び出しにもverified_signalsを渡さないため、REINFORCEの行単位追加報酬は0.00である。一方、validation-loss由来のタスク単位高水位進捗はSFT/REINFORCEの検証後に記録される。validation lossは損失の代理値にすぎず、将来の言語学習では文章品質・意味・事実性・指示遵守等を評価するタスク別Evaluatorを別途接続する。

この片側クリップは厳密なPBRSの方策不変性を保証しない。進捗ボーナスは正解報酬・タスク結果・効率報酬と別項目で記録し、単なる文字類似度やモデル自身の自己評価だけで誤答を正の報酬にしない。

## 検証データと反復ペナルティ

Validationの反復誤答ペナルティは、同じ予測文字列が連続したかではなく、同一の (prompt, expected completion) の組ごとに数える。異なる質問に同じ誤答を返しただけで、別タスクの誤答回数を混ぜない。正解回答は反復ペナルティを受けない。

## 将来のLLM学習

現状の score_answer() は数値/短文の完全一致タスク向けであり、自然言語全般の評価器ではない。将来の言語学習に対してそのまま流用しない。

- 言語SFTは文章品質・指示遵守・事実性・形式等の評価を別に持つ。
- コード/数学/ツール操作は実行器や独立検証器の結果を使う。
- ハードウェア選択は正確性を通過条件にしてから時間・電力・メモリを評価する。
- 人間の選好が必要なタスクに、数字一致の代理報酬を使わない。
- JSONLの追加メタデータ（出典・ライセンス・タスク等）は保持し、fingerprintに含める。
- データ出典・ライセンス・重複・汚染・Train/Validation/Test分割を記録する。
- モデル/トークナイザを交換しても報酬管理APIが独立して使えるようにする。
- 現行TinyCharGRUは文字単位の実験モデルであり、LLM用データを追加するだけで一般LLMにはならない。将来は対象モデルのアーキテクチャ・トークナイザ・学習方式を選ぶ。

## 現在の設定

configs/experiment.json の reward_control:

- ema_alpha = 0.2
- variance_alpha = 0.2
- warmup = 4
- sigma_threshold = 2.5
- absolute_drop_floor = 0.025
- minimum_lr_scale = 0.25
- recovery_step = 0.05
- rollout_ema_alpha = 0.1
- progress_reward_scale = 0.05
- conservative_reward_tolerance = 0.02
- conservative_loss_tolerance = 0.05
- max_progress_keys = 128
- progress_gamma = 1.0

設定値は初期値であり、別のデータ規模・タスクへ適用する場合は独立Testで再調整する。

## 並行実装の整理

src/reward_management.py は別案の独立コントローラであり、train_sft.pyの実行経路には接続していない。実際の学習経路はsrc/reward_control.pyのみを使用する。両方の状態ファイルを同じ学習へ同時適用すると、曲線平滑化・基準値・進捗残高が二重管理になるため行わない。旧コントローラ側にも非減少残高・0.00下限・既存キー保全・厳密な評価値検査を反映し、単体テストで意味を揃えた。挙動比較用として保持し、統合または削除はAPI・状態互換性を照合してから判断する。

### 信号の信頼境界

verified_signalsのevaluator欄は出所を記録する識別子であり、文字列だけで署名・真正性を証明するものではない。信号を作る呼び出し側が、実際に評価を実行した信頼済みEvaluator/Toolから受け取り、データ行との対応を保つ責務を持つ。外部データ内の自己申告値やモデル自身の自己採点を、そのままverified_signalsへ移してはならない。現在のAPIは形式・範囲・行対応を検査する段階であり、Evaluatorの認証や実行結果の署名検証は未実装である。

現在のvalidation-loss potentialはタスク全体の学習状態を追うログ・進捗準備金であり、行単位の報酬や正解判定とは別物である。累積残高progress_reward_balanceは0.00以上で非減少、rolloutへ渡すのはprogress_reward_deltaだけとする。同じ成果を複数ステップで繰り返し加算しない。


## 2026-11-21 nonlinear pressure and objective curves

The first implementation slice is documented in [nonlinear-curves-and-learning-readiness](2026-11-21_nonlinear-curves-and-learning-readiness.md).

- Resource pressure now uses a bounded queueing-inspired nonlinear occupancy curve and a separate saturating duration curve. The shape steepens near saturation rather than applying a linear cost to all utilization.
- ResourceFeedbackController accepts optional measured duration_seconds, emits per-metric curve diagnostics, and keeps operating cost, hard budget overrun, execution failure, and policy violation separately attributable.
- The budgets passed to resource feedback must be per-task assigned budgets. System-wide free RAM/SSD values must not continuously redefine normal occupancy ratios.
- resolve_occupancy() clamps model-selected occupancy to an assigned interval. A host emergency may raise or tighten only the effective upper bound, never the immutable hard ceiling. This helper is not yet wired into peer-slot scheduling.
- objective_progress_delta() separates positive progress reward from regression penalty with nonlinear curves. A stationary achieved goal emits 0:0; it does not repeatedly mint reward.
- This nonlinear split is not strict potential-based reward shaping and has no policy-invariance guarantee. Keep it experimental and compare against an unshaped baseline.
- The existing high-water progress reserve and default training path remain unchanged. No unverified dataset metadata or model self-score can issue reward. The new objective helper awaits a trusted evaluator adapter.

