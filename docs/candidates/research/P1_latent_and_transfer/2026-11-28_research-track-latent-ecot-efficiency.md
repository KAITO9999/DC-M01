# 独立研究予定表：Latent ECoT型 Latent Reasoning Efficiency

- 作成日: 2026-11-28
- 状態: **PLAN ONLY / reproduction-first candidate**
- 対象: DC-M Native latent reasoning / action-oriented task evaluation
- 位置づけ: Coconutと競合し得る効率・段階的latentizationの独立比較track。独立したproduction moduleの新設を既定にしない。
- 今回の範囲: 公開資料の確認と予定化のみ。重み取得・学習・評価・コード移植は未実施。

## 1. 研究の要点と証拠水準

参照リポジトリErwin2233/latent-ecotのREADMEは、MiniVLA / openvla-miniを基盤に、ECoT-Liteのembodied reasoning annotationとCoconut型hidden-state feedbackを組み合わせたLatent ECoTを説明する。明示的CoTからlatent reasoningへの8-stage curriculum、VQ action tokenizer、multimodal sequence上のlatent reasoningを記述している。

READMEの作者報告ではLIBERO-90の90 tasks × 10 trialsでLatent ECoT 89.1% (802/900)、約0.32秒/decision、explicit ECoT 140k runは85.9%または85.2%、約3秒/decisionとされる。これは当該repositoryの報告値であり、DC-Mでの再現値でも独立検証値でもない。比較条件・タスク固有性を崩して一般的な9倍高速化と解釈しない。

また、GitHub repository metadataではroot licenseが設定されていない。vendorされたMiniVLA側にLICENSEファイルが存在することだけで、追加改変コード・データ・checkpoint・依存素材すべてを再利用可能と判断しない。現段階では**設計参考・再現性調査のみ**とする。

## 2. Coconut / LaRA-VLAとの区別

本trackは単にCoconutを別名で再実装するものではない。

- Coconut: continuous latent thought feedbackの基本方式とreasoning能力を検証する。
- LaRA-VLA: multimodal observationからaction prediction前の反復latent reasoningを検証する。
- Latent ECoT: VLAの明示的embodied CoTを段階的にlatent化し、action-oriented taskで品質とdecision latencyを比較する。VQ action tokenizerやmulti-stage curriculumを含む実装事例が特徴。

DC-Mへ持ち込むのは、段階的latentization・action-oriented評価・効率計測の考え方であり、MiniVLAやロボットaction tokenizer一式ではない。

## 3. DC-M現在構造と適用範囲

| DC-M資産 | 使用候補 |
|---|---|
| **TinyCharGRU shared core** | latent reasoningの候補基盤。ただし本trackだけの別GRUは作らない |
| **forward_step() / cached generation** | state更新・token latencyの比較 |
| **SceneGraph v2 / visual path** | 画像を伴う場合の構造化観測入力 |
| **SafeAgentActionGateway** | action-style課題は既存typed proposalに限定 |
| **tool_demo_v3** | 短いaction-selection fixture。ロボットtrajectoryの代用品ではない |
| existing candidate/job/checkpoint infrastructure | reproduction結果とcheckpoint lineageの隔離 |

DC-Mには物理ロボットaction head・LIBEROの実環境・VLA用連続action executionはない。したがって、LIBERO成功率をそのままDC-M評価へ移さない。

## 4. 個別実施予定

### LE0 — 公開実装・ライセンス・再現性監査
- README、主要diff、latent curriculum、Coconut forward、action tokenizer、dataset transformation、evaluation scriptを確認する。
- root project license、vendor code、dataset terms、checkpoint terms、ECoT annotationsの再利用条件を分離して記録する。
- 89.1% / 802 of 900、0.32s等の値をREADME・評価script・raw outputsで照合し、再現可能範囲を明記する。
- 大容量weightsやLIBEROデータをスマートフォンへ先に取得しない。

**完了条件:** コード・データ・重みを再利用できる範囲、再現条件、結果の出典と独立性が明確になる。licenseが不明な素材はreference-onlyのままにする。

### LE1 — DC-M向けtask translation
- ロボット座標actionではなく、観測・計画・離散action proposal・検証結果がある合成または既存DC-M taskへ置き換える。
- explicit reasoning annotationと最終actionを対応させ、隠れた評価ラベルをモデル入力へ混ぜない。
- P0/P1のfamily split、source manifest、独立holdoutを使う。
- 既存Coconut/LaRA候補と評価する範囲を明示し、同じtaskを別名で重複生成しない。

**完了条件:** explicit action-CoTの基線datasetとblind testが成立し、sample family単位の漏洩がない。

### LE2 — Multi-stage latentization reproduction
- explicit reasoningから始め、latent reasoning比率を段階的に上げる候補curriculumを定義する。
- latent step count、latent input位置、reasoning/action境界、stop条件をrun configに保存する。
- VQ action tokenizerを使う場合は、何を離散化するのか（action chunks / internal targets）を別途検証する。DC-MのByte/BPE tokenizerを暗黙に変更しない。
- VQを採用しない最小構成も対照群として残す。

**完了条件:** curriculum各段階で学習・再開・評価が可能で、段階を変えた理由とデータ量・compute量を追跡できる。

### LE3 — Efficiency / quality comparison
- no-CoT、explicit CoT、Coconut-style latent feedback、Latent-ECoT-style staged latentizationを同一モデルサイズ・data split・compute budgetで比較する。
- task success / action exact-match / state-delta correctness、decision latency、tokens、latent steps、peak memory、resource usageを記録。
- 文章出力の短縮だけではなく、最終taskの正確性と失敗後の回復能力を測る。
- タスク短縮による速度向上と、latent step増加による計算増を別々に測る。

**完了条件:** Coconutとの差分価値（action-oriented curriculumまたは効率）を再現可能なmetricで示せる。差分がなければ本track独自のmodule追加はしない。

### LE4 — 採用 / 保留 / 不採用判断
- Coconutより優位な点が再現されない場合は、独立方式としての実装を保留し、benchmark resultのみ保存する。
- 明確な優位が出る場合もcandidate profile内に限定し、既存latent pathとの統合は後続の別設計判断とする。

## 5. 非目標・禁止する短絡

- READMEのLIBERO結果をDC-Mの性能予測に転用しない。
- root license未確認のコードをコピー・改変・再配布しない。
- MiniVLA / OpenVLA / Qwen-VL / DINO / VQ action tokenizerをDC-Mのsingle shared GRUへ丸ごと移植しない。
- 既存Coconut trackの結果を先に仮定して、それを本trackの再現結果として流用しない。
- 連続ロボット制御が実装済みであるかのように扱わない。

## 6. 共通ゲート・成果物

- P1 provenance / split / reproducible training / rollback gatesを適用。
- large weights / videos / latent arraysはGitに入れず、manifest/hashと外部artifact storeで管理。
- 成果物案:
  - dataset: **data/curriculum/latent_ecot_tasks_***
  - run: **learning/experiments/latent_ecot_***
  - metrics: per-task success, action correctness, latency distribution, memory, compute
  - source manifest: upstream commit, license audit, data/checkpoint hashes

## 7. 研究上の根拠・参照

- Repository: https://github.com/Erwin2233/latent-ecot
- READMEはCoconut-style multimodal latent feedback、8-stage curriculum、LIBERO-90の結果、MiniVLA/ECoT-Lite基盤を記述する。
- Coconut reference: https://arxiv.org/abs/2412.06769
- ECoT-Lite reference: https://arxiv.org/abs/2505.08243
- DC-M existing candidate path: **src/ai/native/model.py**, **docs/2026-11-11_shared-model-duplex-iterative-refinement-inference.md**。

**状態:** reproduction-first plan。DC-M実装・再現実験・license clearanceは未実施。
