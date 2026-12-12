# 独立研究予定表：PEARL型 Predictive Embedding Alignment

- 作成日: 2026-11-28
- 状態: **PLAN ONLY / candidate track**
- 対象: DC-M Native multimodal / tool-experience learning
- 位置づけ: 視覚・観測処理の経験を潜在予測へ内部化する独立研究。Coconut等のlatent thought生成とは別目的。
- 今回の範囲: 調査・予定化のみ。コード変更、データ取得、学習、checkpoint生成は未実施。

## 1. 研究の要点とDC-Mへの適用仮説

PEARLは、画像・質問を入力として、ツール利用軌跡（例: crop、bounding box、highlight等）のembeddingを予測するJEPA型学習方式である。公開実装READMEでは、次の複合目的を記述している。

**L_PEARL = L_VLM + λ · (L_JEPA + L_NextLat)**

- **L_VLM**: 通常のnext-token学習を維持する項。
- **L_JEPA**: 画像・質問側にlearnable [PRED] slotsを付けた表現と、質問を含まない画像＋tool-use trajectory側のstop-gradient表現を整合する項。
- **L_NextLat**: 現在hidden stateと次token embeddingから次hidden stateを予測し、実際の次stateとの距離および凍結LM head経由の予測損失で学習する項。

推論時にはpredictor slotsや追加head、明示的tool callを使わず通常VLMとして動作する構成が示されている。

**DC-Mで検証する仮説:** 既知・再現可能な視覚処理や定型メモリ操作について、処理軌跡そのものを毎回toolとして呼び出さず、入力から有用な潜在表現を直接予測できる可能性がある。ただし、embedding lossの改善は下流の認識・判断精度を保証しない。PEARLの公開実験はQwen-VL系であり、DC-Mのsingle shared GRUへ直接移植できるとは限らない。

## 2. 現在のDC-M資産・不足

| 既存資産 | 現状と用途 |
|---|---|
| **TinyCharGRU.forward_image_tokens()** | visual patchを同じGRUへ入れ、structured targetを学ぶ経路 |
| **src/foundations/graphics/scene_graph.py** | SceneGraphの構造化表現 |
| **src/ai/native/visual_training.py** | visual structured training候補 |
| **src/ai/native/tool_demo_dataset.py** | tool_selectionとtool_interpretationを分けたsynthetic tool dataset v3 |
| **src/foundations/memory/demo_snapshots.py** | verified trace由来のdemonstration snapshot基盤 |
| **src/foundations/execution/trace_store.py** | request / proposal / host decision / result / verifier / evidence / resource trace |
| **src/foundations/memory/workbench_tools.py** | typed Workbench search/readとread-only MemoryCompute |

不足しているもの:
- tool-demo v3は現状主に計算・Workbench・MemoryCompute・Python helpであり、PEARLの主対象であるcrop/box/highlight等の画像軌跡を十分に含まない。
- 追跡可能な大規模multimodal tool-use trajectoryと独立holdoutは未整備。
- PEARL型predictor/target alignmentはTinyCharGRUへ未接続。
- 既存のvisual structured smokeは広範な視覚能力の証明ではない。

## 3. 個別実施予定

### PEA0 — 対象タスクを限定
- 最初は決定的に再現できる画像処理タスクに限定する（例: 既知regionのcrop、box/contour抽出、SceneGraph構造予測）。
- 外部の画像処理toolが必要な課題は、実際に使えるtoolとライセンスを確認してから対象に入れる。
- 時刻・検索・外部DBの最新値など、鮮度が必要な情報を内部化対象にしない。
- 既存SceneGraph v2とsynthetic structured supervisionを再利用し、重複する視覚schemaを増やさない。

**完了条件:** 入力・実行軌跡・教師embedding・独立評価値の関係が定義され、すべてのサンプルにsource/license/hashが付く。

### PEA1 — Expert trajectory corpus
各サンプルに最低限以下を保持する。
- 元画像/入力と質問、画像前処理revision
- 実際のtool operation・引数・順序
- tool output（crop画像、box、mask、region情報等）
- 出力を検証したevaluatorとevidence
- target encoder / checkpoint / representation schema identity
- train/valid/test splitとproblem/source-family ID
- 失敗・未確定・tool不要のケース

既存tool_demo v3はデータ構造・split生成の参考として使用するが、画像trajectoryを含むと偽装しない。ツール結果はmodel self-ratingではなくhost/evaluator由来のみを教師にする。

**完了条件:** family leakageがなく、データを再生成しても同じmanifest/hashが得られ、未検証trajectoryが学習対象へ混入しない。

### PEA2 — Predictive Embedding candidate
- shared GRUから入力表現を作る経路と、trajectory側のtarget表現経路を独立に定義する。
- target側はstop-gradientで固定し、predictorがtarget encoderを容易に崩すことを防ぐ。
- [PRED]相当のlearnable query slotsは、ByteTokenizerのspecial token追加を必須にせず、tensor上の追加slotとして候補化する。
- **L_VLM**、**L_JEPA**、**L_NextLat**を別々に記録し、係数や距離関数を一度に変更しない。
- 次state prediction headはcandidate-onlyにし、通常生成headや既存checkpointを変更しない。
- predictor/targetのshape・mask・gradient・padding・multimodal position整合性を検証する。

**完了条件:** loss項ごとのgradient経路を確認し、collapse・trivial alignment・target leakageを検出する診断がある。

### PEA3 — Inference-time internalization
- 既知・閉世界の対象タスクだけで、toolを呼ばないlatent prediction経路を比較する。
- 直接tool実行とPEARL型predictive embeddingの両方を残し、入力分布外・曖昧・低信頼・外部freshness依存ならtool経路へ戻す。
- 安全なread-only処理から始め、ファイル書込・コマンド実行・Remote actionを内部化や省略で許可しない。

**完了条件:** 明示的tool pathと比較して、下流accuracy・失敗種別・校正・latency・資源量が評価され、内部化適用範囲が明文化される。

### PEA4 — 採用判断
- embedding alignmentだけで昇格しない。SceneGraph exact match / relation consistency / region localizationなど、直接観測できる下流metricを必須にする。
- SFT-only、reconstruction-based latent baseline、PEARL-style predictorをmatched data/compute条件で比較する。
- holdoutで改善しない場合はpredictorを不採用にし、既存tool実行経路を維持する。

## 4. 非目標・禁止する短絡

- PEARLを汎用tool execution engineとして使わない。
- 最新のWeb情報や外部DBを内部予測で代用しない。
- crop/box等の専門tool結果を、根拠のない自己生成ラベルで置き換えない。
- embedding距離の低下だけを「視覚推論の改善」としない。
- Qwen-VLの巨大なvision architectureやLoRA構成を、single shared GRUのDC-Mへ機械的に移植しない。

## 5. 共通ゲート・成果物

P1共通provenance/holdout/resume/checkpoint gatesに加え、画像・trajectory各artifactのlicenseと保存・変換・派生データ条件を確認する。モデル重み、画像、latent tensors、trajectoryはGitへ大量投入せず、run-specific artifact storeとmanifestで追跡する。

成果物案:
- dataset: **data/curriculum/pearl_trajectory_***
- run: **learning/experiments/pearl_predictive_***
- candidate predictor/target: **learning/candidates/**
- manifest: source, tool, image preprocessing, target model, evaluator, split, hash, resource metadata
- 評価: 下流品質、latent collapse、tool-call reduction、latency、memory、resource costs

## 6. 研究上の根拠・参照

- Paper: https://openreview.net/forum?id=E44oGC9FRV
- Code: https://github.com/Ashutosh-Adhikari/pearl
- Repository READMEはL_VLM / L_JEPA / L_NextLatと、stop-gradient target representation、inference時にtoolを呼ばない構成を説明する。
- 公開実装のLICENSEはApache-2.0。データ・モデル・依存する上流素材の個別ライセンスは別に確認する。
- DC-M visual path: **src/ai/native/model.py**, **src/ai/native/visual_training.py**, **docs/ACTIVE_PATH.md**。

**状態:** 予定のみ。trajectory corpus作成・tool追加・学習・推論切替は未実施。
