# DC-M01 候補・予定追加メモ（2026-12-17）

> Status: RESEARCH CANDIDATES ONLY / PLAN ONLY
> Authority: Candidate register addition. This document does not unfreeze the project, alter the master implementation order, change `EXECUTION_QUEUE.md`, or authorize implementation.

本ファイルは、2026-12-17 に提案された KV 割り当て基盤、AR 型ハイブリッド構築、および研究候補群を、既存の候補レジストリ構造（`docs/candidates/_registry/`）に沿って記録する追加メモである。

- プロジェクトは凍結状態のままとする。本追加は凍結解除ではない。
- ここに挙げる項目はすべて候補・予定追加であり、採用・実装・優先順位の確定ではない。
- 現行リポジトリの正本（2026-12-10 決定: HMDLM 単独化、NCM/HDLM 退役、双方向 HMDLM では causal K/V 再利用なし）と衝突する前提を含む項目は、昇格前に正本との照合・書き換え判断を必須とする。特に SDAR / Bolmo 前提の議論はリポジトリ内未反映であり、本メモでは「比較・組み替え案」としてのみ扱う。
- 昇格条件は既存レジストリの promotion gates に従う: matched baseline、出典・ライセンス・利用条件の確認、タスク品質と長文脈検索の検証、メモリ・レイテンシ実測、失敗・rollback 分析、明示的なアーキテクチャ互換性確認。

## 1. KV 割り当て基盤（TierKV / KVDrive 比較と OS 的実装案）

提案: TieredKV と KVDrive を比較し、KV 割り当て基盤を OS 的な物として実装できるか検討する。

名称の訂正: LLM の KV キャッシュ文脈で KVDrive と比較になる実体は **TierKV**（Predictive Multi-Tier KV Caching、モバイル向け）である。ストレージ向け TieredKV や分散 KV vault の tierkv とは別物として区別する。

| 軸 | TierKV | KVDrive |
|---|---|---|
| 対象 | オンデバイス（モバイル SoC）、単一端末の RAM 制約 | サーバー／長文脈推論、GPU 予算制約 |
| 階層 | exact FP16 / 低ランク SVD 圧縮 / flash offload。表現形式まで変える | HBM / host DRAM / SSD。基本は配置場所を変える |
| 割当タイミング | prefill 前に将来需要を予測して境界と層別 rank を事前決定 | decode 中に動的。critical entry の sliding window を保持し差分だけ更新 |
| eviction | 予測的割当が主 | lookahead eviction（再利用見込みを残す） |
| 転送・実行 | split-path 実行で再構成と I/O を critical path から外す | Selection / Fetching / Computation 分離（SFC）で I/O と計算を重ねる |
| 精度 | 圧縮・offload で微小劣化を許容 | 精度維持を主張 |

判定案: 両者は競合ではなく直交する。表現決定は TierKV 型、配置・転送は KVDrive 型、保持判断は TRIM-KV / LKV 型、と役割分離する。既存レジストリの「Do not collapse these candidates into one KV manager」という境界を維持し、二重 eviction を禁止する。

OS 的実装の可否: 可能。部品は既に実在する（PagedAttention = ページングと block table、KVDrive / TierKV = 階層配置・eviction・転送スケジューリング）。DC-M 固有の追加価値は汎用 OS の再発明ではなく、次を 1 つの割当ポリシーに束ねる薄い層に置く。

1. block table を正本にする: 論理 block ID → {階層、表現形式、hash、参照数、効用スコア、来歴}。モデル本体は物理配置を知らない。
2. exact 層と近似層を型で分ける: exact が必要な範囲（例: 確定済み prefix / 終了 block）に近似表現を昇格させない。近似（低ランク・量子化・再計算省略）は許容範囲内だけに限定する。
3. 割当ポリシーを 3 段に分ける: 表現決定（TierKV 型）→ 配置・転送（KVDrive 型）→ 保持判断（TRIM-KV / LKV 型）。選別軸は 1 箇所に寄せる。
4. フォールト処理を期限付きにする: fetch が間に合わなければ再計算か保守的固定設定へ落とし、生成全体を止めない。
5. 評価機ゲートと接続する: どの block 表現・圧縮率で生成したかを manifest に残し、承認済み構成だけを checkpoint 昇格対象にする。

未検証: TierKV の SVD 圧縮が日本語・patch 単位で精度を保つか、KVDrive 型転送が端末（非 HBM 環境）で効くか、block 粒度とページ粒度を一致させられるか。ページ粒度が細かいほど表引きと転送単位が細切れになるため、汎用 KV OS ではなく DC-M の block 境界に合わせた薄い割当層にすることを費用対効果の分岐点とする。

## 2. FlashSandwich / AR 型ハイブリッド構築案

提案: FlashSandwich で AR 型にしてハイブリッド構築することで、DC-M 実装で組み込める改善範囲を増やし、AR の KV 利用等も組み込む。

特定状況: **FlashSandwich は正式名称・出典を特定できていない（保留）**。近い実体は Sandwich Transformer（attention 層を下、FFN 層を上に寄せる再配置）だが、AR / diffusion ハイブリッドそのものではない。正式出典が特定できれば再判定する。Sandwich 型層配置が実体なら、継承モデルへ後付けできる変更ではなく自前 backbone 前提の設計選択になる点に注意する。

方向性自体の評価案: AR 型に寄せるほど、使える既存改善部品は増える。

- AR の KV 生態系（PagedAttention、prefix 共有、eviction、offload、prefetch、投機的デコード）が全面利用可能になる。block 拡散（SDAR 型）でも確定済み範囲は exact KV に乗るが、純 AR なら現在位置まで全域が exact になる。
- 学習取り込みと生成の乖離が消え、変換適応（mask、NELBO、block-causal 適応）の不確実性が無くなる。
- 評価・検証部品（VSI、VeryTrace、Lean 証明書、報酬ゲート）は生成方式に依存せず残り、AR 生成 trace の方が step 単位検証と相性が良い。
- 代償: 並列生成の速度利益、双方向文脈利用、任意順序 infill・再編集を失う。byte 化（Bolmo 型）の非因果境界予測との衝突は AR 化しても消えない。

MDLM から離れた場合に捨てる箇所（段階別）:

- block 拡散化で既に捨てる／格下げするもの: 全系列双方向 denoise、任意順序 infill・再編集、HMDLM 優先度ラベル機構を本流に置く設計（後付け ablation へ）、近似 KV を全体に使う前提。
- さらに純 AR 型へ寄せた場合に追加で捨てるもの: block 内並列 denoise と信頼度ベース unmasking 確定、mask token embedding、mask 率スケジュール、NELBO 目的関数、block サイズ調整による速度・品質トレードオフの自由度。
- 捨てずに残るもの: 評価機・報酬ゲートと検証部品、GraphPlan、semantic span sidecar、declared segmenter、byte 化（順序は AR 継承 → byte 化）、KV 割当基盤（exact 層が全域化して単純になる）、LoRA 系適応、データ承認・provenance ゲート。

要するに代償は主に生成方式の自由度であり、host 側基盤（評価・計画・境界・来歴）はほぼ無傷、という整理を候補として記録する。現行正本（HMDLM 単独化）との関係は未照合であり、本メモは正本を書き換えない。

## 3. 候補追加一覧（2026-12-17 提案分）

判定区分は候補整理のための暫定区分であり、採用決定ではない。数値は要旨・検索ベースで原文全読は未実施。

### 3.1 計算配分・長文脈・推論基盤

- **TaH (Think-at-Hard)** — ablation 候補（計算配分）。軽量 decider が誤りそうな token だけに latent iteration を発火させる選択的反復。decider は「追加計算を許すか」のゲート部品として切り出せる。block 内 denoise 反復との二重反復、exact KV との相互作用は未検証。
- **PSC (Phase Shift Calibration)** — 併用候補（長文脈時のみ）。RoPE 周波数 rescale の校正モジュール。文脈拡張が本流化した時点で優先度が上がる。patch 位置への読み替え、block 位置との相互作用は未検証。
- **FlashSandwich** — 保留（特定不可）。第 2 節参照。出典特定が再判定前提。
- **Asynchronous KV Cache Prefetching** — 併用候補（推論基盤側、優先度低）。decode 中の空き帯域で次 KV block を非同期 prefetch する。前提が Hopper 級 GPU + vLLM 系であり、端末実行とは実行環境が違う。既存 KV 候補群とは「何を残すか／どこに置くか」対「いつ運ぶか」で役割が分かれる。

### 3.2 適応・記憶

- **LoRA+** — 採用候補（適応既定）。A / B で学習率を分離するだけで構造・推論経路は通常 LoRA と同一。継承 AR の SFT・変換後適応の既定に rsLoRA とセットで置く案。生成方式変換そのものの代替にはならない。
- **LoRA-GA** — ablation 候補（優先度高）。full 勾配の主方向で A / B を初期化する。初期化 batch の分布（mask 率・block サイズ等）を本学習と一致させること、初期化データ範囲の来歴記録、残差側の置換による開始時モデル一致が条件。PiSSA とは対照関係。
- **MemGen** — ablation 候補（来歴条件付き）。memory trigger と memory weaver の 2 adapter で暗黙的記憶を latent token 列へ再構成する。持続メモリ設計と直結するが、読めない latent token は検証可能性と衝突するため、trigger の判定部品化と weaver 出力への来歴・検証信号付与を条件とする。既存の会話 snapshot 検索とは役割が違い併用可能だが、二重記憶の整合管理が要る。
- **retroactive interference** — 実装候補としては対象外。手法名ではなく現象であり、持続メモリ・継続学習の評価軸（干渉耐性テスト項目）として評価機側へ取り込む置き場とする。MemGen 等の記憶候補はこの軸で測る。

### 3.3 潜在推論・整合性・データ選択・作業記憶

- **LT-Tuning (Latent Thoughts Tuning)** — ablation 候補（潜在推論群）。明示 CoT を連続潜在トークンへ置き換える。語彙埋め込み空間前提のため byte 化後は patch 埋め込み空間への置換設計が要り、潜在トークン挿入は固定 block・exact KV と競合する。CODI / SELR と択一に近い。
- **CODI** — ablation 優先（潜在推論群の本命候補）。同一モデル内自己蒸留で CoT を連続空間へ圧縮する。外部教師出力を学習データ化しない点で学習混入防止方針と衝突しにくいが、過程検証（VSI / VeryTrace / Lean）と競合するため、高価値推論では明示 CoT を残し低リスク・高頻度推論の高速経路に限定する線引きが前提。
- **CLARity** — 併用候補（評価機・報酬ゲート側）。表記は CLARity。「推論が支持する答えと最終回答の一致」だけを判定する整合性報酬。判定器は host 側に置く。MCQ 前提であり自由記述への拡張は未検証。ACRE-A と目的が重なるため整合性信号は 1 系統に寄せる。
- **RAISE** — ablation 候補（SFT データ選択）。学習状態に応じて指示データを動的選択する。selector 自体の学習コストが報告数値の外側にある点、検証性能を報酬にすることによる評価機ゲート過適合の回避（検証セットと最終評価セットの分離）が条件。
- **ACRE** — 同名 2 件あり要特定。ACRE-A（Answer-Consistent RL、選択肢シャッフルによる整合性検査）は併用候補（評価機側、決定論的検査）。ACRE-B（Query-Guided Activation Refilling、2 層 KV キャッシュ）は KV 候補群へ回す保留。どちらを意図したか特定が再判定前提。
- **SELR** — ablation / 部品併用候補。潜在推論に自己翻訳（説明）損失を付ける。翻訳文は潜在状態についての証拠であって真の推論過程の保証ではないため、合格根拠にはせず異常検知・監査補助までとする。CODI を本命にするなら翻訳損失の部品だけ切り取る形が費用対効果に合う。
- **Self-Notes** — 併用候補（明示作業記憶）。入力途中でメモを挟む機構。明示テキストのため semantic span sidecar・GraphPlan・持続メモリと接続でき過程が消えないが、AR 逐次読み前提であり block 拡散生成の本流には入らない。AR 学習取り込み側・host 側オーケストレーションに置く。

### 3.4 CoT 長・効率・内在化・supertoken

- **Step Entropy** — 併用候補（診断信号として）。step の token entropy 和を情報貢献度とみなす。圧縮そのものより「entropy が冗長性の安い検出器になる」点が価値であり、評価機・報酬ゲート側の信号として置く。低 entropy = 冗長の仮説は数学推論での実測であり、日本語・対話系と block 並列生成への移植は未検証。
- **LASER-D** — ablation 優先（長さ報酬の代表候補）。目標長に対する step 関数型長さ報酬で、難易度に応じて目標を動的調整する。既存のレイテンシ倍率契約と二重に長さ圧力をかけると過圧縮になるため、択一か片方を弱める調整が必須。
- **DeepCompress** — ablation 候補（LASER-D との択一対照）。Simple / Hard の双方向長さ報酬。group rollout 前提で標本コストが高く、小規模資源では正答率推定の分散が問題になる。長さ報酬は LASER-D / DeepCompress / CARE 等から代表 1 件に絞り、他は対照へ落とす。
- **Masked Self-Distillation** — 併用候補（評価機との緊張を明記）。明示 CoT を内部計算へ移す内在化。過程検証の対象が消える代償があるため、内在化は易問・定型処理に限定し、検証が要る高価値 trace は明示 CoT を残す線引きが前提条件。CODI / LT-Tuning と内在化群として一括判定する。
- **Shorthand for Thought** — 保留〜対照。頻出定型句を supertoken 化して trace を短くする。語彙を増やす方向であり byte 化（語彙を捨てて byte + patch）と正反対のため、byte 化を採るなら対象外、subword 継承のままなら ablation 候補、という条件付き項目。日本語での効きは未検証。
- **Faster Superword Tokenization** — 対象外寄り保留（部品としては使える）。手法そのものではなく superword tokenizer 学習の高速化道具。byte 化路線では出番がなく、tokenizer 自前学習時の実装部品として 1 行残す位置付け。Shorthand for Thought の supertoken 採掘工程とは重なる。

## 4. Mamba + Transformer ハイブリッドと LoRA

提案: Mamba と Transformer を組み合わせた LoRA 実装の有無と、大規模モデルでの向き不向きを候補として記録する。

- 実装はある。ただし専用の新 LoRA ではなく、ハイブリッドモデルの両側にある線形射影（Attention 側 q/k/v/o_proj、MLP、Mamba 側 in_proj / out_proj 等）へ通常 LoRA を挿す形が実用化されている（Zamba2、Jamba、Hymba、Nemotron 系ハイブリッドの QLoRA 実例）。
- 効くのは入口と出口の射影であり、SSM 本体（状態遷移パラメータ）に直接 LoRA を挿すと劣化するという系統的検証がある。SSM 本体は疎更新（SDT 型）か通常学習、射影層は LoRA、という分担を既存知見として記録する。融合カーネルが out_proj を直接参照する実装では PEFT 側が target をブロックする場合があるため、out_proj は対応確認後に足す。
- 大規模モデルでは、純 Transformer でも純 Mamba でもなく Mamba 主体 + 少量 Attention のハイブリッドが現在の収束点とされる。Attention を 1〜2 割残すと正確な想起・コピーの弱点がほぼ消え、KV と decode コストの大半は Mamba 側で削減できる、という同条件比較・大規模実例の報告がある。
- DC-M への含意: block 内 denoise は双方向参照が前提であり、因果方向の再帰である Mamba scan とは素直に接続できない。ハイブリッド + LoRA の実績は因果 AR 生成での話であり、そのまま block 拡散へ移植できない。Mamba が生きる場所は H-Net 実験用、または clean prefix 側の圧縮エンコーダのような因果処理で完結する部品に限る案を記録する。現行正本の all-Attention 方針とは未照合。
- 未検証: Mamba-3 世代での同条件大規模比較、block 拡散と SSM の接続実績、日本語タスクでのハイブリッド比率の最適値。NVIDIA 系の専用回路・融合カーネル依存と汎用ハードウェアでの扱い可否は別途確認対象とする。

## 5. 取り扱いルール（本追加分）

- 上記はすべて研究・比較候補であり、実装済み・採用済みとして扱わない。
- 本追加は実装順序・優先度・現行正本の変更を意味しない。凍結状態も変更しない。
- 重複する群（潜在推論群、長さ報酬群、整合性報酬群、supertoken 群）は代表 1〜2 件を ablation に残し、他は対照表記へ落とす。全部を並べて入れない。
- 特定不可・同名競合の項目（FlashSandwich、ACRE）は出典・正式名称の特定を再判定前提とし、特定できない間は保留のままにする。
- 実装予定へ昇格させる場合は、既存計画との重複・矛盾・依存関係・実証根拠を照合し、必要性が確認できた項目だけを正本へ反映する。
