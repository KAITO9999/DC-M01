# DC-M 予定表・機構別整理ビュー（2026-12-17）

更新日: 2026-12-17 (JST)  
ステータス: **整理用ビュー（参照専用）** — 既存正本・実装順序・優先度を変更するものではありません。2026-12-17夜、Muse側判断材料（候補の想定環境別区分け）を本ビューのツリー構造・判断基準へ統合済み（別ファイルの結合ではなく、配置・ラベル・状態の付与として取り込み）。候補の採用・実装開始の決定ではありません。同夜、現在構成での絞り込み（中核12件・ablation・対照・保留除外・順序・環境別優位・昇格ゲート、候補72行の行き先一覧）を第4節として全部書きで追加済み。

## 元資料
- 全体実装計画・正本: `docs/plans/_master/2026-11-13_master-implementation-plan.md`
- 実行キュー: `docs/plans/_master/EXECUTION_QUEUE.md`
- HMDLM統合計画: `docs/plans/research/P1_representation/2026-12-09_hmdlm-integration.md`
- 最新候補メモ（2026-12-17）: `docs/candidates/_registry/2026-12-17_kv-ar-hybrid-candidate-additions.md`
- 判断材料（2026-12-17統合元）: `docs/candidates/_registry/2026-12-17_candidates-by-environment.md`（候補72行の想定環境別区分け。詳細な適応可否の理由はそちら、予定表上の配置・フェーズ・状態は本ビューが正）

---

## ラベル凡例

### 適応可能機構ラベル
- `[MASK拡散]` マスク拡散（双方向・離散トークン復元）
- `[ノイズ拡散]` ノイズ拡散（連続空間・画像/動画/3D等の生成）
- `[自己回帰]` 自己回帰（AR・因果方向逐次生成・KV再利用）
- `[T&M混合]` Transformer & Mamba 混合化（ハイブリッド構成）
- `[Mamba/SSM]` Mamba / その他 SSM（状態空間モデル）
- `[Transformer]` Transformer（Attention 主体の汎用バックボーン）
- `[共通基盤]` 機構非依存（契約・記憶・資源・評価機・分離実行）

### 状態ラベル
- `【正本】` 現行計画の確定ルート／必須ゲート
- `【候補】` 研究・比較・置換候補（未採用・要ablation）
- `【並行/任意】` 主経路を止めない並行開発・任意利用
- `【履歴/退役】` 旧設計（現行実装・合成対象外）

### 統合時の判断基準（判断材料の読み替え）
判断材料側の印は、本ビューでは次のように読み替えて配置します。印そのものは採用判定ではありません。

- `● そのまま適応可` → 該当フェーズへ `【候補】` として置く（前提が合う）
- `○ 条件付き` → 条件（置き場所の限定・部品のみ・追加設計）を明記して `【候補】` として置く
- `△ 考え方だけ転用` → 原則・診断方法のみを `【並行/任意】` または対照として置く
- `－ 接点薄い／使えない` → 保留・対象外として明記のみ行い、実装対象にしない（例: VIS / FlashSandwich は出典特定まで保留）

機構ラベルの対応: 判断材料の「LLM想定」は、モデル周辺（データ・評価・計画・報酬）なら `[共通基盤]`、逐次生成そのものを前提にするなら `[自己回帰]` と分けて付けます。「MASK拡散」にはSDAR（確定済みblockは因果・現在block内だけ双方向）を含み、KV系は確定済みblock側に限って適応可とします。因果SSM／再帰層は双方向denoise本体へ直接混ぜず、確定済み文脈の圧縮・長文脈・記憶の部品として置きます。

フェーズ配置の目安: データ・評価ゲートはP1（＋P7統合評価）、計画・オーケストレーションはP0〜P0.5、生成方式（潜在推論・長さ報酬・整合性）はP1／P4、記憶・状態はP3〜P4、視覚はP2、MoE・計算配分・再帰層配分はP5、KV・推論基盤はP6。

---

## 1. 依存関係ツリー（実行順序・ゲート基準）

現行正本の第4節ツリーをベースに、日本語化と適応可能機構ラベルを付与した全体構造です。

```text
P0 共通アクション契約・検証済みトレース・論理Virtual Linux方針 【正本】[共通基盤]
 │  ├─ 書き込み遮断（write barrier）／GraphPlan＋LLMCompiler＋P-ReAct 【正本】[共通基盤]
 │  ├─ 計画・オーケストレーション候補: Deterministic Intelligence Orchestration（原則）／OctaMind／VIC-HTN／DSL／DLBP／ReFlect 【候補】[共通基盤]、Adaptive Orchestration／SPL 【候補・条件付き】[共通基盤]、Learning to Deliberate 【並行/任意・対照】[共通基盤]（host所有と衝突）
 │  └─ ※現行TinyCharGRUのプロトコル語彙不足を解消する候補設計を含む [自己回帰/履歴]
 │
 └── P0.5 ピアスロット実行基盤・占有コスト管理・型付き受信箱 【正本】[共通基盤]
      │   ON/OFFメモ帳（旧予定表）・タイマー・不変スナップショット
      │
      ├── P1 共通データ・ホールドアウト・再現可能学習ゲート 【正本】[共通基盤]
      │    │   出典/ライセンス/来歴確認・系列分割・ハッシュ固定・ロールバック
      │    │   （候補データ: OLMo系、SQuAD v2、日英蒸留データ 等）
      │    ├─ データ基盤候補: Common Corpus（来歴明示・日本語補完必須）／mOSCAR（多言語・優先度低） 【候補】[共通基盤]
      │    ├─ SFTデータ選択候補: RAISE 【候補・条件付き】[共通基盤][自己回帰]（選別役の学習コストと評価過適合回避が条件）
      │    ├─ 評価・検証・過程報酬候補: VPRM原則／VSI／VeriCoT／VeryTrace／SymDiag／CPUNeSy／FAPO 【候補】[共通基盤]、EBM-RL／Swiss-Knife／VSRM 【候補・条件付き】[共通基盤]（単一スカラーへ潰さず信号を分けて残す）
      │    │
      │    ├── P1 コード学習カリキュラム（Stage A〜D） 【正本】[自己回帰][Transformer][MASK拡散]
      │    │    ├─ 比較基線: Byte/BPE/AR、Fast BLT/BLT-S(k=16)、継承AR＋LoRA+ [自己回帰][Transformer]
      │    │    ├─ 適応候補: LoRA+／rsLoRA（適応既定候補）・LoRA-GA（優先ablation） 【候補】[自己回帰][Transformer][T&M混合][Mamba/SSM]（生成方式変換そのものの代替にはしない）
      │    │    └─ 語彙・系列長候補: Shorthand for Thought／Faster Superword Tokenization 【候補・条件付き】[自己回帰][Transformer]（byte化路線とは方向が逆のため条件付き）
      │    │
      │    └── P1-HMDLM 階層型マスク拡散言語モデル 【正本】[MASK拡散][Transformer]
      │         │  結合吸収マスク → 階層予測ヘッド → トークン予測ヘッド → 逆サンプラー
      │         │  （旧P1-NCM Residual-VQ・HDLM/HC-DLM/H-CDLM一括検証は置換済み 【履歴/退役】）
      │         ├─ バックボーン差替候補: DiffuMamba-H 【候補】[MASK拡散][T&M混合]
      │         ├─ 破損率/スケール制御方針・ProSeCo自己修正 【候補】[MASK拡散]
      │         ├─ 量子化・表現比較候補: BSQ / LGQ / LFQ 【候補】[MASK拡散][Transformer]
      │         ├─ 推論/修正/制約候補: GTE / DC-Leap / PURL / ASRD / Rider / LAVE 【候補】[MASK拡散]
      │         ├─ MoEルーティング候補: OT-Route / MAR / STAR / CoRM 【候補】[MASK拡散][Transformer]
      │         ├─ ブロック拡散/AR比較案（2026-12-17追加） 【候補】[自己回帰][MASK拡散]
      │         ├─ SDAR（block間因果・block内双方向、確定済みblockはexact KV） 【候補】[MASK拡散][自己回帰][Transformer]
      │         ├─ Attention選別・疎化候補: DTRNet／ASEntmax／Intrinsically Interpretable Attention via Sparse Post-Training 【候補・条件付き】[MASK拡散][Transformer]（純SSMには入らない。監査用途含む）
      │         ├─ 潜在推論・内在化候補: CODI／LT-Tuning／SELR／Masked Self-Distillation 【候補・条件付き】[自己回帰][MASK拡散]（過程検証と競合するため易問・高速経路に限定）
      │         └─ 適応推論予算（Instant〜Plen）・Neuralese翻訳・評価機連携 【候補】[共通基盤]
      │
      └── P2 視覚・構造化学習（共有GRU接続・SceneGraph・合成カリキュラム） 【正本】[ノイズ拡散][Transformer]
           │  ├─ ※P0/P1完了を待たず並行開発可 【並行/任意】
           │  ├─ 2D/2.5D/3D・動画生成計画（DiffuPlanメディア計画段階） 【候補】[ノイズ拡散]
           │  ├─ PEARL予測埋め込み（PEA0は並行可、PEA1以降はP2品質後） 【候補】[ノイズ拡散][Transformer]
           │  └─ 視覚ルーティング候補: FastFocus／LookZoom／LookWise 【並行/任意・原則転用】[共通基盤]、VIS 【保留・特定不可】
           │
           └── P3 Effective Neuron ↔ Native状態ブリッジ（完全保存/復元・ロールバック） 【正本】[共通基盤][Mamba/SSM][Transformer]
                │  ├─ 外部AR(Qwen/llama.cpp)内部KV/GDN状態は不透明扱い [自己回帰][T&M混合]
                │  ├─ 独立高優先トラック: cuVS / RobustiQ / VBLQ（ベクトル互換層） 【並行/任意】[共通基盤]
                │  ├─ 記憶候補: MemGen 【候補・条件付き】[自己回帰][Transformer][Mamba/SSM]（読めない潜在表現は検証可能性と衝突）、Self-Notes 【候補】[共通基盤][自己回帰]（学習取り込み側／host側）
                │  └─ 評価軸: retroactive interference 【候補・評価軸】[共通基盤]（手法ではなく干渉現象。持続メモリの干渉耐性テストとして）
                │
                └── P4 自然言語理解・意味分解・デモ学習スナップショット 【正本】[MASK拡散][自己回帰][Transformer]
                     │  ├─ ※採用済みHMDLMは任意利用（未通過候補は必須依存にしない）
                     │  ├─ 並行研究: H-Net 動的構造チャンク化 ↔ HMDLM相互運用 【並行/任意】[Mamba/SSM][Transformer][MASK拡散]
                     │  ├─ 知識境界・較正: CRaFT / DTA / CaRL / KARL / SR-RAG 【候補】[共通基盤][自己回帰][MASK拡散]
                     │  ├─ 明示的読み書き記憶: MemLLM / MemGen 【候補】[自己回帰][Transformer]
                     │  ├─ 継続学習・SSM記憶候補: LAMB / HMM / SparseSSM / Inf-SSM / Mamba-CL 【候補】[Mamba/SSM]
                     │  ├─ 整合性・診断候補: CLARity／ACRE-A（整合性検査）／Step Entropy（冗長性検出） 【候補】[共通基盤][自己回帰]（判定役はhost側）
                     │  └─ 長さ・報酬候補（代表1件に絞る）: LASER-D／DeepCompress／CARE／DECS／Discounted RL、GracefulRL／RLVP／xRouter 【候補】[共通基盤][自己回帰]（既存レイテンシ倍率契約と二重圧力をかけない）
                     │
                     └── P5 動的活性化・トポロジー学習・MoEアブレーション 【正本】[Transformer][T&M混合][Mamba/SSM]
                          │  ├─ 再帰層候補: GDN-2（主体候補）／KDA（実績参照・対照）／GDN／Mamba-2（実運用主力）／Mamba-3（状態遷移・推論効率の補完）／RWKV-7（端末・状態保存部品） 【候補】[Mamba/SSM][T&M混合]
                          │  ├─ 配分候補: 再帰層70%＋Attention 30%の配分 【候補】[T&M混合]（品質と効率の均衡点として実証範囲。純SSM／純Transformerには適用しない）
                          │  ├─ 計算配分候補: MoDES／p-MoD／PoLar／System-1.5 Reasoning 【候補・条件付き】[Transformer][T&M混合]、Adaptive GoGI-Skip 【候補】[共通基盤]（学習データ圧縮として）
                          │  └─ 適応候補: Mamba＋TransformerへのLoRA 【候補】[T&M混合][Mamba/SSM][Transformer]（入口・出口の射影中心、SSM本体へ直接挿さない）
                          │
                          └── DC-M v1.0 全体構造整理・復元・回帰ゲート（一度目の完成） 【正本】[共通基盤]
                               │  （パラメータ目標: 20M初期 → 350M主要到達 → 1B上限）
                               │
                               └── P6 物理配置・バックエンド実行・OS強制隔離 【正本】[共通基盤]
                                    │  ├─ PyTorch + NumPy + StarPU/DARTS（Burnは履歴参照化） 【正本/履歴】
                                    │  ├─ KV割当層候補: TierKV(表現) → KVDrive(配置/転送) → TRIM-KV/LKV(保持) 【候補】[自己回帰][Transformer]
                                    │  ├─ KV割り当て基盤（OS的な薄い層） 【候補・条件付き】[自己回帰][Transformer][MASK拡散]（block表を正本にexact／近似を型で分ける。MASK拡散は確定済みblock側限定）
                                    │  ├─ 推論基盤候補: Asynchronous KV Cache Prefetching／ACRE-B（二層KV） 【候補・条件付き】[自己回帰][Transformer]（サーバーGPU前提／KVがある環境向け）
                                    │  └─ 長文脈・計算配分候補: PSC／TaH 【候補・条件付き】[Transformer][自己回帰]（RoPE前提／block内反復との二重反復に注意）
                                    │  └─ 任意コード実行はOS隔離＋90%ベンチマーク通過が必須
                                    │
                                    └── P7 統合評価・リリースゲート 【正本】[共通基盤]
```

### 依存関係の境界ルール
- **機構と依存の分離**: どのモデル機構（拡散・AR・SSM等）を選ぶかにかかわらず、`P0 → P0.5 → P1共通ゲート → … → v1.0 → P6 → P7` のフェーズ順と、GraphPlan（実行状態正本）・TaskTree（工程正本）・評価機/承認ゲートは固定されます。
- **キャッシュの非互換境界**: 双方向 `HMDLM` では因果 `K/V` 再利用は不可。`R-KV` や `TierKV/KVDrive` は因果 AR 経路／確定済み prefix が前提です。

---

## 2. ベース機構別の構造整理（6分類）

### 2.1 MASK拡散（Masked Diffusion）
現行正本のテキスト生成主軸。双方向参照・任意位置編集・階層並列復元に強み。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **現行正本** | **HMDLM**（結合吸収マスク＋二段階逆拡散） | P1-HMDLM（唯一の階層マスク拡散正本） | P1〜P4。階層ヘッド・トークンヘッド分離、双方向RoPEバックボーン |
| **置換候補** | **ProSeCo**（漸進的自己修正） | P1 比較実験 | MDLM比で修正効果と損傷を分離測定 |
| **修正/制御** | **GTE**（生成後編集）／**DC-Leap**（下書き誘導デコード） | 研究候補（未実装） | 並列生成後の可視トークン修正・連続デコード高速化 |
| **制約付きDLM** | **PURL / ASRD / Rider / LAVE / Gram2Token** | 研究候補（23.14節） | 修正可能性・制約出力・アンカー復元の比較対象 |
| **量子化/表現** | **BSQ / LGQ / LFQ** | P1 比較候補（23.1節） | 同一テキスト条件での潜在量子化比較 |
| **比較基準** | **BLT-D**／**モデル制御破損率** | 独立比較・候補 | 単独学習済みチェックポイントで比較 |
| **退役/履歴** | **旧NCM Residual-VQ / HDLM・HC-DLM・H-CDLM一括検証** | 2026-12-09/10決定で退役 | 現行実装・合成対象外。履歴証跡のみ保持 |
| **ブロック拡散** | **SDAR**（block間因果・block内双方向） | P1 比較・組み替え候補 | 確定済みblockはexact KV、現在block内は再計算。穴埋め・全体編集は担当外 |
| **Attention選別・疎化** | **DTRNet / ASEntmax / Intrinsically Interpretable Attention via Sparse Post-Training** | P1 条件付き候補 | denoise対象の選別・疎attention・監査部品として読み替え。純SSMには入らない |
| **潜在推論（条件付き）** | **CODI / LT-Tuning / SELR / Masked Self-Distillation** | P1／P4 条件付き候補 | 並列生成ではstepの意味が変わる。過程検証と競合するため易問・高速経路に限定 |

### 2.2 ノイズ拡散（Noise / Continuous Diffusion）
連続空間のデノイジングを担う領域。テキスト主軸ではなく、主に視覚・マルチモーダル・メディア生成側へ分離配置。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **計画/基盤** | **DiffuPlan メディア計画（5モダリティ）** | P2 / 実行キューD-5 | 画像・2.5D/3D・アニメ・動画の生成計画（現在は計画専用・実行未接続） |
| **単一モデル目標** | **2D視覚・リアル/アニメ調3D・動画の時間表現** | P2〜350M主要到達目標（23.9節） | 色表現や3D/動画評価軸をテキストと分離 |
| **表現/予測候補** | **PEARL**（予測埋め込み） | P2 並行候補（PEA0は先行可） | PEA1以降はP2品質と画像ツール検証トレース成立後 |
| **適応注意** | テキスト側（HMDLM）の離散マスク拡散と混同しない | 境界ルール | 連続ノイズ拡散をテキスト離散トークンの正本に転用しない |
| **視覚ルーティング（原則転用）** | **FastFocus / LookZoom / LookWise** | P2 並行・原則転用 | 拡大再検証・視覚予算・信頼度で範囲を変える考え方のみ。視覚入力を採る判断が先 |
| **保留** | **VIS** | 保留・特定不可 | 正式名称・出典が特定できれば再判定 |
| **token単位候補の扱い** | 長さ報酬・supertoken・token選別・step報酬 | 原則転用のみ | 離散トークン前提のため連続表現向け再設計が必須。データ・評価・計画系は2.7参照 |

### 2.3 自己回帰（Autoregressive / AR）
逐次因果生成・既存エコシステム（PagedAttention・KVキャッシュ・投機的デコード・LoRA系）が最も成熟している機構。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **外部基準** | **Qwen3.5-0.8B / llama.cpp（IQ4_NL）** | 現行ARベースライン | CPU 4スレッド / MTPオフ設定で運用中（内部KV/GDNは不透明） |
| **比較・構築案** | **ARハイブリッド構築案**（2026-12-17メモ） | 研究・組み替え比較案 | 全域exact KV・学習/生成一致が利点。並列生成・双方向文脈は喪失 |
| **学習/適応** | **LoRA+ / rsLoRA**、**LoRA-GA** | 適応既定・優先ablation候補 | 継承ARのSFT・変換後適応向け |
| **KV割り当て層** | **TierKV / KVDrive / TRIM-KV / LKV / PagedAttention** | P6 推論基盤候補（2026-12-17） | 「表現決定 → 配置/転送 → 保持判断」に役割分離。二重eviction禁止 |
| **KV/RAG最適化** | **R-KV / CacheBlend / PolyKV / ForkKV / thaw / Async Prefetch** | 別系統AR推論候補 | 因果KV制御可能な経路限定（双方向HMDLMには非適用） |
| **潜在/長制御** | **CODI / LT-Tuning / SELR / LASER-D / DeepCompress / Self-Notes** | 潜在推論・長さ報酬候補 | 過程検証（VSI等）と競合するものは易問・高速経路に限定 |
| **データ/境界** | **RAISE / CLARity / ACRE-A / Step Entropy** | 評価機・SFTデータ選択候補 | 整合性報酬や冗長性検出として機構横断でも流用可 |
| **旧経路** | **TinyCharGRU（SFT / 26トークン語彙制限）** | 既存履歴・P0課題対象 | JSONプロトコル語彙不足のため置換候補設計中 |
| **KV割り当て基盤** | **KV割り当て基盤（OS的な薄い層）** | P6 条件付き候補 | block表正本・exact／近似の型分離・評価機manifest接続。汎用KV OSの再発明はしない |
| **推論基盤** | **Asynchronous KV Cache Prefetching / ACRE-B** | P6 条件付き候補 | 空き帯域での先読み／二層KV。サーバーGPU前提・KVがある環境向け |
| **長さ・内在化** | **Step Entropy / LASER-D / DeepCompress / Masked Self-Distillation** | P4 候補（代表1件） | 診断信号・段階的長さ報酬・双方向長さ報酬・内在化。既存契約と二重圧力をかけない |
| **語彙・系列長** | **Shorthand for Thought / Faster Superword Tokenization** | P1 条件付き候補 | 定型句のsupertoken化とその学習高速化。byte化路線では出番が薄い |

### 2.4 Transformer & Mamba 混合化（Hybrid）
Attention（正確な想起・コピー）と Mamba/SSM（省KV・高速逐次走査）を組み合わせる機構。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **拡散バックボーン** | **DiffuMamba-H** | P1-HMDLM 差替候補（23.15節） | HMDLMの階層ラベルと2ヘッドを維持し、バックボーンのみ差替比較 |
| **動的チャンク＋生成** | **H-Net（Mamba-3 SISO）× Transformer主網／HMDLM** | P4 並行研究トラック（22.1節） | 動的境界と階層ラベルは別軸。両方の単独基線通過後に合成検証 |
| **ARハイブリッド** | **Mamba主体＋少量Attention（1〜2割）＋LoRA** | 2026-12-17調査・比較案 | Attentionの`q/k/v/o_proj`とMambaの`in/out_proj`へ通常LoRA適用。SSM本体は疎更新/通常学習 |
| **外部ハイブリッド** | **Qwen3.5（GDN + KVハイブリッド）** | 外部推論ランタイム | 状態スナップショット（schema-v3）保存対象。内部構造制御は不可 |
| **未検証・注意点** | **block拡散 × 因果Mamba scan**／Android・Adreno可搬性 | 未検証ゲート | 因果再帰と双方向block denoiseは素直に接続できないためclean prefix等への限定案あり |
| **再帰層主体ハイブリッド** | **GDN-2主体＋少量Attention／再帰層70%＋Attention 30%の配分** | P5 候補 | 同条件比較でGDN-2が首位、70:30は均衡点として実証範囲。KDAは実績参照・対照 |
| **適応** | **Mamba＋TransformerへのLoRA** | P5 候補 | 両側の線形層へ通常LoRA。入口・出口の射影中心で、SSM本体へ直接挿さない |

### 2.5 Mamba / その他 SSM（状態空間モデル）
定数状態サイズによる長文脈・継続記憶・因果圧縮を担う機構。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **H-Net候補** | **Mamba-3 SISO** | 因果SSM第一候補（22節/キュー） | ローカルPython再帰は正当性確認用。公式融合カーネル実行は未検証 |
| **SSM・記憶・継続学習** | **LAMB / HMM / SparseSSM / Inf-SSM / Mamba-CL** | 研究候補（23.14節） | 長期状態保持・疎化・継続学習の比較対象 |
| **関連記憶・軽量機構** | **Echo / Raven / DART / SASFT** | 研究候補（23.14節） | 状態更新・記憶効率の補助候補 |
| **状態所有権** | **P3 永続状態ブリッジ** | P3（A/B/D完了後） | 再帰状態・論理メモリ・チェックポイントの版管理・復元 |
| **制約** | **並列生成器（旧NCM系・HMDLM本体）の単純置換は不可** | 設計制約 | 因果SSMは双方向マスク復元の直接代替にしない |
| **再帰層系統** | **GDN / KDA / GDN-2 / RWKV-7 / Mamba-2** | P5／P3〜P4 候補 | GDN-2は消去・書込分離で編集自由度最大、KDAは長文脈実績、RWKV-7は状態保存・移植性、Mamba-2は実運用主力。denoiser本体ではなく確定済み文脈の圧縮・記憶部品として置く |
| **記憶・評価軸** | **MemGen（条件付き）／retroactive interference（評価軸）** | P3〜P4 候補 | MemGenの読めない潜在表現は検証可能性と衝突。干渉現象は持続メモリの評価軸として使う |

### 2.6 Transformer（Attention主体）
すべての比較基準・構造基盤・双方向バックボーンの土台となる機構。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **HMDLMバックボーン** | **共有双方向RoPE Transformer** | P1-HMDLM 現行正本 | `src/ai/native/hmdlm.py` に小規模リファレンス実装済み |
| **H-Net基線** | **H-Net Transformerメインネット** | 比較ベースライン | Mamba-3 SISOと同一条件で比較するための基準 |
| **バイト/パッチ変換** | **Fast BLT / BLT-S（固定 k=16）** | P1 外部比較候補（23.4節） | 自動置換せずNCM/HMDLM/ARと同条件比較 |
| **長文脈・計算配分** | **PSC（RoPE位相校正）／TaH（選択的反復）** | 2026-12-17追加候補 | 長文脈時のみの校正・誤りやすいトークン限定の潜在反復 |
| **MoE・動的トポロジー** | **LatentExpertPool（基準）＋ OT-Route / MAR / STAR / CoRM / NeuronMoE** | P1-HMDLM・P5 候補 | 規模拡大時の容量最適化（20M→350M→1B上限） |
| **外部/保留候補** | **FlashSandwich（特定不可）／ACRE-B（KVキャッシュ）** | 保留 | 出典・正式名称が確定するまで採用・実装しない |
| **Attention選別・疎化** | **DTRNet / ASEntmax / Intrinsically Interpretable Attention via Sparse Post-Training** | P1 候補 | Attentionがある環境では直接使える。監査部品としての用途含む |
| **計算配分** | **MoDES / p-MoD / PoLar / System-1.5 Reasoning** | P5 条件付き候補 | MoE前提・視覚token前提・層skip等、前提を明記して置く。劣化要因の切り分けを保つ |

### 2.7 共通基盤（機構非依存・LLM周辺）
モデル方式に依存しない層。判断材料の「LLM想定」のうち周辺層に当たるものをここへ集約します。DC-Mの独自性である評価機・来歴・host側ゲートはこの層にあります。

| 区分 | 対象項目 | 予定表上の位置づけ | 適応可能フェーズ・備考 |
|---|---|---|---|
| **データ基盤** | **Common Corpus / mOSCAR** | P1 候補 | 来歴明示・データ承認ゲートと整合。Common Corpusは日本語補完必須、mOSCARは優先度低 |
| **評価・検証・過程報酬** | **VPRM原則 / VSI / VeriCoT / VeryTrace / SymDiag / CPUNeSy / FAPO** | P1／P7 候補 | 決定論ルール・再計算・形式検証で過程を見る。出力が読める文章である限り方式を問わない |
| **評価集約・分離** | **EBM-RL / Swiss-Knife / VSRM** | P1／P7 条件付き候補 | 役割分離・外部スコアラー集約。単一スカラーへ潰さず信号を分けて残す |
| **計画・オーケストレーション** | **Deterministic Intelligence Orchestration / OctaMind / VIC-HTN / DSL / DLBP / ReFlect** | P0〜P0.5 候補 | 決定論基盤が主経路を持ち、ニューラル推論は残余を担う配置原則と、その部品群 |
| **計画（条件付き・対照）** | **Adaptive Orchestration / SPL / Learning to Deliberate** | P0 条件付き・対照 | 出典の弱さ、実測必要性、host所有との衝突を明記して置く |
| **報酬・RL** | **GracefulRL / RLVP / xRouter / Discounted RL / DECS / CARE** | P4／P7 候補 | 失敗を一括りにしない区分、経路選択コスト、長さ報酬の代表候補。既存台帳へ対応付ける |
| **整合性・診断** | **CLARity / ACRE-A / Step Entropy** | P4 候補 | 推論と答えの一致、選択肢シャッフル検査、冗長性検出。判定役はhost側 |
| **作業記憶・干渉評価** | **Self-Notes / retroactive interference** | P3〜P4 候補・評価軸 | 明示メモはsidecar・GraphPlanへ接続。干渉現象は持続メモリの評価軸 |
| **学習データ圧縮** | **Adaptive GoGI-Skip** | P1 候補 | 勾配影響でCoT tokenを剪定。推論時ではなく学習データ圧縮として使う |
| **SFTデータ選択** | **RAISE** | P1 条件付き候補 | 選別役の学習コストと評価過適合回避（検証／最終評価の分離）が条件 |

---

## 3. 統合判定メモ（2026-12-17）

候補は三層に分かれます。①モデル方式に依存しない層（データ・評価・検証・報酬・計画）はほぼ全機構共通で2.7へ、②生成方式に依存する層（CoT長さ報酬・潜在推論・自己蒸留）は自己回帰中心でMASK拡散へは条件付き、③アーキテクチャに触る層（Attention疎化・KV・RoPE・SSM層）は機構で可否が分かれます。

- **MASK拡散（SDAR含む）**: 評価・計画系はそのまま、KV系は確定済みblock側限定。CoT長さ報酬と潜在推論はblock単位・並列生成への読み替えが必要。SSM系統はdenoiser本体ではなく確定済み文脈の圧縮側に置く。
- **ノイズ拡散**: データ・評価・計画は使えるが、token単位候補はほぼ全て連続表現向け再設計が必要で、多くは原則転用に落ちる。
- **自己回帰／Transformer**: 既存改善部品が最も厚い。弱点は長文脈KV膨張とdecodeコストで、KV割り当て基盤とハイブリッド化がその対策候補。
- **Transformer & Mamba混合**: 再帰層70%＋Attention 30%前後が均衡点。GDN-2主体が性能向上の本命候補、Mamba-3少数層が状態遷移・推論効率の補完、KDAは実績参照・対照。
- **Mamba／その他SSM**: 固定状態の長文脈・ストリーミング・状態保存が強み。KV・RoPE・attention疎化は入らない。正確な原文参照は少量Attentionか外部検索・sidecarで補う。端末・制約環境ではRWKV-7、AMD／NVIDIA両対応ではFLA TritonベースのGDN系が扱いやすい。

未確定・未検証: VISとFlashSandwichは出典特定まで保留。ACREは同名2件を分けて記載（ACRE-A=整合性検査、ACRE-B=二層KV）。各候補の数値は要旨・検索結果ベースで原文全読は未実施。SDARのblock並列生成と各候補の相互作用、ノイズ拡散への再設計コストは未実測であり、`○`（条件付き）は実証済みを意味しない。

---

## 4. 現在構成での候補の絞り込み（2026-12-17夜・全部書き）

本節は、候補72行を「現在構成で何を候補として残すか」という観点で最後まで書き切ったものです。採用決定ではありません。状態は全て `` 以下であり、正本（EXECUTION_QUEUE / ACTIVE_PATH / master plan）への昇格は、後述の昇格ゲートを通し、正本3点の照合・書き換え判断を別途行うまで行いません。

### 4.1 前提とする現在構成

| 軸 | 前提 | 意味 |
|---|---|---|
| 学習取り込み | AR（自己回帰） | 教師・データ取り込み・SFTは左から右への逐次生成を正とする |
| 生成本流 | SDAR（block間因果・block内双方向） | 現在block内だけ並列denoiseし、確定済みblockはexact KVで再利用する。穴埋め・全体編集・確定済み部分の書き換えは担当外 |
| 入力単位 | Bolmoによるbyte化／patch化 | 語彙を捨て、byte列をpatchへ圧縮する。順序は「AR継承 → Bolmo byte化 → patch単位SDAR適応」を守る。逆順では蒸留式が立たない |
| 長文脈・確定済み文脈 | GDN-2主体の再帰層70%＋Attention 30% | 再帰層は因果処理のためdenoiser本体へ混ぜず、clean prefixの圧縮・長文脈処理・持続メモリ部品に限定する。Attention 30%は正確な参照・コピー・想起の経路として残す |
| 所有権 | 評価機・報酬・計画・来歴はhost側 | モデル自己申告で成功を発行しない。評価器・合格条件・上限はモデル側から書き換えられない |
| 境界 | semantic span sidecar＋declared segmenter | 日本語境界は空白分割で決めず、形態素解析器名・版・byte offset・provenanceを記録する。H-Net境界と重ね置きしない |

この前提で候補は「全部入り」にはしません。**中核12件＋中核を成立させる内訳・原則吸収＋ablation＋対照・評価軸＋保留・除外**に分け、72行すべてに行き先を持たせます。行き先が無い候補は「検討漏れ」か「吸収済み」か区別できないため、吸収済みのものは吸収先を明記します。

### 4.2 中核候補12件

| 優先 | 候補 | 置き場（フェーズ） | 残す理由 | 成立条件・注意 |
|---:|---|---|---|---|
| 1 | **Common Corpus** | 学習データ基盤（P1） | 来歴・許諾を明示する形がデータ承認・provenanceゲートと一致する | 日本語補完が必須。revision固定＋SHA256＋source別ライセンス監査を通ったドメインのみ使う。承認済みdataset manifestが無い状態では学習・昇格へ進まない |
| 2 | **Deterministic Intelligence Orchestration** | 全体の配置原則（P0〜P0.5） | 決定論基盤が主経路・順序・許可・検証を持ち、ニューラル推論は残余だけを担う。host所有方針そのもの | 原則として採用する形。部品はOctaMind／DSL／DLBP／VIC-HTN／ReFlectへ落とす |
| 3 | **DSL** | 計画・検証条件・span契約の記述層（P0） | GraphPlan、評価条件、VeryTrace型のstep依存、span契約を検証可能な宣言的記述として固定できる | 計画用・検証用・span用に言語を乱立させない。共通核（step／依存／型付き値／制約／証明書参照）は1言語へ統合する。SPLは対照 |
| 4 | **OctaMind** | 実行順序部品（P0〜P0.5） | 依存グラフから実行順序を決定論的に導き、循環検出と並列可能節点を明示できる | DSLで書いた計画を実行側へ落とす部品。順序決定を学習へ寄せない |
| 5 | **DLBP** | 役割パイプラインの型（P0〜P0.5） | Normalizer → Proposer → Critic → Verifier → Correlatorの固定順序で回せる | Verifierは既存評価機へ接続する。Criticの自己批判だけで成功にしない |
| 6 | **VPRM原則** | 評価機の中間step採点（P1／P7） | 中間stepを決定論ルールで採点する原則。生成方式に依存しない | 出力が読める文章であることが前提。単一スカラーへ潰さずtypedな信号として残す |
| 7 | **VSI** | 評価機の算術再計算（P1／P7） | CoTの算術stepを再計算し、正答でも過程が壊れたlucky guessを棄却できる | parse不能stepは不明として中立・無罰。DPOペア化する場合は報酬の二重計上を避ける |
| 8 | **VeryTrace** | 評価機の形式化検証（P1／P7） | 推論過程をDSLへ形式化し、step依存・計算・演繹を検証・修復できる | DSL候補と共通核を持てるため併用時の費用対効果が高い。形式化コストはLLM呼び出し回数が支配的なので、オフラインの高価値traceに絞る |
| 9 | **LoRA+** | 継承ARのSFT、SDAR変換後の適応（P1） | A／B行列で学習率を分けるだけで構造・推論経路は通常LoRAと同一。adapter単位で評価機ゲートを通し、昇格・棄却・rollbackを軽くできる | 生成方式変換そのものの代替にはしない。mask token・byte head等の新規embedding／headは通常学習対象に含める。未merge adapterを正本とし、mergeは配布用派生とする |
| 10 | **GDN-2主体70%＋Attention 30%** | clean prefix圧縮・長文脈処理（P5、記憶はP3〜P4） | 消去（erase）と書込（write）を分離でき、メモリ編集の自由度が最も高い。同条件比較でKDA／Mamba-3を上回る報告がある | denoiser本体へ入れない。70:30はmixer層同士の比率で、MLP／MoEを含めない。判定はperplexityだけでなくCOPY・MQAR・Phonebook・コード参照・長文脈needleでも行う |
| 11 | **KV割り当て基盤（薄いOS的層）** | 確定済みblockのKV管理（P6） | block表を正本にし、exact層と近似層を型で分ける。汎用KV OSの再発明ではなく、exact／近似／意味効用／評価機ゲートを1つの割当ポリシーに束ねる層 | 表現決定＝TierKV型、配置・転送＝KVDrive型、保持判断＝TRIM-KV型と役割分離し、二重evictionを禁止する。生成した表現・圧縮率を評価機manifestへ残す |
| 12 | **Step Entropy** | 評価機・報酬側の診断信号（P4） | stepごとの情報量から冗長部分を見つける検出器。「どのstepが実質仕事をしたか」の信号として価値が高い | 圧縮そのものではなく診断信号として使う。entropyが高い＝正しい、とは読まない |

この12件で、①データをどう承認するか、②誰が計画と検証を所有するか、③生成結果をどう判定するか、④継承モデルをどう適応させるか、⑤長文脈をどう圧縮するか、⑥確定済みKVをどう管理するか、が一通り閉じます。

### 4.3 中核を成立させる内訳・原則吸収（中核12件の外に置くと中身が空になるもの）

網羅性監査で「中核12件だけでは代替が無い／内訳が無所属になる」と分かったものを、独立した中核には数えず、吸収先を明記してここへ置きます。

| 候補 | 吸収先 | 扱い |
|---|---|---|
| **CPUNeSy** | 持続メモリの書込ゲート（P3〜P4） | 記号状態への書き込みを証明書で審査する仕組みは、持続メモリのゲートそのもので中核12件に代替が無い。全環境で適応可。メモリ書込を許可する条件として明記する |
| **TierKV** | 中核11「KV割り当て基盤」の表現決定 | どの表現形式で保持するか（exact／低ランク圧縮／外部退避）をprefill前に予測して決める内訳。SDARでは確定済みblock側にだけexact保持を許す |
| **KVDrive** | 中核11「KV割り当て基盤」の配置・転送 | どこに置き、どう運ぶかをdecode中に最適化する内訳。TierKVと競合ではなく直交する |
| **Mamba＋TransformerへのLoRA** | 中核9「LoRA+」の挿入先規定 | 両側の線形射影（Attentionのq/k/v/o_proj、Mambaのin/out_proj）へ通常LoRAを挿す。SSM本体（A/B/C等）へ直接挿すと大きく劣化するため禁止する。これが無いとLoRA+の置き場所が未定になる |
| **VIC-HTN** | 中核2の原則吸収 | LLMを信頼できない入力変換役に制限し、検証は決定論側で行う境界設計。独立実装ではなく原則の一部として吸収済みと明記する |
| **ReFlect** | 中核2／中核5の原則吸収 | 自己批判に頼らず決定論的な検証で確かめる原則。DLBPのVerifier接続と同一方向であり、吸収済みと明記する |

### 4.4 ablationとして小さく試すもの

ablationは「入れるかどうか」ではなく「測って落とすかどうか」を決めるための置き場です。各行に、試す条件・判定の軸・落とす条件を付けます。判定の軸を事前に決めずに試すと、結果を見てから理由を作る形になるため、軸は試す前に固定します。

| 候補 | 試す条件 | 判定の軸 | 落とす条件 |
|---|---|---|---|
| **LoRA-GA** | SDAR適応、継承AR適応 | 初期化batchのmask率・blockサイズ分布を本学習と一致させ、収束短縮を実測する。初期化batchのデータ来歴を記録する | 収束短縮が実測できない、または開始時モデル一致（W−sB_init A_initへの置換）が保てない |
| **Mamba-3少数層** | GDN-2主体構成への補完 | 回転・周期・parity等の状態遷移とdecode効率。AMD／両対応ではSISO・Triton経路限定、CuTe decodeはNVIDIA専用として切り分ける | 状態遷移の改善が想起・上書きの劣化を上回らない、または移植経路がNVIDIA専用に閉じる |
| **KDA** | GDN-2の対照 | GDN-2に包含されるため新規採用理由は薄い。48B級実モデル実績と長文脈運用知見の参照として残す | 対照としての役目が終われば参照のみへ落とす |
| **LASER-D** | 長さ報酬の代表候補 | 既存のレイテンシ倍率契約と二重に圧力をかけないこと。DeepCompress／CARE／DECS／Discounted RLとは択一で代表1件だけ残す | 長さ圧力が品質低下の原因として切り分けられなくなる |
| **GracefulRL** | 失敗区分の報酬設計 | 成功・代替策・誤りを一括りにしない点が既存報酬区分と合う。長さ報酬とは役割を分ける | 既存の7区分（REWARD〜PENALTY_DECAY）へ対応付けできない |
| **CLARity／ACRE-A** | 評価機の整合性信号 | 推論が支持する答えと最終回答の一致を見る。どちらか一方を代表にし、判定役はhost側へ置く | 報酬の二重計上になる、または選択肢形式でないタスクへ広げられない |
| **Self-Notes** | host側作業記憶、semantic span sidecar | 明示メモなので来歴と検証が可能。SDAR生成本流ではなくAR学習取り込み側とhost側オーケストレーションに置く | メモの来歴・版管理が閉じない |
| **MemGenのtrigger部分のみ** | 持続メモリの呼び出し判定 | 「いつ記憶を呼ぶか」の判定部品だけ切り出す。読めないlatent tokenのweaver出力は、来歴・検証信号を付けられるまで本流へ入れない | trigger判定の誤りがメモリ汚染へ直結する |
| **PSC** | 長文脈化が本流化した時点 | RoPE校正として素直に入る。Bolmo patch位置、SDAR block位置との相互作用は未検証 | 位置表現がRoPEでなくなる、またはpatch／block位置と干渉する |
| **TaHのdecider部分のみ** | 追加計算を許すかのゲート | SDARのblock内反復と二重反復になるため、本体ではなく「難しい所だけ計算を足すか」の判定部品として切り出す | deciderの判定コストが節約分を上回る |
| **CODI** | 低リスク・高頻度推論の高速経路 | 自己蒸留で外部教師を使わない点は方針と合う。過程検証と競合するため高価値traceでは明示CoTを残す | 過程が見えなくなる範囲が高価値traceへ広がる |
| **RAISE** | 継承ARのSFTデータ選択 | selector自体の学習コストと評価過適合が条件。検証セットと最終評価セットの分離が必須 | selectorが評価セットへ過適合する |
| **RWKV-7** | 端末常駐・状態保存部品 | Samsung等の制約環境、Vulkan／CPU実行では最有力。大規模品質と正確な想起ではGDN-2系ハイブリッドに譲るため主役にしない | 端末実行の前提が消える、または状態保存の利点が使われない |
| **DTRNet** | Attention 30%側のコスト削減 | 一部のtokenだけを重いattentionへ通す選別。denoise対象選別への読み替えは未検証 | 選別軸がH-Net境界・TRIM-KV・SDAR block境界と重なり、劣化要因が追えなくなる |
| **ASEntmax** | 疎attentionの単独測定 | 無関係なtokenへのattentionを厳密に0にする。監査性と相性が良いが生成品質への影響は単独で測る | 品質低下が疎化の利点を上回る |
| **VeriCoT** | 論理化できるタスク限定の検証プラグイン | CoTを一階論理へ変換してソルバで検証する。VSI／VeryTraceの横で測る | 形式化の意味的忠実性が担保できない（形式文が自然言語の意味と一致する保証は別途必要） |
| **Swiss-Knife** | 外部スコアラー集約 | 単一スカラーへ潰さず信号を分けて残すことが条件 | 集約が単一スコア化へ寄る |
| **SymDiag** | 失敗診断部品 | 採点ではなく失敗理由を記号制約で診断する。評価機への追加効果を切り分けて測る | 診断が採点と混ざり、報酬へ直接効く形になる |
| **FAPO** | 過程欠陥への段階的罰 | 正答でも過程に欠陥がある生成へ罰を与える。VPRM／VSIの検証結果と接続して初めて効く | 検証結果なしに罰だけが先行する |
| **Adaptive GoGI-Skip** | 学習データ圧縮 | 勾配影響でCoT tokenを剪定する。推論時ではなく学習データ圧縮として使う方が競合が小さい | 剪定が過程検証に必要なstepまで落とす |
| **RLVP** | 物理タスクが来た時の条件付き | 連続的な物理報酬と検証器の接続。報酬の形だけ既存台帳へ対応付ける | 物理タスクが本流に入らない間は条件付きのまま |
| **xRouter** | 経路選択コスト推定 | 最終決定はhost側に残すことが条件 | 経路決定そのものをモデル側へ渡す形になる |
| **ACRE-B** | 二層KVの比較対象 | 粗い全体キャッシュと詳細な局所キャッシュの二層管理。KV割り当て基盤・TierKVと重なるため重複確認込みで比較する | KV基盤の内訳で足りることが分かれば対照へ落とす |

### 4.5 対照・評価軸として置くもの

対照は「採用しないが、判定のために必要」なものです。対照が無いと中核の優位を主張できません。評価軸は手法ではなく測るための物差しです。

| 候補 | 区分 | 置く理由 |
|---|---|---|
| **GDN** | 対照 | 大規模採用実績のある基準が無いと、GDN-2主体の優位を主張できない |
| **Mamba-2** | 対照 | 実運用主力の基準線。Mamba-3少数層・GDN-2の比較に必要。Mamba-3登場後も最適化が続いており、旧版ではなくモデル違いとして扱う |
| **EBM-RL** | 対照 | 知覚・推論・出力の分離は中核の役割分離に吸収済みで、独立実装は重複する |
| **Adaptive Orchestration** | 対照 | 出典が弱く部品取り込み止まり。独立候補にしない |
| **Learning to Deliberate** | 対照 | 熟議方策を学習側へ寄せるためhost所有原則と衝突する |
| **retroactive interference** | 評価軸 | 手法ではなく「新しい学習が古い記憶を妨げる」現象。持続メモリの干渉耐性テストとして置く。採用候補と誤読しないよう評価軸と明示する |
| **Intrinsically Interpretable Attention via Sparse Post-Training** | 評価軸（監査） | 生成本流ではなく、後学習でattention辺を疎化して読める形にする監査部品 |

### 4.6 保留・除外するもの

保留は「前提が揃えば再判定する」、除外寄りは「現在構成と方向が逆なので、構成が変わらない限り入れない」ものです。理由を書かずに落とすと、後から同じ候補が再提案された時に判定をやり直すことになるため、落とす理由まで残します。

| 候補 | 区分 | 理由 | 再判定の前提 |
|---|---|---|---|
| **VIS** | 保留・特定不可 | 正式名称・出典が特定できない | 正式名称・出典の特定 |
| **FlashSandwich** | 保留・特定不可 | 正式名称・出典が特定できない。近い実体は層配置の変更であり継承モデルへ後付けできない | 正式名称・出典の特定 |
| **Shorthand for Thought** | 除外寄り | 頻出定型句を1トークンにして系列を短くする方向で、語彙を捨てるBolmo byte化と正反対。報告効果も小さい | Bolmoを採らない構成への変更 |
| **Faster Superword Tokenization** | 除外寄り | 大きな単位のトークン学習を高速化する道具。byte化路線では出番がない | 同上 |
| **LT-Tuning** | 本流から外す | 明示CoTを連続潜在トークンへ置き換える。語彙埋め込み前提でbyte化後は置換設計が要り、過程検証と競合する | 過程検証を残したまま潜在化できる設計 |
| **SELR** | 本流から外す | 潜在推論への自己翻訳損失。翻訳文は証拠であって証明ではないため監査補助まで | 同上 |
| **Masked Self-Distillation** | 本流から外す | 明示CoTを内部計算へ移す内在化。過程検証の対象が消えるため易問・定型処理に限定する | 同上。限定範囲を明示できること |
| **System-1.5 Reasoning** | 対照・本流から外す | 潜在空間での近道で推論を速くする。生成方式そのものの置き換えに近い | 生成方式を変更する判断 |
| **MoDES** | 保留 | MoEのexpertを動的に飛ばす方式。継承モデルがMoEであることが前提で、dense継承なら対象外 | 継承モデルのMoE化 |
| **p-MoD** | 保留 | 層ごとに処理tokenを減らす方式だが視覚token前提。言語側へは保持率を下げる考え方だけ転用できる | 視覚入力を採る判断、または言語側への再設計 |
| **FastFocus／LookZoom／LookWise** | 原則転用のみ | GUI・視覚の「どこを見るか」の候補。現行は言語中心であり、拡大再検証・視覚予算・信頼度で範囲を変える考え方だけspanや境界の再確認へ転用できる | 視覚入力を採る判断 |
| **Asynchronous KV Cache Prefetching** | 保留・優先度低 | 生成中の空き帯域で次のKVを先読みするが、Hopper級サーバーGPU前提で端末実行とは環境が違う | サーバー推論が本流になること |
| **mOSCAR** | 保留・優先度低 | 多言語・マルチモーダル文書コーパス。日本語中心の構成では優先度が低く、Common Corpusを先に閉じる | 多言語・マルチモーダルを本流に入れる判断 |
| **DeepCompress／CARE／DECS／Discounted RL** | 対照（長さ報酬の多重投入を避ける） | LASER-Dと同じ場所を取り合う。全部入れると長さ圧力が多重化し、品質低下の原因が追えなくなる。代表はLASER-D、失敗区分はGracefulRL、診断信号はStep Entropyに絞る | LASER-Dが落とされた場合の代替として再判定 |
| **VSRM** | 保留 | step報酬で過剰思考を抑える形は長さ報酬多重に近く、代表はLASER-Dで足りる | 同上 |
| **SPL** | 保留 | 決定論処理と確率処理を宣言的に書く言語だがDSLと役割が重なる。既存計画記述より安くなるか実測が先 | DSLとの費用対効果の実測 |
| **PoLar** | 保留 | 層を飛ばす／繰り返す実行計画の予測は、拡散の反復回数と重なると劣化要因の切り分けができなくなる | 反復回数と層skipを分離して測れる設計 |

### 4.7 順序案（フェーズ対応つき）

順序は「土台 → 適応 → 圧縮 → 生成方式 → 入力単位 → 推論基盤 → 微調整」です。生成方式や入力単位を先に変えると、評価・来歴の土台が無いまま劣化要因が増え、切り分けができなくなります。

| 段階 | 内容 | フェーズ | 通過条件（ゲート） |
|---|---|---|---|
| 1 | **データ・評価・計画の土台**: Common Corpus、Deterministic Intelligence Orchestration、DSL／OctaMind／DLBP、VPRM原則／VSI／VeryTrace、CPUNeSy（メモリ書込審査） | P0〜P1（評価はP7でも再確認） | 承認済みdataset／evaluator manifestが存在し、来歴・ライセンス・hashが固定されている。評価機がモデル自己申告なしに成功・失敗を判定できる |
| 2 | **継承ARの適応**: LoRA+を既定、LoRA-GAをablation、Mamba＋TransformerへのLoRAは入口・出口射影のみ | P1 | adapter単位で評価機ゲートを通し、昇格・棄却・rollbackができる。未merge adapterが正本である |
| 3 | **長文脈・確定済み文脈の圧縮**: GDN-2主体70%＋Attention 30%、Mamba-3少数層はablation、KDA／GDN／Mamba-2は対照 | P5（記憶はP3〜P4） | COPY・MQAR・Phonebook・コード参照・長文脈needle・通常validation lossで、Attention比率を変えた場合の劣化が測れている。lossだけで配分率を決めない |
| 4 | **SDAR変換**: block内双方向、block間因果、確定済みblockだけexact KV、現在block内部は再計算または近似に限定 | P1／P4 | blockサイズ4〜16の範囲で、訓練・推論の粒度差による劣化が測れている。blockを大きくしすぎると同時決定範囲が広がり品質が落ちる点を実測で確認する |
| 5 | **Bolmo byte化**: AR継承 → Bolmo byte化 → patch単位SDAR適応の順序を守る。supertoken系と語彙埋め込み前提の潜在推論はここで落とす | P1／P4 | 日本語境界の再現率とpatch blockの劣化量が測れている。declared segmenterの境界を教師信号へ混ぜる場合、解析器名・版・provenanceが記録されている |
| 6 | **KV割り当て基盤**: TierKV型（表現決定）→ KVDrive型（配置・転送）→ TRIM-KV型（保持判断）。評価機manifestへ表現・圧縮率を残す | P6 | exact層と近似層が型で分かれ、二重evictionが起きない。どの表現で生成したかが後から追える |
| 7 | **報酬・長さ・記憶の微調整**: Step Entropyを診断信号化、LASER-Dと既存レイテンシ倍率は択一または片方を弱める、Self-Notesはhost側作業記憶、MemGenはtrigger部分だけ条件付き | P4／P7 | 長さ圧力が多重化していない。成功・失敗・不明の区分が単一スカラーへ潰れていない。不明・未検証・計測不能は中立・無罰である |

依存関係ツリー（第1節）との対応は次の通りです。段階1はP0〜P1、段階2はP1、段階3はP5（記憶部品はP3〜P4）、段階4〜5はP1-HMDLM／P4の比較・組み替え候補として置き、段階6はP6、段階7はP4／P7です。現行正本のフェーズ順 `P0 → P0.5 → P1共通ゲート → … → v1.0 → P6 → P7` は変更しません。

### 4.8 環境別に分けた優位点

同じ構成でも、実行環境で使える経路が変わります。ここを分けずに書くと「PCで速い構成が端末でも速い」という誤読が起きるため、環境ごとに優位な構成と使えない経路を明記します。

| 環境 | 優位な構成 | 根拠・注意点 |
|---|---|---|
| **Samsung等制約環境／CUDAなしGPU**（Adreno／Xclipse／Mali、Vulkan・OpenCL・CPU） | **RWKV-7**、次点でMamba-2系（ggml経由）。GDN-2／KDA／Mamba-3は現時点で不利 | TritonはモバイルGPUでは実質使えず、flash-linear-attention（FLA）経路は閉じる。llama.cpp／ggmlにはMamba、FalconMamba、RWKV-7（WKV7 op）、GDN／KDA（GATED_DELTA_NET Vulkan shader、scalar gateとper-row vector gate、head size 32／64／128）の対応とVulkan／OpenCL（Adreno）／HIPバックエンドがある。ただしGDN-2（erase／write分離gate）とMamba-3のggml実装は裏取りできていない。モバイルで成立するのは推論のみで、学習・適応はTriton／FLA不在のため成立しない。GDN Vulkan shaderは現状token直列（autoregressive）形でchunked parallel化は未了のため、prefillは伸びない。モバイルVulkanはドライバ差が大きく、cooperative matrix対応も機種依存。状態保存・常駐・定数メモリではRWKV-7が最も素直 |
| **AMD PC**（ROCm、RDNA／CDNA） | **GDN-2（FLA Triton）主体＋Attention 30%**。Mamba-3はSISO／TileLang経路なら候補、CuTe decodeは除外前提 | FLAはROCm向けbackendがあり、GDNはMI300Xで参照実装とのparity検証報告がある。TileLangもROCm対応でMamba-3 MIMOの可能性は残るが、MIMOカーネル自体のAMD検証は未確認。消費者向けRDNAではROCmの対応範囲・ドライバ成熟度がCDNAより狭く、公式数値の再現は保証されない |
| **NVIDIA PC** | **GDN-2主体＋Mamba-3少数＋Attention 30%**が最大性能。KDAは実績重視の代替 | Triton／TileLang／CuTe／FlashAttentionの全カーネル経路が揃い、公式数値をそのまま狙える。Mamba-3 MIMOのdecode優位もここでだけ完全に出る。代償はNVIDIA依存が最も深くなること |
| **両対応性が高い構成**（AMD／NVIDIA共通） | **FLA TritonベースのGDN-2／KDA＋PyTorch標準Attention（SDPA）**。CuTe・インラインPTX・TMA依存を避ける | 同じカーネル記述で両社へ持っていけ、ROCm／CUDAのbackend切替で済む。Mamba-3を入れるならSISO Triton経路に限定し、decodeはTriton fallbackを正本にする。性能上限はNVIDIA専用経路に譲るが、移植コストと検証可能性で勝つ |

AMD互換の実態は「CUDAバイナリがそのまま動く」ではありません。正確には、**PyTorch層では通常のモデルコードがほぼ無変更で動き、Triton層では同じカーネル記述を両社へ持っていけ、HIP／HIPIFYではCUDAソースをHIPソースへ自動変換でき、互換層ではCUDA Python系コードをAMD GPU上で動かす経路もある**、という形で、ソースとモデルコードの大部分が成立します。残るのは手書き高速カーネルの性能再現で、インラインPTX、TMA等のHopper固有機構、CuTe DSL／CUTLASSのNVIDIA固有経路、TensorRT等のNVIDIA専用スタック、warp幅やshared memory前提でチューニングされたカーネルは、変換ではなく書き換え・再チューニングになります。

Mamba-3のカーネル構成は単一経路ではなく、SISO prefillがTriton、MIMO prefillがTileLang、decodeがCuTe DSL中心です。このうちCuTe DSLはNVIDIA Tensor Core向けのため、AMD／モバイルへはそのまま持っていけません。したがってMamba-3は、SISO＋Triton経路ならAMD ROCmでも原理的に実行可能、MIMO＋TileLang経路は実行可能性はあるがAMD検証は未確認、CuTe decode経路はNVIDIA専用で書き換えが要りdecodeレイテンシの優位は目減りする、と分けて扱います。公式の性能数値はH100前提であり、ROCmでの同等性能は未検証です。

### 4.9 昇格ゲートと禁止事項

候補を正本へ昇格させる条件と、候補の組み合わせで禁止することを明記します。ここが無いと、候補表がそのまま実装順序として読まれます。

**昇格ゲート**

1. 承認済みdataset／evaluator manifestが存在すること。これが無い状態では学習・checkpoint昇格・provider切替・exportへ進まない（現行正本の最大ゲート）。
2. ablationの判定軸を試す前に固定し、結果をその軸で判定すること。結果を見てから軸を作らない。
3. 劣化要因が切り分けられること。複数の圧縮・疎化・長さ圧力を同時に入れた状態で品質が落ちても、原因が追えなければ昇格しない。
4. 来歴が閉じていること。データ、教師、初期化batch、adapter、生成時の表現・圧縮率まで追えること。
5. 正本3点（ACTIVE_PATH／EXECUTION_QUEUE／候補レジストリ）の照合・書き換え判断を別途行うこと。本ビューの更新だけでは昇格にならない。

**禁止事項**

- SSM／再帰層をSDARのdenoiser本体へ直接混ぜること（因果処理と双方向denoiseの衝突）。置き場はclean prefix圧縮・長文脈・持続メモリ部品に限定する。
- SSM本体（A/B/C等）へLoRAを直接挿すこと。入口・出口の射影層に限定する。
- 長さ報酬を多重投入すること（LASER-D／DeepCompress／CARE／DECS／Discounted RL／VSRMの同時投入）。代表1件＋失敗区分（GracefulRL）＋診断信号（Step Entropy）に絞る。
- 報酬信号を単一スカラーへ潰すこと。typedな検証信号として分けて残し、二重台帳を作らない。
- モデル自己申告・文字類似度・自己申告JSONだけで正報酬を発行すること。独立した評価機／ツールが渡した検証済み信号だけを受ける。
- 不明・未検証・計測不能を罰すること。中立として扱う。
- 失敗を成功化すること。失敗rolloutのラベル・報酬はloss改善で書き換えない。
- H-Net境界とdeclared segmenter境界を重ね置きすること。
- KVの二重eviction。表現決定・配置転送・保持判断の役割分離を崩さない。
- 出典が特定できない候補（VIS／FlashSandwich）を実装対象にすること。

### 4.10 候補72行の行き先一覧（網羅性確認）

候補72行すべてに行き先があることを確認するための一覧です。中核12件は13行（「GDN-2主体70:30」がGDN-2と配分の2行）を占め、ablationは14行（CLARity／ACRE-Aが2行）、保留・除外は19行、残り26行は中核の内訳・原則吸収、ablation追加、対照、評価軸へ振り分けました。合計72行で、行き先の無い候補はありません。

| 行き先 | 候補 |
|---|---|
| 中核12件 | Common Corpus、Deterministic Intelligence Orchestration、DSL、OctaMind、DLBP、VPRM原則、VSI、VeryTrace、LoRA+、GDN-2、再帰層70%＋Attention 30%の配分、KV割り当て基盤（OS的な薄い層）、Step Entropy |
| 中核の内訳・原則吸収 | CPUNeSy、TierKV、KVDrive、Mamba＋TransformerへのLoRA、VIC-HTN、ReFlect |
| ablation | LoRA-GA、Mamba-3、KDA、LASER-D、GracefulRL、CLARity、ACRE-A、Self-Notes、MemGen、PSC、TaH、CODI、RAISE、RWKV-7、DTRNet、ASEntmax、VeriCoT、Swiss-Knife、SymDiag、FAPO、Adaptive GoGI-Skip、RLVP、xRouter、ACRE-B |
| 対照・評価軸 | GDN、Mamba-2、EBM-RL、Adaptive Orchestration、Learning to Deliberate、retroactive interference（評価軸）、Intrinsically Interpretable Attention via Sparse Post-Training（監査） |
| 保留・除外・原則転用 | VIS、FlashSandwich、Shorthand for Thought、Faster Superword Tokenization、LT-Tuning、SELR、Masked Self-Distillation、System-1.5 Reasoning、MoDES、p-MoD、FastFocus、LookZoom、LookWise、Asynchronous KV Cache Prefetching、mOSCAR、DeepCompress、CARE、DECS、Discounted RL、VSRM、SPL、PoLar |

### 4.11 未検証・未確定（本節分）

- 各候補の数値は要旨・検索結果ベースで、原文全読は未実施。特にGDN-2の同条件比較、70:30配分の均衡点、Mamba-3のレイテンシ優位は、DC-Mの規模・日本語・byte化条件では未実測。
- SDARのblock並列生成と各候補の相互作用、GDN-2をclean prefix側へ置いた場合の実測劣化量、Bolmo patch単位での日本語境界再現率は未実測。ここは小規模ablationで測るまでは採用確定ではなく候補案として扱う。
- Mamba-3 MIMO TileLangカーネルのAMD実機性能、GDN-2の消費者向けRDNAでのthroughputは未確認。GDN／KDAのggml Vulkan shaderは存在が確認できたが、Adreno／Xclipse実機での正しさと速度、GDN-2とMamba-3のggml実装有無、SDAR block双方向maskとblock内並列decodeのggmlグラフ表現、BolmoのmLSTM local部と可変長patch poolingのggml実装は未検証。
- 継承ARの選定（ライセンス・規約・蒸留可否）、SDAR適応の資源量（50B tokens級）の現実性、形態素解析器の選定とdeclared segmenter再採用の明示決定は未了。
- VIS／FlashSandwichは出典特定まで保留。ACREは同名2件を分けて記載（ACRE-A＝整合性検査、ACRE-B＝二層KV）し、どちらを意図したかの特定は未了。
- 本節は候補の絞り込み案であり、正本・実行キューの状態を変更するものではない。正本への反映は昇格ゲート通過後に別途判断する。

### 4.12 backend分離と両対応の正本の置き方

環境別裏取りの結果、両対応は「同じカーネルがどこでも速い」形では成立しません。成立するのは、意味論の正本をカーネルの外に置き、backendを差し替え可能に分離する形です。

1. **意味論の正本はカーネルの外に置く**: 数式仕様＋PyTorch参照実装（SDPA＋recurrent step。chunk形は最適化として等価性をテストで担保）を唯一の正本とし、重み・config・stateレイアウト（GDN／KDA state、確定済みblock exact KV、Bolmo patch境界、SDAR block mask）をデータ仕様として固定する。CuTe／CUTLASS、FlashAttention-3／4、WGMMA／TMA等のNVIDIA専用機構に意味論を依存させると、AMDとモバイルが切れる。
2. **backendは3層に分離する**: 学習層はTriton（FLA）でNVIDIA／AMD共通ソースとし、autotune設定だけベンダ別に分離する（autotuneはベンダ間で転移しない）。推論層はggml opでVulkan／HIP／CUDA／Metal／CPU共通とし、モバイル到達可能性はここで決まる。任意加速層はCuTe／CUTLASS／FA3／FA4／selective_scan_cuda等のNVIDIA専用経路を同一opインターフェースの背後に隔離し、無くても意味論が変わらないことを条件とする。
3. **次元制約は最弱backendに合わせる**: GDN head sizeはggml Vulkan対応の32／64／128、Mamba-2 d_stateはVulkan対応の128／256の範囲に収めると、モバイル経路が自作なしで残る。WGMMA都合の次元制約を正本側へ持ち込まない。
4. **分岐はベンダ名でなく能力で行う**: `torch.version.hip` 等の能力判定で経路を選び、device文字列 `cuda` はROCmでもそのまま使う（ROCmの意図的互換）。HIPIFYはAPI名の機械翻訳に過ぎず意味論は直さないため、warp幅32前提のshuffle／ballotがAMD wavefront 64で静かに間違う点は個別に確認する。
5. **検証ゲート**: 小形状golden testを全backend（参照／Triton CUDA／Triton ROCm／ggml Vulkan／ggml CPU）で回し、chunk形とrecurrent形の等価性、確定済みblock KVのexact性、patch境界の再現を許容誤差付きで照合する。ここが無いと「両対応」は主張止まりになる。

構成要素ごとの経路可否は次の通りです。GDN／KDAはNVIDIA／AMD学習（FLA Triton）とモバイル推論（ggml Vulkan、AR形のみ）が成立し、GDN-2は学習側のみでggml実装は未検証、Mamba-2は全経路に実例があり、Mamba-3はNVIDIA学習のみでAMDとggmlは未検証、RWKV-7はモバイル推論の実機報告があり、SDAR block maskはTriton経由で学習側が成立する一方ggml表現は未検証、BolmoのmLSTM local部はPyTorch実装が正本でggml opは確認できていません。
