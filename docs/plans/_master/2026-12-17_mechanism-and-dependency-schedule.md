# DC-M 予定表・機構別整理ビュー（2026-12-17）

更新日: 2026-12-17 (JST)  
ステータス: **整理用ビュー（参照専用）** — 既存正本・実装順序・優先度を変更するものではありません。2026-12-17夜、Muse側判断材料（候補の想定環境別区分け）を本ビューのツリー構造・判断基準へ統合済み（別ファイルの結合ではなく、配置・ラベル・状態の付与として取り込み）。候補の採用・実装開始の決定ではありません。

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
