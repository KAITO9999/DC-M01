# DC-M01 研究・比較候補レジストリ

> Updated: 2026-12-05
> Status: RESEARCH CANDIDATES ONLY
> Authority: Candidate register; this document does not alter the master implementation order or authorize implementation.

この文書は、直近の研究・比較候補をGitHub側で保持するためのレジストリ。候補であることと、採用・実装・優先順位が確定したことを区別する。実装順序の正本は `docs/2026-11-13_master-implementation-plan.md`、短期キューは `docs/EXECUTION_QUEUE.md` とする。

## 独立モジュール候補

- **PureJaxGCRL / LEO** — DC-M本体から分離した独立Policy・評価バックエンド候補。既存のH-Net / NCM / GraphPlanを置き換えない。採用・接続方法は未確定。
- **SRL** — 独立した状態距離・実行コスト推定モジュール候補。GraphPlanへ外部評価情報として接続する案。定義・評価方法・統合境界は未確定。

## 表現・音声研究候補

- **StreamSE** — Neural Audio Codec潜在表現を用いる低遅延・因果的なストリーミング音声強調候補。ASRや音声意味理解とは区別する。Codec込みの総コスト・遅延・品質を検証対象とする。
- **UniWeTok** — Unified Binary Visual Tokenizerの研究候補。DC-Mへの採用可否・統合方式は未確定。

## KV / Cache 比較候補

- **SPA-Cache** — 既存KV方式との利点・欠点を比較し、DC-Mの重要度ベースKV管理に適合するかを再評価する候補。
- **Fast-dLLM DualCache** — 既存KV候補とのコード・動作比較およびDC-Mへの統合余地の確認対象。統合可能性は未検証。

## 状態・取り扱いルール

- 上記はすべて研究・比較候補であり、実装済み・採用済みとして扱わない。
- このレジストリへの追加は、実装順序・優先度の変更を意味しない。
- 実装予定へ昇格させる場合は、既存計画との重複・矛盾・依存関係・実証根拠を照合し、必要性が確認できた項目だけを正本へ反映する。
- 候補の評価結果・却下理由は、後から判断を再現できる粒度で追記する。

## NAS / Architecture Search候補（2026-12-07）

> Status: RESEARCH CANDIDATES ONLY. 以下は比較結果に基づく候補区分であり、実装承認・実装順序変更ではない。

### 中核候補

- **GraphIR** — Architecture IR候補。Tensor演算・形状・依存関係・変更可能範囲を明示する基盤として優先比較する。TaskTree / Effective Neuronの置換ではない。論文固有の公式コードは未確認。再帰状態・動的制御・共有重みの表現能力が昇格条件。
- **LLMasTool** — 既存PyTorch Moduleを抽出して階層Tree変換する構造変更候補。GraphIRと補完関係。GraphIRが構造制約を検査し、LLMasTool型変換が変更案を生成する分担を比較する。公式実装は未確認。
- **CoDA-NAS** — 評価済み構造差分から再利用可能な設計パターンを抽出・検証する知識層候補。MemoryWorkbench / VerifiedToolTraceStoreを再利用し、別の汎用Evidence Storeを作らない。Predictor上の統計検定だけでなく独立実測・複数seedを昇格条件とする。公式実装は未確認。
- **ONNX-Net** — 構造性能Predictor候補。公式コードあり。現行エンコーダーは先頭以外のGraph Inputをパラメータ扱いするため、明示的GRU hidden-state入力を保持できるか修正・検証が必要。画像系ベンチマークからGRU/言語タスクへの転移も未検証。
- **ParZC** — Zero-Cost Proxyの比較基準候補。Weight / Activation / Gradient / Hessian等から候補順位を推定する。CNN/ViT中心の実証であり、GRU・再帰状態への順位相関を先に検証する。公式実装は未確認。
- **Bi-EZP** — 基礎Proxyの集約構造をLLMが生成し、CMA-ESで係数を較正するProxy構築候補。DC-M向け基礎Proxyを用意した後に比較する。公開ArtifactはCIFAR-10の発見済みモデルと学習コードが中心で、Proxy発見フレームワーク本体は未公開。

### 条件付き・後段候補

- **APD** — 新しいProxyプログラム自体をLLMで発見する候補。Bi-EZPとは競合一辺倒ではなく、新規Proxy生成と既存Proxy集約で役割が異なる。任意コード実行を伴うため、P6のOS隔離・ブラインドコード検証または制約付きDSLが成立するまで実行しない。公式実装は未確認。
- **L²NAS** — NAS専用の連続Action Policy候補。PureJaxGCRL / LEOの独立Policy・評価バックエンド内で比較し、別の汎用RL基盤を重複導入しない。固定Action Spaceと十分な探索履歴が必要。公式実装は未確認。
- **Low-Rank Weight Sharing** — Supernet探索時の候補間干渉を抑える条件付き候補。現行TinyCharGRUへのLoRA常時導入とは別用途。DC-MでSupernetを構築し、共有重みの干渉が実測された場合に限り比較する。CNN以外の再帰モデルへの転移・公式実装は未確認。

### 比較・参照に限定

- **TART** — ONNX-Netと競合するグラフToken型Predictorの比較基準。DeepNets-1M中心の演算特徴・Laplacian Token化がDC-MのGRU状態・H-Net/NCM構造に適合するか未検証。ONNX-Netより先に導入する根拠は現時点で不足。公式コードあり。
- **TreeNAS** — Tree修復・trainability/generalization/complexityの多目的評価・Pareto進化の設計参考。DC-Mの再帰・共有重み・SkipをTreeだけで表すのは不適合。既存のPareto方針を置き換える別管理器は作らない。論文固有の公式実装は未確認。
- **D²GNAS** — GNN専用のDecoupled Differentiable Search参考。GumbelによるArchitecture Alphaと演算重みの分離は、同一Tensor契約を持つ限定候補でのみ参考にする。Effective Neuronの論理グラフとは役割が異なり、直接移植しない。公式コードはあるが依存が古く、LICENSE未確認。

### 横断的な置換判断

- これらの候補で、現行TinyCharGRU・TaskTree・Effective Neuron・MemoryWorkbench・VerifiedToolTraceStore・adaptive_widthを直接置き換えるものは現時点でない。
- 構造表現はGraphIRを第一候補、構造変更はLLMasTool型Tree変換を補完候補とする。
- PredictorはONNX-Netを第一比較対象、TARTを代替表現の比較基準とする。
- ProxyはParZCを基準にし、Bi-EZPを集約探索候補、APDを新規Proxy発見の後段候補とする。
- CoDA-NASは既存Workbench / TraceStoreの上に設ける知識形式として検討し、証拠保存機構を重複させない。
- L²NASはPureJaxGCRL / LEO内のNAS用Policy候補として扱う。
- TreeNASのPareto原理は既存のcore_design_philosophy.md §7.4と重なるため、別のPareto管理器を追加しない。
- すべての昇格はDC-M固有タスクの品質・忘却・latency p50/p95・peak memory・複数seed・checkpoint/状態互換性の実測を条件とする。


## Memory / Retrieval / DLM Repair候補（2026-12-07）

> Status: RESEARCH CANDIDATES ONLY. 研究・比較候補の追加であり、実装承認・実装順序変更ではない。

### PHBA + GateSight 複合候補

- **PHBA + GateSight-style Utility-aware Block Retrieval** — PHBAのQuery依存Block RetrievalとPrefix Stateを維持し、GateSight型のRecurrent Signal Utility PredictorをPHBA用に再学習して候補Blockを事前選別する複合案。Utility判定単位はToken Block単体ではなく、対応するPrefix Stateを含むペアとする。GateSightのQwen3.8/vLLM用Scorer重み・KV eviction実装を直接流用しない。
  - PHBA実装参照: https://github.com/ReyJerry/flash-linear-attention/tree/3c30a97e1179b185c4fb39daa26821e9e4aad102/fla/ops/phba
  - PHBA upstream PR（未マージとして確認した時点）: https://github.com/fla-org/flash-linear-attention/pull/1704
  - GateSight公式実装: https://github.com/hideinsewer/GateSight
  - 統合案: PHBA固有のgate decay / write strength / K,V norm / block集約特徴からUtilityを学習し、Utility prefilter後にPHBAのQuery-centroid top-kを実行する二段階Routing。
  - 学習ラベル案: Blockと対応Prefix Stateを同時に除去した場合の将来出力への影響（leave-one-out counterfactual）。これは提案であり、既存論文で複合検証済みではない。
  - 制約: PHBA側は確認した実装でuse_cache / past_key_values非対応。GateSightのKV page evictionをそのまま接続できない。Scorer overheadがRouting削減量を上回る可能性があるため、Kernel/Index側で候補探索自体を減らせるかを検証する。
  - DC-M適用: 現行TinyCharGRU / Effective Neuronを置換せず、独立したDLM/Attention実験経路として比較する。統合可否・速度向上は未検証。

## 学習・評価データ候補（2026-12-07）

> URLは取得元・配布元へのHTTP(S)リンク。データ本体の利用条件は、各配布物の個別ライセンス・利用規約を取得時に再確認する。

- **LongFaith** — 長文コンテキストにおける根拠忠実な推論の合成学習データ。長文参照・複数文書統合・根拠追跡の評価/学習候補。公式データ配布（Google Drive）: https://drive.google.com/drive/folders/1f2306gR41glW9PzO6dJz8X5J53XsSNtC 。公式モデル/データコレクション: https://huggingface.co/collections/cehao/longfaith-67b61f7b17ccb022c68ba22d 。論文: https://arxiv.org/abs/2502.12583 。公式リポジトリREADMEはMITを掲示しているが、Drive内の各データファイルに同一ライセンスが適用されるとは未確認。
- **BonaFide** — CoT/推論過程のFaithfulness評価用ラベル付きデータ。主データセット（3,066件）: https://huggingface.co/datasets/yoavgurarieh/BonaFide 。拡張版（19,459件）: https://huggingface.co/datasets/yoavgurarieh/BonaFide-Extended 。論文: https://arxiv.org/abs/2605.25052 。モデルが出したCoTを正解ラベルとして無批判に学習する用途ではなく、まず検証器・Faithfulness評価器の学習/評価に用いる。拡張版には判定者LLMの生の理由文も含まれるため、教師信号として使う場合はラベル漏洩・判定器バイアスを分離する。
- **Fashion-MNIST** — 28x28 grayscale・10クラス・train 60,000 / test 10,000の画像分類ベンチマーク。公式リポジトリ/データ: https://github.com/zalandoresearch/fashion-mnist 。TensorFlow Datasetsカタログ: https://www.tensorflow.org/datasets/catalog/fashion_mnist 。DC-Mの画像入力/Visual Tokenizer/Encoderの軽量な動作確認・比較用。長文推論やCoT Faithfulnessの学習データとしては扱わない。

## 推論修正・状態検証候補（2026-12-07）

> Status: RESEARCH CANDIDATES ONLY. 以下は比較優先度の整理であり、実装承認ではない。

- **Write-time State Verification** — 生成中に確定される検証可能な主張をオンライン監視し、外部Verifierの候補値スコアとcommit-step分布を用いて、後続生成に使われるActive Stateを依存テキストが形成される前に更新する候補。完成後の文章修正ではなく、誤った早期コミットによる後続誤りの連鎖を抑える。DC-Mではまず独立Verifier/State-Update Controllerとして設計比較する。現在のGRU hidden stateやNCM潜在状態へ直接上書きするのは、状態破壊・誤検証の伝播リスクがあるため初期案にしない。参照: https://arxiv.org/abs/2612.04227
- **DETECT-REMASK-REPAIR** — 既存の要約/応答のうち古くなった・根拠を失ったSpanを検出し、その部分だけ再MaskしてDLMで修復する局所編集候補。全面再生成より保持範囲を制御でき、AR出力への後処理としても報告されている。DC-MではDLM経路が成立した後の編集/修復ヘッド候補とし、一般的なGRU出力の常時後処理にはしない。修復箇所以外の保持率と新規誤り率を必ず測る。参照: https://arxiv.org/abs/2606.12807
- **Trajectory Corrigibility** — DLMのCanvas上で回答領域だけでなく、判断を拘束するRationale/中間Commitmentも再開放し、新しい証拠が判断を更新できる状態を維持する設計・評価候補。単なるAnswer Remaskingでは不十分で、Rationale自体が旧判断を再構成し得る。DC-MではDLMの再修正可能性・Evidence Update耐性の評価基準として優先し、独立した常時稼働モジュールとはしない。誤情報を与えた場合にも追従する実験結果があるため、訂正可能性と証拠の正しさを別々に評価する。参照: https://arxiv.org/abs/2611.29937
- **LOCKR** — DLMのHidden-State TrajectoryからStable-but-Wrong Lock-Inを検出し、追加計算の割当・修復Branch展開・Trajectory-aware Verificationで誤った早期収束を修正するTest-time Planner候補。DC-MではDLM推論時の選択的再計算/修復制御として比較価値があるが、現行GRU経路へ直接移植する対象ではない。Trajectory Corrigibilityが「新証拠で修正可能な状態を保つ」設計/評価なのに対し、LOCKRは「誤った収束を検出して計算を追加する」制御器として区別する。参照: https://arxiv.org/abs/2609.27220
- **SSR** — 略称のみでは対象研究・手法を一意に特定できないため、登録・評価を保留。正式名称または論文URLを確認してから比較する。

### 暫定比較優先度

1. **Write-time State Verification** — GRU/NCMを含む現在のDC-Mにも概念を移植できる余地があり、早期誤りの状態伝播を直接抑える。まず外部Verifierによる提案/承認型のState Updateとして小さく評価する。
2. **Trajectory Corrigibility** — DLMを採用する場合の重要な設計要件・評価軸。単独の機能追加より、Remasking/修復の正しさを測る基準として先に取り込む。
3. **LOCKR** — DLM経路限定の有望なTest-time Controller。Trajectory Corrigibilityの評価ゲートを満たした後に、計算割当と修復Branchの効果を比較する。
4. **DETECT-REMASK-REPAIR** — DLM経路がある場合に有用な局所修復機構。現行GRU主体の生成経路へは直接適用せず、修復品質・保持率・追加遅延の実測後に判断する。
5. **SSR** — 正式名称/一次資料の特定待ち。評価順位は未設定。

- いずれも現行TinyCharGRU / H-Net / NCM / Effective Neuronを置換する決定ではない。DLM経路の有無、状態表現へのアクセス、外部Verifierの独立性、誤検証時のrollback可能性を昇格条件とする。
