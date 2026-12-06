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
