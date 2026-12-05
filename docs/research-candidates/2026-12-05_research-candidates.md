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
