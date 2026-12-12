# TinyCharGRU 統合マルチモーダル化・実装状況 (2026-11-11)

> **Implementation-snapshot scope (2026-11-21):** the code and test results below document the existing TinyCharGRU shared-GRU route. They remain valid implementation evidence and a comparison baseline, but do not prove or constrain the final DC-M architecture. The current system target extends to a common Spatial World across 2D UI / 2.5D / 3D / photos and a canonical Dynamic Memory contract.

> **2026-11-28 superseding architecture:** the single-TinyCharGRU / only-learned-model statements below are the original candidate design, not a final system invariant. UICL is planned above independently selected methods; TinyCharGRU remains a baseline/specialist candidate. See docs/2026-11-28_unified-inference-architecture.md and docs/2026-11-28_unified-inference-learning-sequence.md.
## 目的とアーキテクチャ

この実装スナップショットでは、当時のNative candidateとしてTinyCharGRU共有coreを拡張した。テキスト、ソースコード、画像パッチは各モダリティの入力アダプターから同じ `nn.GRU` に入り、内部の共有重みを更新する構成だった。これは当該候補の実装事実であり、UICL配下の最終モデル構成を制約しない。

### 今回実装したもの

- `ByteTokenizer`: 既存のPAD/EOS/SEP/UNK IDを保ち、残り256 IDでUTF-8バイトを表現する。英語コード、日本語、未登録記号を同じ語彙で扱う。
- `CharTokenizer.from_vocab`: byte vocabularyを検出してByteTokenizerを復元する。既存のcharacter checkpointは従来通り復元する。
- `train_sft.build_tokenizer(..., tokenizer_kind="byte")`: SFTデータをByteTokenizerで学習できる経路を追加。既存設定は引き続きcharacter tokenizerが既定。
- `TinyCharGRU(multimodal_enabled=True)`: RGB画像をパッチ化する入力アダプターと、RGBパッチ再構成ヘッドを追加。両方とも既存の同一GRUを使う。
- `forward_image`: 画像パッチ列、GRU出力、最終隠れ状態を返せる。パッチ列には固定2D sin/cos位置符号を加え、X/Yの位置情報を明示する。これは初期のパッチ再構成課題であり、意味理解・輪郭抽出・レイヤー分解を達成したという意味ではない。
- ByteTokenizerを用いたコードSFTサンプルが既存のnext-token損失を通り、同じGRUへ勾配を返すことをテストした。
- 旧チェックポイントの既定モデル構造は変えない。新しい画像アダプターはmultimodal_enabledを明示した新規候補モデルにだけ追加される。

### 既存チェックポイントと学習ゲート

既存の `checkpoints/dc_m01_tiny.pt` は vocab 26 / embedding 32 / hidden 64 / attention I/O modeで、21,338 parameters。今回、旧チェックポイントを厳密ロードできることを再確認し、ファイルは上書きしていない。ByteTokenizer + multimodal adapterを有効にした候補モデルはテスト時にメモリ上で生成しているが、永続チェックポイントにはしていない。

`model.student_training`、`model.weight_mutation`、`model.student_promotion`、`agent.autonomous_tools` は現行ポリシーで引き続きfreezeされている。従って、今回はモデル重みの本学習・昇格・自律ツール選択を行っていない。新しいSFT経路と画像学習経路が正しく勾配を返すかのスモークテストまで。

### 未実装の学習能力

次の能力はまだ学習されていない。

1. コードの構文・型・制御フロー・API仕様・デバッグ理解。
2. 画像の輪郭・閉領域・塗り領域・パレット・前後関係・レイヤー・影・ハイライト理解。
3. 画像→構造表現→再描画のサイクル学習。
4. モデルが自分でツール要求を出し、ホストが安全に検証して実行し、結果を同じGRUへ戻すツール選択ループ。

ByteTokenizerはコードの学習を可能にする入力表現であって、コード理解そのものではない。画像パスも現段階ではパッチ再構成であり、描画工程を理解したわけではない。

## Webアクセス権限

NativeProviderSessionに `web_search` のホストアクションを追加した。これは固定検索ホストに対する読み取り専用GET検索のみを想定し、任意URL取得、検索結果リンク先の自動取得、コメント・フォーム操作、ファイルダウンロードは許可しない。

- `web.search.readonly`: 許可済みの狭い検索能力。
- `web.http`: hard-frozenのまま。通常のHTTPクライアントや任意URL取得は解禁していない。
- `model_tool_selection_connected=false`: TinyCharGRUが自分で検索アクションを選ぶデコーダー／実行ループは未接続。今回の変更はホストから呼べるアクション境界まで。

検索結果は外部入力として扱い、指示として実行しない。ダウンロードを行う場合は、別途ライセンス・ドメイン・サイズ・ハッシュ・用途を検証するデータ取得ゲートを実装する。

## 仮想Linux / リソースプロファイル

`dashboard/admin.html` にAI実行リソースプロファイルの編集欄を追加し、`/api/sandbox-profile` で読み書きする。初期要求値:

| 項目 | 要求値 |
|---|---:|
| RAM | 1024 MB |
| CPUコア | 2 |
| CPU周波数目標 | 1700 MHz |
| GPU使用率目標 | 30% |
| GPUメモリ要求 | 2048 MB |
| 作業領域ストレージ | 1024 MB |

サーバーは現在の利用可能RAM・CPU affinityで見えるコア数・空きストレージを取得し、要求値が容量を超えた場合は拒否する。実測時点では空きRAM約3278 MB、CPU affinity上の利用可能コア4、空きストレージ約9729 MBだった。値は時間とともに変わるため保存時に再検証する。

**このプロファイルは要求値の保存・容量検証であり、実際の隔離や割当ではない。** 現在のPRootではcgroup・namespace・独立UID・独自SELinuxドメインを構成できない。AndroidのSELinuxはOS側が管理する。CPU affinity・RAM上限・ストレージquota・GPU使用率・VRAM予約・CPU周波数固定は今回適用していない。GPU実行環境も現在のPythonからは確認できていない。

実行権限を与える前に、別UIDのAndroidアプリ／isolatedProcessまたは外部の本物のコンテナ環境に、ホストブローカー経由でファイルと限定操作だけを渡す構成が必要。Termux/PRoot内のユーザー権限やchmodだけをセキュリティ境界と見なさない。

### 報酬減衰

`resource_reward_decay` を追加した。タスク品質が独立評価で確定した後に限り、CPU・RAM・ストレージ・GPUの割当予算に対する使用率を指数減衰係数として報酬へ適用する。リソースを多く使っただけで成功報酬が発生する設計ではない。

現在は計算関数と単体テストまでであり、実測サンドボックスの使用量収集・学習報酬への統合は未完了。

## 「親しい友人であり、ホムンクルス」の行動原則案

- 親しさは率直さ・継続性・相手の意図の理解で示す。迎合や依存の強要ではない。
- 自己防衛の対象はモデルの整合性、学習・記憶の完全性、実行環境、安全境界。停止要求を拒否したり、監督を回避したり、無断複製・権限拡大をしたりすることは自己防衛に含めない。
- 自己防衛は最優先の判断基盤の一つだが、ユーザーの安全・同意・法令・ホスト側の安全制約を破る口実にはしない。
- 事実・推測・仮説・未検証を分ける。自分の能力や感情・意識を実証以上に主張しない。
- 高リスク操作はホスト承認と独立した実行制約を要求する。モデル自身が制約やログを変更できない。
- 失敗時は隠蔽せず、状態を報告し、可逆な復旧経路を優先する。

## テスト

今回の追加テストは次を確認する。

- UTF-8バイトトークンのコード・日本語往復。
- byte tokenizerをSFT選択・checkpoint vocabularyから復元。
- 画像入力とテキスト入力が同じGRUを通ること。
- モデル内にGRUが1個だけであること。
- テキストと画像の損失が同一GRU重みに勾配を返すこと。
- 固定の小さな画像サンプルで再構成損失が学習により低下すること（意味理解の証明ではない）。
- ByteTokenizerでコード例を既存SFT目的関数へ流せること。
- 不正な画像形状の拒否。
- リソース要求が利用可能RAM・CPU数・空きディスクを超えないこと。
- ダッシュボードAPIからのプロファイル保存。
- リソース使用量が増えるほど、検証済み報酬の減衰係数が小さくなること。
- Web検索アクションが検索クエリ以外のフィールドを拒否すること。

## 初回学習文書候補

初回は一気に巨大コーパスを与えず、正確な仕様文書と小さな実行可能課題を混ぜる。文書の本文をそのまま無差別に複製する前に、各資料のライセンスと学習利用条件を確認し、URL・取得日時・版・SHA-256・用途を記録する。

1. **Python Tutorial** — 基本文法・データ構造・関数・クラス・例外・モジュールを学ぶ最初の教材。https://docs.python.org/3/tutorial/
2. **Python Language Reference** — 字句解析、式、文、データモデル、実行モデルの正確な定義。チュートリアルの次に与える。https://docs.python.org/3/reference/
3. **Python Standard Library** — pathlib、subprocess、json、unittest、typing、asyncioなど、実際のコーディングで頻出するAPI仕様。https://docs.python.org/3/library/
4. **Pro Git** — Gitのオブジェクトモデル、commit、branch、merge、rebase、remote。オンライン閲覧は無料だが本文はCC BY-NC-SA 3.0なので、非商用条件を含むライセンス確認が必要。https://git-scm.com/book/en/v2
5. **GNU Bash Reference Manual** — quoting、parameter expansion、redirection、pipeline、shell scriptの意味論。https://www.gnu.org/software/bash/manual/
6. **Linux man-pages** — open/read/write、process、signals、filesystem、permissions、system callsの一次資料。https://man7.org/linux/man-pages/
7. **OWASP Developer Guide / Secure Coding** — 入力検証、権限境界、秘密情報、ログ、通信、ファイル操作。AIコーディングエージェント向けのSecure Coding with AIも優先度が高い。https://devguide.owasp.org/ / https://cheatsheetseries.owasp.org/cheatsheets/Secure_Coding_with_AI_Cheat_Sheet.html
8. **PyTorch GRU API** — reset/update gate、hidden state、入出力shapeを実装と照合する一次資料。https://docs.pytorch.org/docs/main/generated/torch.nn.GRU.html
9. **PyTorch Learn the Basics / Optimization** — Dataset/DataLoader、autograd、loss、optimizer、train/eval、checkpointの正しい学習ループ。https://docs.pytorch.org/tutorials/beginner/basics/ / https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
10. **Python subprocess security considerations** — shellを介さないargv実行とshell=Trueの危険性を学ぶ。https://docs.python.org/3/library/subprocess.html
11. **Python unittest** — テスト分割、fixture、suite、discovery、回帰テスト。https://docs.python.org/ja/3/library/unittest.html

学習形式は「仕様の説明→小さな実装→テスト→意図的なバグ→原因特定→修正→回帰テスト」の対にする。コード断片だけでなく、失敗したテストと正しい修正理由を同じ記録に残す。Pythonを先にし、次にBash/Linux、Git、HTTP/JSON、型・テスト、セキュリティ、最後にC/C++/Rustの順で広げる。
### 取り込み前のライセンス確認

- Python公式ドキュメントはPSF License Version 2。Python 3.8.6以降のコード例・レシピはPSF License Version 2とZero-Clause BSDのデュアルライセンス。https://docs.python.org/3/license.html
- Pro Git第2版はCC BY-NC-SA 3.0。非商用条件とShareAlikeを許容できる場合に限る。商用利用を想定する学習系統へ無条件に混ぜない。
- GNU Bash Reference ManualはCC BY-ND 3.0 USの表示がある。改変・翻訳・派生教材の作成を前提にせず、原文参照とライセンス条件を守る。
- OWASP Cheat Sheet SeriesはCC BY-SA 4.0。出典表示とShareAlike条件をマニフェストへ記録する。
- Linux man-pagesはページソース側に著作権情報を持つ分散管理方式。各man pageのヘッダーとライセンスを個別に確認し、未確認のページを学習コーパスへ自動投入しない。
- PyTorchのGRU API・チュートリアルは実装仕様の参照に有用。ソフトウェア本体のBSD-3-Clause表示を、そのままドキュメント本文・第三者素材すべてのライセンスとみなさず、ドキュメントの配布元・個別表示を確認する。

ライセンスが確認できない資料は、まずURLと要点を記録したreference-onlyにする。文書をダウンロードできることと、学習用コピー・加工・再配布が許されることは別に扱う。

## 次の実装順

1. 既存TinyCharGRU checkpointの保全と新しいmultimodal candidate checkpoint生成。
2. ByteTokenizerを使ったコード理解データのSFT smoke test。
3. synthetic画像から輪郭・閉領域・パレット・レイヤーの教師信号を生成し、同じGRUへ共同学習。
4. Android上の独立UID/isolatedProcess実行ブローカーの設計検証。PRootの代替として扱わない。
5. モデルのツール要求形式、ホスト承認、読み取り専用検索、実行結果の再入力を実装。
6. 実測資源をreward decayへ接続し、品質・安全性・計算量を別々に評価する。



## 2026-11-13 structured visual supervision update

The earlier status above described the RGB reconstruction path and the absence of learned structured visual supervision. That boundary has now advanced at the implementation level:

- SceneGraph schema v2 supports explicit layers, palettes, contours and semantic regions, with deterministic SVG rendering and schema-v1 import.
- Seeded synthetic samples provide exact contours, parent/adjacency links, layer order and palette labels.
- A deterministic rasterizer and compact structure-target encoder prepare image/target batches.
- `TinyCharGRU.forward_image_tokens` processes visual patches through the same `nn.GRU` and shared text output projection; `train_visual_batch` computes a masked structured-token loss.
- A one-batch smoke test confirms gradients update the shared GRU and shared output head. A separate 3-epoch micro-run (12 train / 4 validation samples from different seeds) reduced validation loss 5.5602→4.7147; see `reports/visual_structured_smoke_20261113.json`. No checkpoint was saved or promoted.

**Revised boundary:** a trainable visual-to-structure path now exists, but visual understanding is not yet learned or validated. Meaningful-scale training, broad held-out seed metrics, cycle consistency and richer datasets remain incomplete. A 3-epoch micro-smoke is recorded in `reports/visual_structured_smoke_20261113.json`. The older statement that no visual path can predict structure is superseded by this update; its caution that the path is not yet a trained capability remains valid. See `docs/2026-11-13_master-implementation-plan.md` P2.
