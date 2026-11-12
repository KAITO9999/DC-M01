# メモリ検索・QAT耐性・HTML教師データ取込（2026-11-07）

## 1. メモリ圧縮の方針

この変更で優先したのは、原文の意味をぼかすことではなく、検索時に読む量を減らすこと。

### Canonical source と派生索引

- 正本: `memory/md_cache/manifest.jsonl` とMarkdown本文・gzip archive。
- 派生索引: `search-index.sqlite3`。term→record ID、元本文のSHA-256だけを保持。
- 検索: manifest metadataを走査し、SQLite索引から語彙一致数を得て、従来のscore式（lexical 0.65 / importance 0.25 / recency 0.10）で順位付け。
- hydrate: 上位limit件だけ正本本文を読み、hash検証後に返す。
- 回復: 索引欠落・hash不一致は正本から再生成。SQLite利用不能時は旧式の全本文走査へfallback。

索引は正本ではない。索引破損や削除で原文を失わず、Markdownのバイト列とgzip保存形式は維持する。日本語の2文字bigramを残すため、3文字以上を必要とするFTS5 trigram tokenizerではなく通常のinverted indexを採用した。

40件の履歴からlimit=2を検索するテストでは、Markdown本文読込数が40件から2件になった。実プロジェクトの20 active sessionsでも派生索引を作成し、初回はindex buildの20件＋返却上位5件で25 read、2回目以降は5件のreadに収まることを確認した。実索引は32KiB、mode 0600。manifest metadataの走査は残るため全体をO(1)にしたわけではないが、全本文の読込と再tokenizeを検索ごとに繰り返す経路は取り除いた。

## 2. 保存圧縮方式の比較

Termux端末で、現存する20個のMarkdown（結合後4,014 bytes）を9回計測し中央値を比較した。

| 方式 | 圧縮後 | 圧縮時間 | 展開時間 |
|---|---:|---:|---:|
| gzip level 6 | 666 bytes | 0.138 ms | 0.047 ms |
| zstd CLI level 1 | 671 bytes | 69.823 ms | 74.024 ms |

8倍に複製した人工コーパスではzstd CLIの圧縮率が有利になったが、プロセス起動を含む実測時間は約65ms前後だった。現在の小規模履歴に外部CLI依存を導入する利益はないため、保存圧縮はgzip/zlibを維持する。これは端末上のCLI実測であり、zstdライブラリ全般がgzipより遅いという主張ではない。

## 3. QAT／学習記録の保存耐性

本プロジェクトには別物の量子化経路が存在する。

- モデル重みQAT: fake quantization、STE、段階的bit schedule。学習時にモデル重みへ適用。
- 報酬QATコード: 4段階の補助ラベル。非公開ログには連続値 `raw_score` が残り、公開履歴はlevelだけを出す。
- AdaptiveMemory archive: JSONをzlib圧縮し、復元時に正確な値を保持。
- ContextMemoryRegion: 原文はraw textとして保持。FP32/FP16/FP8はGRU hidden-stateの数値sidecarに適用し、原文を量子化しない。

### 見つかった問題と修正

旧runtime結果レコードは最大64KiBを保持できたが、FeedbackHistoryStoreのdetails制限は32KiBだった。単一JSONレコードをそのまま移す旧経路では大きな結果が移行できず、一般記憶のscrubが失敗する恐れがあった。

修正後は次の順で安全に移行する。

1. 元レコード全体をJSON化し、zlib圧縮・Base64化。
2. 20,000文字単位のチャンクに分割し、各チャンクへ元payload SHA-256、record fingerprint、index/countを付けてprivate vaultへ追記。
3. 全チャンクを再結合し、Base64・zlib・SHA-256・record fingerprintを検証。
4. 検証成功後だけ、一般記憶のraw prompt/answerを短いsummaryへ置換し、AdaptiveMemoryの正本ファイルをatomic save。
5. 途中停止時は既存チャンクを再検査し、未保存分だけを追記する。全チャンクが揃う前に一般記憶は削除しない。

既存の単一レコード形式も読み取り互換を維持する。private vaultは同じOSユーザーのプロセスから暗号学的に隔離されているわけではなく、filesystem/API境界による分離である。

## 4. 評価値の責務分離

`src/foundations/evaluation/model_evaluator.py` はモデルが最初に生成した回答の診断値を返す。
`src/foundations/evaluation/tool_evaluator.py` はツール結果の独立検証値を返す。

結果には明示的な `evaluation_channel` と `authority` を付ける。SFT validation、REINFORCE rollout、runtime inference、self-reflection workerのモデル出力は `model_candidate` 経路に揃え、calculator等の外部ツール結果は `tool_result_verification` として分離した。runtimeの非公開評価記録にもmodel channelを付ける。ツールが正答を返しても、それをモデル自身の初回行動報酬として上書きしない。現時点では両評価器が同じ純粋な基礎比較関数を共有しているため、独立した採点アルゴリズムや信頼済みの外部評価器が完成したという意味ではない。分離できたのは評価データの出所・役割・報酬権威であり、将来採点ロジックを別々に発展させるための境界である。

## 5. HTML経由の外部教師候補取込

起動:
```sh
npx DC-M -html
```

dashboardのTeacher Data欄でHTMLファイルを選び、**Import HTML as candidates** を押す。外部HTMLを自動スクレイプするのではなく、下記の明示的なDC-M形式だけを取り込む。JavaScriptは実行しない。

```html
<!doctype html>
<html>
<head>
  <meta name="dc-m-teacher-id" content="teacher-or-dataset-id">
  <meta name="dc-m-model-version" content="teacher-model-version">
  <meta name="dc-m-source" content="source-uri-or-license-record">
</head>
<body>
  <article data-dc-m-task-id="task-001">
    <div data-dc-m-role="prompt">Question text</div>
    <div data-dc-m-role="answer">Expected completion</div>
  </article>
</body>
</html>
```

属性形式も使用可能:

```html
<article data-dc-m-task-id="task-002"
         data-dc-m-prompt="Question"
         data-dc-m-answer="Expected completion"></article>
```

制限: 最大1MiB、最大500 task、source/teacher/model-version必須。script/style内容は無視。重複は除外。取り込まれた行はすべてcandidate/pendingであり、HTML取込だけでは承認・学習投入されない。正しさの検証とpromoteは既存のteacher validation経路を通すこと。

## 6. CLI短縮表記

完全表記は互換維持し、短縮形を追加した。

| 短縮 | 意味 |
|---|---|
| `-c` | Core Runtimeの短縮入口。例: `npx DC-M -c status` |
| `-m` | Memory Foundationの短縮入口。例: `npx DC-M -m history list` |
| `-html` | HTML dashboard。教師HTMLはdashboard内で取り込む |
| 学習 `-c` | config |
| 学習 `-e` | epochs |
| 学習 `-b` | batch size |
| 学習 `-l` | learning rate |
| 学習 `-s` | seed |
| 学習 `-i` | init checkpoint |
| 学習 `-q` | QAT stage |

学習例:
```sh
npx DC-M ai native train -c configs/experiment.json -e 60 -b 16
```

短縮オプションはPython学習CLIでも利用でき、旧long optionも残す。設定メニューでは、実行器が未統合のNPUをユーザー選択肢から除外した。内部のNPU enum・旧設定のロード・resolver fallbackは後方互換性のため維持し、保存済みNPU設定には未統合でfallbackする旨を表示する。CPU/GPU、memory route、self-reflection、test profile、memory executorは有効な操作なので残した。重複表示と陳腐化したCLIコメントも整理した。

## 7. 学習候補の優先順位

既存のdataset調査を、短期の少量学習と長期の根本能力改善を優先する形へ整理した。

- 短期: CLEVR no-images + dSprites + ARC-AGI-1 train split。scene relation、2D因子、少数例からの規則抽出を低コストに学ぶ。
- 長期: MOVi-Dの容量計測済みsubset + procedural scenes。時間変化、遮蔽、depth、camera motion、3D stateを扱う。容量未確認の全量取得はしない。
- 長期の抽象規則補助: ARC-AGI-2 public train。3D/geometry教師の代用にしない。
- 中期: ModelNet10は短期hold-out評価で静的CAD形状とcamera projectionの対応が明確な不足と確認された場合だけ追加。

ARC evaluation splitをtraining/feedbackへ混ぜない。配布容量を確認できないMOVi-Dは1 shardの実サイズを測ってから取得量を決める。

## 8. 現段階の未実装・注意点

- learned semantic compressor（意味関係を学習して小さな表現へ写すもの）は未実装。extractive token-budget trimを安全なfallbackとして維持している。
- retrieval indexは語彙ベース。同義語・言い換え・長距離関係の検索精度を保証しない。index hit後はcanonical raw sourceへ戻る。
- ContextMemoryRegionは3〜5件の小さな窓であり、現時点での全文検索インデックス導入は利益が不明。
- zstdへ保存形式を置換していない。

## 9. 既存研究・実装との比較

### LLMLingua / LongLLMLingua / LLMLingua-2

Microsoft Research系の方式は、文章を単純に曖昧な要約へ変えるのではなく、重要度の低いtokenを予算制御付きで削る。LLMLinguaはcoarse-to-fineの選択とtoken間の依存を反映した反復圧縮、LongLLMLinguaはquery-awareな圧縮・並べ替え、LLMLingua-2はデータ蒸留によるtask-agnostic token classificationを採る。論文報告では最大20x圧縮などの結果があるが、モデル・評価データ・入力分布に依存し、DC-M01で同じ品質が出る保証ではない。

参照:
- https://aclanthology.org/2023.emnlp-main.825/
- https://www.microsoft.com/en-us/research/project/llmlingua/
- https://github.com/microsoft/llmlingua

採用判断: 現在のTinyCharGRUには適合した圧縮モデルがなく、トークン分類器の導入はモデル追加・tokenizer alignment・学習データ作成・意味保持評価を必要とする。現段階でruntimeの既定経路へ組み込まない。既存のextractive trimを残し、将来専用compressor checkpointを作成した場合にだけbenchmark candidateとして比較する。

### MemGPT / virtual context management

MemGPTは速い小さなcontextと遅い外部記憶を段階化し、必要時にデータを移動する仮想メモリ方式を示す。

参照: https://arxiv.org/abs/2310.08560

採用判断: DC-M01のcanonical Markdown + gzip archive + SQLite derived index + top-k hydrationは、データの意味を変えずに必要な層だけ読む同じ方向の設計であり、今あるシステムへより直接的に適用できる。

### Graphiti / temporal context graph

Graphitiはentity/relationshipとvalid-time・record-timeを分離し、vector/full-text/graph traversalを組み合わせる。古い事実を単純消去せず、無効化された期間も時系列で扱う。

参照: https://www.getzep.com/platform/graphiti/

採用判断: 同義語や長距離関係の検索が実データで失敗し始めた場合は、単純な類似度検索だけでなく、entity/relation/temporal edgeを正本へ紐づけるhybrid retrievalを候補とする。ただし現在のContextMemoryRegionは小容量であり、Graphiti相当のDB/embedding/graph stackは依存・RAM・運用コストが高い。今回の小規模履歴に導入する段階ではない。

### まとめ

今のボトルネックは意味のない本文を毎回読み直すことだったため、索引による候補選択だけを改善した。検索品質のボトルネックが意味表現や時間関係に移った時点で、LLMLingua系token compressorかGraphiti系hybrid indexを、hold-out task retentionと端末上latency/RAMを含めて比較する。保存正本をlossy表現で置き換えることはしない。
