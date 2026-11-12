# メモリ圧縮監査（2026-11-06）

## 現状：何が圧縮され、何が圧縮されていないか

### Markdown履歴キャッシュ

src/markdown_history_cache.py はセッションMarkdown全文と、版管理された不変artifactを保持する。セッションmanifestにはコンテンツhashが残る。履歴をアーカイブするときはgzipを使い、圧縮後が小さく、展開結果がbyte単位で一致した場合だけ元ファイルを置き換える。artifactは履歴統合の対象外で不変性を保つ。これは**損失のない保存圧縮**であり、意味圧縮ではない。

コンテキスト検索はactiveなセッションmanifestを走査し、以下の決定的なスコアで順位を付ける。2026-11-07に、全Markdownを読む従来経路をSQLiteの再生成可能な語彙索引へ置き換えた。索引はterm→record IDとcanonical manifestのSHA-256を保持し、候補順位は従来どおりmanifestのimportance/recencyと語彙重複から計算する。最終的に本文を開くのは上位limit件だけであり、原文とgzip archiveは変更しない。

索引はsource-of-truthではない。削除・破損時はcanonical Markdown/manifestから再構築し、source hashが異なるレコードは再索引する。SQLiteが利用できない場合は旧式の全走査へfallbackする。manifest metadataの走査自体は残るためO(record count)ではあるが、検索ごとの全本文読み込み・全本文tokenizeは除去された。


- queryとのlexical overlap: 0.65
- 保存済みimportance: 0.25
- 30日半減期のrecency: 0.10

raw記録の再取得可能性を保ち、日本語の部分文字一致も共有lexical tokenizerで扱える。SQLite FTS5 trigramは3文字未満の検索語を拾えないため、2文字bigramを使う現行日本語検索との互換性を優先して、通常のterm inverted indexを採用した。一方、検索は依然として語彙依存である。同義概念や関係構造が表層語を共有しない場合に低順位になり得る。manifestと索引metadataの走査コストは残るが、検索ごとの全Markdown本文読み込みは上位候補だけになった。


### 2026-11-07の非破壊改善

- `search-index.sqlite3` は派生索引のみを保存し、Markdown/manifestを正本として維持する。
- 新規セッションはmanifest追記後に索引化。索引書込み失敗時も正本を残し、次回検索で修復する。
- 既存manifest・gzip archiveを初回のみ読み直して索引を構築し、以後はhash一致を確認して本文を再取得しない。
- 検索結果のscore式（0.65 lexical / 0.25 importance / 0.10 recency）は変更していない。
- 実測では40件からlimit=2の検索で、canonical Markdown読み込みが40件から2件になった。これはread-count testによる実測であり、一般的な速度倍率を意味しない。
- zstd CLIはTermuxで利用可能だったが、小さな実キャッシュではgzipより僅かに大きく、起動オーバーヘッドも大きかった。外部プロセス依存を増やす便益がないため保存形式はgzip/zlibを維持する。

### 浮動小数点メモリ精度

src/memory_precision.py は数値tensorをFP32 / FP16 / FP8で保存し、現在の利用側にはFP32へ戻して渡す。TinyCharGRU.choose_memory_precision は次token entropyを正規化し、高不確実性ではFP32、中程度はFP16、低不確実性ではruntime対応時にFP8を選ぶ。

これは**ヒューリスティックな精度選択器**で、まだ校正されたメモリ圧縮方針ではない。次token entropyは、保存された事実・関係・状態が量子化後も保たれる証明にはならない。数値codecの復元誤差が測れても、意味の保持と同じではない。

### IQ4/TQ4メモリsketchベンチマーク

src/memory_codec_benchmark.py は決定的に生成した合成cluster vector上で数値sketchを比較する。vector誤差、cosine類似度、importance順位、top-k検索recall、serialized sizeを測る。元のmemory textは量子化せず別に保持する。さらに、合成vectorの結果が自然言語メモリの意味品質を証明しないことをベンチマーク自身が明記している。

したがって現行ベンチマークが確かめているのは**sketchの幾何特性とシリアライズ効率**であり、圧縮されたDC-Mメモリが実際の後続質問に同じ正答を返せるかではない。

## 主な不足

1. **lossless archiveはコンテキスト圧縮ではない。** gzipはディスク容量を減らすが、記録をモデルに読み込むときのtoken数は減らさない。
2. **入力圧縮はextractiveである。** prepare_intake_contextは語彙・構造を保つtrimであり、現在semantic_blur_applied=falseを返す。学習済みの低帯域意味表現を生成してはいない。
3. **精度選択はtask retentionに未校正。** entropyは代理指標にすぎない。token分布が高確信でも、長距離の事実関係や低頻度の重要関係が脆い場合がある。
4. **codec評価が合成データ中心。** 自然言語、日本語paraphrase、多段参照、相反記録、正確な数値・時間事実を合成memory-sketch benchmarkは扱っていない。
5. **圧縮率とtask utilityをつなぐ単一の評価がない。** 小さいvectorやsummaryでも検索・回答精度が大きく落ちれば利益にならない。

## 推奨する表現の分離

一つの表現で上書きせず、三層を別に保つ。

1. **Canonical source:** 元の文章、構造化event、正確なデータ。content hashとprovenanceを保持する。高優先度または外部検証済み記録は正確に再取得可能にする。
2. **Semantic working representation:** 圧縮したproposition、entity、relation、temporal state、uncertainty。各要素をcanonical sourceのoffset/IDへ結びつける。学習済み圧縮とcontext配分の候補はここ。
3. **Retrieval index:** record候補を探すためだけのlossy vector / sketch / low-bit表現。source of truthとして扱わず、hitしたら1または2層へ戻してから根拠として使う。

ユーザーのinterpretation-leverage構想に合わせるなら、モデルがより大きなsource windowを受け取り、コンパクトな中間表現を作り、その表現から推論・出力する。現在のdeterministic trimは安全なfallbackとして残す。将来のlearned compressorでは、単に語彙上重要な段落を残すのではなく、関係、制約、数値、例外、因果順序、provenanceを保持するよう学習させる。

## 既定変更前の評価

英語・日本語が混在する実記録からhold-out testを作る。paraphrase、代名詞/参照、多段関係、数値閾値、時系列、例外、矛盾、near-duplicateを含める。圧縮方式ごとに次を測る。

- 圧縮前後の実model-token数。
- task exact-match / structured-answer accuracy。
- 重要事実・関係の保持率。critical-negativeや例外のrecallも含む。
- retrieval precision@k / recall@k。
- source traceability（復元した主張がcanonical recordへ戻れるか）。
- latencyとpeak memory。
- lossless経路ではraw-source hash一致。

tensor cosineだけでなく、**task utilityとcontext token数・latencyの関係**を見る。hold-out task retentionが許容範囲を保つところだけ低精度・高圧縮を選ぶ。外部human/tool評価はmodel self-assessmentから分離し、優先度変更は明示された承認済み外部priority levelを通す。

## 次の推奨実験

既存cacheを置換したりFP8を全体既定にしたりしない。まず非破壊のsemantic-memory benchmarkを作る。

- 日本語と英語を混ぜた実メモリ100〜300件。
- 既知の構造化正答を持つquery / paraphrase / multi-hop / contradiction probeを生成。
- raw Markdown、extractive trim、proposition/relationship summary、FP16/FP8 retrieval sketch、既存IQ4/TQ4 sketchを比較。
- 検索候補は必ずoriginal contentへresolveする。
- tokens saved、exact-answer retention、critical-fact recall、p95 retrieval latencyを報告する。

これにより、語彙retrieverを改善すべきか、learned semantic bottleneckを導入すべきか、数値index圧縮だけでよいかを分離判断できる。これらは別のボトルネックであり、単一の「memory compression」スコアに混ぜない。
