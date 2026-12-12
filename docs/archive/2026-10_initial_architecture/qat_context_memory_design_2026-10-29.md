# DC-M01: QAT・コンテキスト記憶・学習フィードバック設計

> **Historical design snapshot (2026-11-21):** QAT settings, tokenizer assumptions and command examples below belong to the 2026-10-29 model/config state. Current QAT availability and parameters must be read from the active source/config and the master plan. Retained for the original chunked-QAT and context-cost rationale.

更新日: 2026-10-29

## 目的

DC-M01 の現行モデルは文字単位 TinyCharGRU のため、Transformer LLM に一般的な attention/KV-cache 制御をそのまま持ち込まない。本変更では、現モデルに直接組み込める「4bitを想定したQAT」「チャンクごとの段階的適用」「圧縮重みの実評価」「履歴の粗いフィードバック表示と詳細値の分離」「生コンテキスト＋量子化表現」「短期の利用コストと長期の実測価値を比較する外部ポリシー」を用意する。

## QAT とモデルの保存

- `configs/experiment.json` は QAT を有効にし、段階4、チャンク256重み、1 optimizer step あたり新規1チャンクを設定する。
- 段階は1:8bit、2:6bit、3:5bit、4:4bit。段階4を直接指定でき、段階1〜3の通過は必須ではない。
- `ChunkedQATController` は初めに1チャンクを fake-quantize 対象にし、そのチャンクを以後の更新でも量子化対象に維持しながら、対象を1チャンクずつ広げる。すべてのチャンクが有効になった後は全モデルが fake-quantized forward を通る。
- fake quantization は学習時に量子化・逆量子化を模擬する。重みの本体はfloatのまま保持し、STEにより丸め演算をまたぐ勾配を流す。
- 各エポックで「float master」と「全重みを4bit proxyへ変換して復元したモデル」を両方評価する。QAT proxyの報酬・lossは量子化品質の診断値として記録する。現行の配備経路はfloatの model_state_dict を読むため、best/elite選択はfloat master側の報酬とlossを使う。将来TQ4を実際にロードする推論経路を追加した場合は、その経路を別途検証して選抜基準を切り替える。
- チェックポイントはfloatの `model_state_dict` を保持しつつ、`tq4_state_dict` にすべての浮動小数点テンソルをパックして格納する。
- `tq4_state_dict` にはfloatマスターのおおよそのバイト数、4bit nibble本体のバイト数、JSONとしてシリアライズした実サイズ、実効bits/value、float比のサイズ比も記録する。スケール値やbase64/JSONオーバーヘッド込みで圧縮効果を計測し、名目4bitをそのまま実保存効率とみなさない。

### 形式上の重要な区別

`DCM01_TQ4_PROXY_V1` はDC-M01内部向けの対称4bitパック表現であり、GGUFの正式なTQ4またはIQ4_NL/IQ4_XSではない。公開されているllama.cppの量子化型一覧では、TQ系列はTQ1_0/TQ2_0、4bitのIQ系列はIQ4_NL/IQ4_XSなどとして扱われている。将来GGUF/IQ4に出力する際は、対象ライブラリのブロック形式・スケール・符号化に合わせた専用変換器が必要で、このproxyを拡張子だけ変えて渡すことはできない。

## フィードバック領域

`src/learning_memory.py` の `FeedbackHistoryStore` は、内部の小数スコアをprivate領域に保持し、公開APIに返す履歴レベルを4値に落とす。

| 内部スコア範囲 | 公開レベル |
|---|---:|
| [-1.00, -0.75] | -1 |
| (-0.75, 0.00] | -0.5 |
| (0.00, 0.75) | +0.5 |
| [0.75, 1.00] | +1 |

境界値0は必ず-0.5へ丸める。公開履歴にはレベル・イベント識別子・時刻しか含めない。生スコア・期待値/出力などの詳細は `memory/private_learning/raw_feedback.jsonl` に分離して、可能な環境でディレクトリ0700・ファイル0600を設定する。これは一般メモリAPIとの分離であり、同じOSユーザーによるファイルシステム直接操作への暗号学的な防御ではない。

runtimeの `AdaptiveMemory` にも生のprompt、期待回答、生成回答、raw rewardを保存しない。そこにはプロフィール、遅延、経路、4値フィードバックを記録する。

## コンテキスト記憶と利用コスト

`memory/context_region/context_records.json` に、取り込んだ生テキストとGRU hidden-state列のTQ4 proxy sidecarを保存する。履歴保持数はUTF-8サイズ平均から自動決定する。

- 1件平均が512 byte以下: 最大5件
- 512 byte超〜4096 byte以下: 最大4件
- 4096 byte超: 最大3件

新規の記録は古い記録を押し出すFIFOの窓として動作する。生の文章は復元用に残し、hidden-state sidecarだけ量子化する。

アクセスごとの微細なコストは `base_penalty × growth_factor^(n-1)`、既定値は0.0005×1.5^(n-1)、アクセス単位の上限は0.01。累積コストも0.05に上限を設定した。測定された結果スコアから累積コストを差し引いた値をprivateフィードバックへ記録する。これは「コストを無視するようにモデルを欺く」ものではなく、長期的な利用価値を比較するための小さい観測可能コストである。

## 長期価値の比較ポリシー

`src/context_value_policy.py` の `ContextValuePolicy` は、同一タスク系統について「コンテキストなしのスコア」と「ありのスコア」を対で記録して、コンテキスト使用の実測平均利益を推定する。選択時は次を比較する。

`実測のコンテキスト利益 + 期待再利用価値 - 今回のアクセスコスト`

この値が正なら利用を選ぶ。利用経験が不足している場合、明示的に探索を許可した高難度タスクでは、既定で5回に1回だけ探索的に利用できる。探索は呼び出し側が明示的に許可する必要があり、自動で高難度課題を作り続ける仕様ではない。非公開の正確な値は保存されるが、public APIは利用判断・4値レベル・試行数だけを返す。

`select_context(...)` はこの判断を実際のコンテキスト選別へ接続する。利用が選択された場合に限って、同一タスク系統の直近記憶を上限つきで読み出し、「関連コンテキスト／現在の依頼」の合成プロンプトを返す。読み出した各記憶にはアクセスコストが記録され、その合計を現在の課題記録にも計上するため、課題終了時の `observe_outcome` は実際に利用した履歴のコストを差し引ける。利用を選ばなかった場合は、元のプロンプトだけを返し、履歴を読み出さない。

CLIで同じ経路を試すには、次の順に実行する。

```sh
python -m src.runtime_cli context append --family multi_step "前のタスクで検証した手順"
python -m src.runtime_cli context append --family multi_step "もう一件の関連コンテキスト"
python -m src.runtime_cli context-policy observe multi_step 0.1 0.5 0.8
python -m src.runtime_cli context-policy select multi_step 0.001 --difficulty=0.8 --reuse=0.05 --explore "次の課題を解く"
```

最後のコマンドは合成プロンプトを返す。現在の TinyCharGRU はこの区切り書式で学習されていないため、そのまま精度が上がるとは限らない。将来は選択結果を実行器に渡し、コンテキスト有無の対照試験結果を `observe` へ戻して、課題形式を段階的に学習データへ含める必要がある。

## コマンド

```sh
# 設定ファイルの値でQAT stage 4を実行（experiment.json で既定有効）
python src/train_sft.py

# 実験時のチャンクサイズ等を変更
python src/train_sft.py --qat-stage 4 --qat-chunk-size 256 --qat-chunks-per-step 1

# 生コンテキスト窓の要約 / checkpoint由来の新規コンテキスト追加
python -m src.runtime_cli context list
python -m src.runtime_cli context append "ここに保持するコンテキスト"
python -m src.runtime_cli context read RECORD_ID

# AI/一般メモリ側からは粗い4値履歴だけを見る
python -m src.runtime_cli feedback show 20

# 長期価値ポリシー：paired outcomeの記録、選択、公開要約
python -m src.runtime_cli context-policy observe multi_step 0.1 0.4 0.8
python -m src.runtime_cli context-policy decide multi_step 0.001 0.8 0.05 true
python -m src.runtime_cli context-policy summary
```

## 外部の設計根拠と適用範囲

- PyTorch QATは学習中にfake quantizationを挟み、重み/活性値の低bit数値を模擬する。丸めが微分不可能なため、一般にSTEなどで勾配を近似する。TinyGRUの今回の実装もこの原則を簡素に適用する。
  - https://docs.pytorch.org/ao/stable/workflows/qat.html
  - https://pytorch.org/blog/quantization-aware-training/
- 2026年のon-device LLM surveyは量子化だけでなくpruning、蒸留、低ランク適応、メモリ/キャッシュ管理を組み合わせ、Accuracy/Latency/Energy/Memoryを同時に評価する方針を整理している。DC-M01ではまずQAT proxyの精度、loss、メモリ形式を測り、Transformer用のKV-cacheやspeculative decodingはattention層が存在しない現在モデルには導入しない。
  - https://link.springer.com/article/10.1007/s10462-026-11538-1
  - https://link.springer.com/article/10.1007/s10462-026-11651-1
- llama.cppの現行量子化一覧:
  - https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/quantize.cpp

## 最新モデル設計から採用したもの／今は採用しないもの

2026年のオンデバイスLLM調査では、量子化、構造的プルーニング、蒸留、低ランク適応を組み合わせ、精度だけでなくAccuracy / Latency / Energy / Memoryを同時に計測する考え方が整理されている。QATについても、fake-quantizeと浮動小数点マスター重みの保持、STEによる勾配近似、学習後の変換を分けるのが基本である。今回の4bit proxy評価は、圧縮後の精度を選択基準へ戻す部分を採用したものだ。

現行TinyCharGRUは非常に小さい文字単位モデルなので、いくつかのLLM構成は現状では実装しない。

| 手法 | DC-M01での判断 | 理由 |
|---|---|---|
| QAT／圧縮後の評価 | 今回実装 | 重みサイズを落とした際の崩れを学習時に観測できる |
| 結果ログの粗粒度化＋詳細値の隔離 | 今回実装 | モデルが参照する失敗信号と監査用の詳細値を分離できる |
| 長期価値と微細コストの比較 | 今回は選択ポリシーを実装 | 小さな即時コストと、再利用による実測利益を別々に観測できる |
| 検証メトリクス／改善候補のロールバック | 既存機構を再利用 | 量子化で劣化した候補を採用しないための安全弁 |
| LoRA / QLoRA | 今は保留 | 小規模GRUでは低ランクadapterの追加管理コストが大きく、Transformer向け実装をそのまま転用できない |
| 構造的プルーニング | 今は保留 | GRUのゲート／隠れ次元を削るには形状・チェックポイント互換性・再学習の設計が要る |
| 知識蒸留 | 次段階候補 | teacherモデルと正解率・困惑度などを計測できるデータが必要 |
| Attention / GQA / KV cache圧縮 | 現行モデルには導入しない | TinyCharGRUにはattention層とTransformerのKV cacheが存在しない |
| 専用のTQ4/IQ4 kernel / GGUF writer | 次段階候補 | 内部proxyとは別に、公開フォーマットのブロック仕様・kernel・変換器の実装が必要 |

QAT以外に最も価値のある不足機能として、**実測でコンテキスト価値を学び、利用判断と実際の履歴読み出しを一体化するAPI**を追加した。これは将来のタスク実行器に接続しやすいが、現在のGRU自体に自律的な計画・ツール実行能力を与えるものではない。

## 制限と未完了事項

- proxyはpacked 4bit保存と復元、Q4近似モデルでの評価まで行う。正式GGUF/TQ4/IQ4出力、GPU/NPUの低bit専用kernelはまだない。
- raw feedbackの分離はAPIとUnixファイル権限の境界。管理者権限や同じユーザーによる直接ファイル読み出しを防ぐ完全なセキュリティ境界ではない。
- ContextValuePolicyは比較スコアに基づく決定支援であり、現行TinyCharGRUに計画能力や自律的なツール呼び出しを新規に付与するものではない。高難度課題の生成や対照実験の実行器は、将来のタスク環境に接続する必要がある。
