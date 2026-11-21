# P6進入前の学習方法比較・研究メモ (2026-11-13)

## 0. 目的と結論

この文書はP3〜P5を本格実装した後、DC-M v1.0の構造整理・最終検証を終えてからP6（配置・backend・OS隔離）へ進むための事前資料である。ここで候補を集めるが、学習器の置換や本格的なモデル学習はまだ行わない。

**現時点では、現在の学習方法が既存手法より優秀だとは判断できない。** P1のStage A〜Dは、混合言語・ラベル汎化・未知言語識別を狙う合理的な仮説だが、データ収集・学習・比較実験をまだ行っていない。したがって優劣の判定は未実施であり、次の比較実験で確定する。

## 1. 現在のDC-M学習経路

### 現状の実装根拠

- src/ai/native/train_sft.pyはprompt/completion形式の教師データを読み、completion token単位のCross Entropyを使ってteacher-forced SFTを行う。
- 各epochで学習recordの順序をshuffleする。validation loss / exact-match系の指標を観測し、checkpoint/elite poolを管理する。
- gradient normを1.0でclipしてからoptimizer stepを行う。
- rl_stepsを設定した場合のoptional REINFORCE phaseと、validation劣化時に更新をrejectして元のmodel/optimizer stateへ戻す保守的な更新判定も実装されている。
- SFTデータではpromptとcompletionが主な学習契約。P1の言語ラベル・割合予測はcompletion側へ明示する設計である。
- CharTokenizerとByteTokenizerの両方がsrc/ai/native/model.pyに存在する。しかし現行主要checkpointはvocab 26のCharTokenizerであり、JSON記号・多くのコード記号を表せないことを実測済み。ByteTokenizerは候補であって、現行checkpointをそのまま置換できるわけではない。
- 現在のNative checkpointは約21K parametersのTinyCharGRU系。CodeRL / RLEF等の大型Code LLMでの結果を、そのまま同規模GRUへ外挿してはならない。
- P1 Stage A〜Dの実データ収集・学習は未実施。現在あるのはdataset writer / mask schedule / evaluation gateの実装であり、汎化精度の実績ではない。

## 2. 研究・実装方式の比較

### 2.1 Curriculum learning（易→難、混合、hybrid、adaptive）

**小規模Code LMに直接関連する証拠:** Naïr et al.（ACL 2024）は約1M parameterのdecoder-only code LMを対象に、ソフトウェア指標から難易度を算出し、incremental / sequential / hybrid / all-levels baselineを比較した。論文要約では、code execution accuracyにはカリキュラムの効果が見られ、hybrid scheduleがmedium/hard領域で良い結果を示す一方、code completionへの効果はより小さいと報告されている。

**注意:** これは本件に近い規模感のコード学習研究だが、対象言語・モデル・dataset・difficulty metricはDC-Mと同一ではない。Stage A→Dの固定順序が最良という証明にはならない。

**一般LLMの近年の知見:** Jia et al.（ACL 2026）は数学推論の制御実験で、forward / reverseのどちらかが全体に優れるわけではなく、問題難易度・model surprisal・confidence margin・predictive uncertainty・decision variabilityのような複数尺度とモデル能力に依存すると報告している。これはコード課題に直接適用した結果ではないが、「簡単な順に並べれば常に良い」という仮定を避ける根拠になる。

**DC-Mへの判断:** A〜Dの段階設計は保持する。ただし各stage内は固定順序だけにせず、easy/medium/hardの少量混合を含むhybrid variantと、model uncertaintyに応じて次の課題を選ぶadaptive variantをP6前の比較実験に加える。Stage昇格は独立holdoutでのみ行い、学習に使った同一課題の繰り返し正答を汎化の証拠にしない。

### 2.2 Next-token code pretraining vs 現行SFT

- **Next-token code pretraining:** 大量のraw codeから文法・識別子・構文・局所的なtoken分布を広く学べる。欠点は十分な品質・量のコーパス、長い学習時間、source/license/near-duplicate管理が必要で、自然言語のtask instructionや要求解釈を直接学ぶとは限らない。
- **現在のSFT:** タスク要求と期待される回答を直接対応付けられ、小規模で監査しやすい。欠点はteacher completionの表層模倣になりやすく、実行結果・テストfeedbackを活用しないと意味的正しさが不足する。
- **推奨:** いきなり片方へ全面置換しない。次の比較は同一token budgetで、(A) SFT only、(B) raw code next-token warmup→SFT、(C) language-mixed next-token＋SFTを行う。21K規模で大量raw corpus学習が効くかは未確認であり、まず少量のcontrolled corpusで測る。

Code mixtureにはreasoning/compositionalityを改善する面と、純粋な自然言語・world knowledgeを悪化させる面があり得るという2025年のGoogle Research実験がある。P4の自然言語能力を守るには、code-only trainingへの偏りを避け、自然言語・説明・意味分解のreplay比率も測る必要がある。

### 2.3 Code-specific denoising / identifier-aware objectives

CodeT5は、単なる次token予測/SFTとは異なるcode-specificな事前学習目的を採用している。

- Masked Span Prediction: code/text中のspanを隠し復元する。
- Identifier Tagging: tokenがidentifierかどうかを識別する。
- Masked Identifier Prediction: 同じ識別子の出現をまとめて隠し、文脈から復元する。
- NL↔PL dual generation: 自然言語説明とコードを相互変換する。

これはDC-Mの「コード構造理解」と「意味分解」に近い候補である。一方、CodeT5はTransformer encoder-decoderでの実績であり、TinyCharGRUでの有効性は未証明。

**DC-Mへの候補:** 新たなrecurrent coreは増やさず、同じGRUと共有token headに、span recovery / identifier tag / identifier recovery / code-to-description / description-to-codeのtask prefix付きSFT objectiveを追加する。現行方式と同じデータ・同じtoken budgetで比較してから採否を決める。

### 2.4 Unit-test / execution feedback / RL

**CodeRL（NeurIPS 2022）:** SFTの正解コードだけで学習すると、problem specificationに含まれるunit test等の情報を十分に活用できない課題を指摘。actorとfunctional correctnessを推定するcriticを組み合わせ、unit-test feedbackを使って再生成・改善する方式を提案している。

**RLEF（ICML 2025）:** code synthesisで実行feedbackを利用するRL方式を提案。モデルが複数回の生成・実行結果を受け、前の回答を改善する能力を学習する。8B / 70B parameter modelで評価されており、21K GRUへ直接の性能外挿はできない。

**DC-Mへの判断:**
1. P0/P6のOS隔離が完成するまでは、モデル生成コードを自由実行しない。
2. 隔離後の初期段階はRLより、固定unit testによる候補reject / rerank / correction traceを先に導入する。
3. PASS/FAILだけでなく、どのtestが失敗したか・compile error・resource use・変更後の結果をVerifiedToolTraceStoreへ保存する。
4. そのtraceで教師ありfeedback learningを試した後に、低予算のpolicy-gradient/REINFORCEを比較する。現在のoptional rl_stepsを有効にする場合も、validation regressionでrollbackする条件を維持する。

### 2.5 Multilingual / label prediction objective

- 現行案はlanguage identificationをcompletion内の明示的な回答として学ぶtext-to-text objective。
- CodeT5のidentifier-aware taskは、コード内部の識別子・構造へ補助監督を与える候補。
- 多言語NLPのcode-switched language identity supervisionではlanguage-ID補助lossの改善報告があるが、自然言語のcode-switchingとprogramming-language識別は異なる課題である。直接の証明ではないため仮説扱いにする。
- Stage Dのlanguage-prediction-only taskとhard code challenge内の共同taskを分けて評価し、「言語名を当てること」と「その言語で正しいコードを理解/生成すること」を独立指標にする。
- 余裕があれば、language classificationをcompletion tokenに書かせる方式と、shared GRU hidden stateから小さな補助分類lossを付ける方式を比較する。補助headを追加する場合もGRU coreを増やさない。

### 2.6 Data quality / deduplication / replay

SantaCoderの研究報告ではnear-duplicateをより強く除去することが性能改善につながった一方、GitHub starsの多いrepositoryを選ぶことが性能向上を保証しなかった。したがってstarsや人気度を品質代理にせず、以下をdataset gateにする。

- source URL / license / version / retrieval date / content hash
- exact hash dedup + near-duplicate detection
- repository / task template / source family単位のtrain/valid/test分離
- benchmark problemと同じ原題・翻訳・test variantをtrainへ混入させない
- 各言語のtoken/byte比率だけでなくtask family・難易度の偏りも監査

StarCoder2 / The Stack v2は多言語repositoryだけでなく、pull request、notebook、documentationなど複数のsource typeを組み合わせ、source lineageを提供している。ただし3.3〜4.3T tokenの大規模学習の成果であり、現行小規模GRUの現実的なデータ量・訓練費用の根拠にはならない。

Stage A〜Dの後方stageで前言語の能力が失われないよう、過去言語のreplayを維持する。replay比率は固定で決め打ちせず、language別 regressionとtotal token budgetを見て調整する。

## 3. 比較表：現行方式を何と比べるか

| 方式 | 強み | 主な弱点/コスト | DC-Mでの扱い |
|---|---|---|---|
| 現行prompt/completion SFT | 小規模・監査容易、instructionに直結 | 正解の模倣に偏り、実行feedbackなしでは意味的正確性が不足 | 基準baselineとして保持 |
| Raw-code next-token warmup | 構文・token統計を広く獲得 | corpus量・学習費用・source品質に依存 | SFTとの同budget比較候補 |
| Code-specific denoising/identifier tasks | 構造・識別子・spanの理解を直接監督 | Transformer研究からの転用でGRU効果は未検証 | shared-GRU multitask候補 |
| Fixed sequential curriculum | ステージの説明とデータ管理が簡単 | Stage境界で忘却/急な分布変化が起きうる | 現Stage A〜Dの基準 |
| Hybrid + replay curriculum | 易/中/難と既習言語を混ぜ、急激な分布変化を緩和できる可能性 | 混合比率の探索が必要 | 優先比較候補 |
| Adaptive uncertainty curriculum | 学習中の能力に合わせて問題選択 | uncertaintyのcalibrationと実装が必要 | P6前に小規模ablation |
| Unit-test feedback / RL | 仕様に対する機能的正しさを直接扱える | 安全runner・実行費用・誤ったtest/rewardへの過適合 | 隔離後に段階導入 |
| Language-ID auxiliary loss | コード言語の識別能力を独立に鍛える | 言語名当てがコード理解の近道に偏る恐れ | Stage Dのtext-to-text方式と比較 |

## 4. P6前に実施すべきcontrolled ablation

同じmodel init、同じdataset source、同じtoken/update budget、同じ評価seedを揃え、次を比較する。

1. **Ordering:** random mixed / fixed A→D / hybrid easy-medium-hard / uncertainty-adaptive.
2. **Replay:** 既習言語のreplayなし / 固定token比率 / 忘却検出に応じたreplay.
3. **Objective:** SFT only / raw-code next-token warmup + SFT / identifier-span auxiliary tasks + SFT / isolated execution feedback.
4. **Language supervision:** completion内のlanguage label / label prediction-only task追加 / shared-state auxiliary classification objective.
5. **Tokenizer:** current char vocabulary / ByteTokenizer / code-aware BPE候補。実測する指標は平均sequence length、unknown rate、token throughput、punctuation preservation、task accuracy、checkpoint migration cost。
6. **Difficulty metric:** static syntax/AST metrics / model surprisal / confidence margin / predictive uncertainty / decision variability / hybrid.

比較時の必須指標:

- code correctness: test pass@1 / exact output / compilation rate。perplexityやcompletion lossだけで正しいプログラムの代わりにしない。
- language identification: per-language accuracy / macro-F1 / confusion matrix / unknown accuracy。
- Generalization: unseen problem / unseen template / unseen API / cross-language transfer。
- Retention: 各旧言語の回帰、forgetting score、replay cost。
- Efficiency: token/byte budget、optimizer steps、wall time、peak RAM、energy/thermal、回答長、sampling数。
- Robustness: prompt wording perturbation、syntax variants、mixed-language snippets、misleading comments。

最低でも3 seedsか複数独立holdout windowsを使い、結果が1回の偶然に依存しないようにする。低予算の場合は先に2 seedsのscreeningを行い、勝ち候補のみ3+ seedsへ進める。

## 5. 評価データの候補

- **Exercism problem-specifications:** 課題文とcanonical test metadataの候補。Repository / trackごとのLICENSEを確認し、特にAGPLやCC BY-NC-SAなどMITと異なる条件を混同しない。
- **MultiPL-E:** HumanEval/MBPP由来の問題を18言語に広げ、同じ問題を複数言語で比較できる候補。翻訳・変換したbenchmark instance間の漏洩を防ぐ。
- **Multi-SWT-Bench (2026-09):** Python / Java / TypeScript / JavaScript / Go / Rust / C / C++のissue-to-reproduction-test benchmark。Stage DのJS/TS導入後や、repository/testの難しい問題を評価する候補。
- **独自holdout:** 既存benchmarkの原題を丸ごと使わず、同じ概念でも別の入力・制約・APIで新規生成した課題を併用する。

Benchmarkの原文や正解コードを無断で学習用コピーへ取り込まない。各source license / usage policyを調べ、評価用問題の正解はtraining pipelineから隔離する。

## 6. 現時点の推奨

**置換を決める段階ではない。** P1で実際に学習を始める場合の基準は、Stage A〜DのSFTカリキュラムを保持しつつ、次の二点を追加測定すること。

- 固定のstage sequenceだけでなく、hybrid difficulty + replayを低コストで比較する。
- Stage C以降の難関問題で、SFT正解模倣だけでなくunit-test feedbackが正答率を押し上げるかを、隔離runnerが利用可能になった後に測る。

実験で改善が確認された方式だけをactive pathへ採用し、改善しない方式はexperimentalとして分離する。学習手法の採否とP6のメモリ配置/backend選択を混同しない。P6では実測された学習時/推論時resource profileを使う。

## 7. References

1. Naïr et al., **Curriculum Learning for Small Code Language Models**, ACL 2024. https://aclanthology.org/2024.acl-srw.44/
   Small code LMのdifficulty metricとincremental/sequential/hybrid比較。
2. Jia et al., **What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning**, ACL 2026. https://aclanthology.org/2026.acl-long.1591/
   五つのdifficulty/uncertainty尺度と、普遍的なforward/reverse順序は存在しないという結果。数学推論の知見であり、コードへは仮説として転用。
3. Wang et al., **CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation**, EMNLP 2021. https://aclanthology.org/2021.emnlp-main.685/
   masked span prediction、identifier tagging、masked identifier prediction、NL↔PL dual generation。
4. Le et al., **CodeRL: Mastering Code Generation through Pretrained Models and Deep Reinforcement Learning**, NeurIPS 2022. https://papers.neurips.cc/paper_files/paper/2022/hash/8636419dea1aa9fbd25fc4248e702da4-Abstract-Conference.html
   unit-test signalとactor/criticによるコード生成改善。
5. Gehring et al., **RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning**, ICML 2025. https://proceedings.mlr.press/v267/gehring25a.html
   複数段階のexecution feedbackを学習する方式。
6. de Vries et al., **SantaCoder: don't reach for the stars!**, 2023. https://www.servicenow.com/research/publication/harm-de-vries-sant-iclr-workshops2023.html
   near-duplicate filteringとdata selectionの知見。
7. Lozhkov et al., **StarCoder 2 and The Stack v2: The Next Generation**, 2024. https://www.servicenow.com/research/publication/anton-lozhkov-star-arxiv2024.html
   multi-source multilingual code corpusとdata lineage。
8. Cassano et al., **MultiPL-E: A Scalable and Extensible Approach to Benchmarking NL2Code for 18 Programming Languages**, 2022. https://arxiv.org/abs/2208.08227
   多言語コード正答率の比較と、言語別・問題別評価の基礎。
9. Google Research, **How Does Code Pretraining Affect Language Model Task Performance**, TMLR 2025. https://research.google/pubs/how-does-code-pretraining-affect-language-model-task-performance/
   code mixtureによる構造化推論への利益と純言語タスクへのトレードオフ。
10. Exercism, **Licenses used on Exercism**. https://exercism.org/docs/using/licenses.md
    repository/contentで複数のライセンスが使われていることの確認。
11. K. Kusama et al., **Multi-SWT-Bench: A Multilingual Benchmark for Reproduction Test Generation**, 2026-09. https://arxiv.org/abs/2609.34752
    Python/Java/TypeScript/JavaScript/Rust/C/C++等の複数言語・issue/test評価候補。

## 2026-11-21 parallel-slot policy learning — training order

Separate implementation readiness from model-training readiness.

1. **Offline prerequisites:** build trace/evaluator schemas and collect examples for task partition, merge, dependency-aware assignment and deciding when not to parallelize. This can run alongside P1 code/NCM preparation because it does not require dynamic slots.
2. **After peer-slot build:** learn bounded add/remove and occupancy choices from ready/idle/active/draining state, memory/KV, queue wait, temperature and power.
3. **After typed inbox build:** learn what context to insert, where to send it, when to consume it and when to expire/ignore it; preserve source/trust/evidence types.
4. **After reward attribution:** learn additive holding-cost tradeoff and 1.05 multiplier on verified attributable failure while keeping correctness independent.
5. **Integrated policy:** jointly learn decomposition, slot count, occupancy, inbox, wait/stop/rejoin and result integration. Compare fixed two-slot and centralized one-slot baselines at matched compute.

Do not start online self-expansion training before runtime can enforce minimum two unassigned idle slots in addition to active slots, bounded resource admission, safe drain/cancel, deterministic trace and host-owned evaluator. Offline policy/data preparation may proceed earlier.
