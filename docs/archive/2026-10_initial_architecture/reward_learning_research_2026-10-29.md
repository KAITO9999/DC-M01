# AI学習・報酬設計の論文調査（2026-10-29）

> **Dated literature note (2026-11-21):** This is a research bibliography and interpretation snapshot, not the current reward contract or training implementation. Use `docs/2026-11-13_master-implementation-plan.md` §1.6/§17 and current source for active semantics; re-check paper versions and applicability before using numeric claims. Retained as source lineage.

DC-M01の小型文字GRU、数値コピー、報酬設計、将来の言語モデル学習に関連する論文を整理。研究手法が現状の端末で実用的という意味ではない。

## 優先度高

1. **Ng, Harada & Russell (1999), Policy invariance under reward transformations: Theory and application to reward shaping.** [論文PDF](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
   - 報酬に進捗・距離ベースの補助項を追加する際、最適方策を変えない条件を研究。逐次的なRLでは任意の距離ボーナスよりpotential-based shapingが理論的に安全。
   - DC-M01への示唆：実際のRL更新を導入する前に参照する。現在のSFTはMDPの方策更新ではない。

2. **Guo et al. (2025), DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. Nature.** [論文](https://doi.org/10.1038/s41586-025-09422-z)
   - 機械的に検証できるタスクで、正解報酬と形式報酬を分けたルールベース報酬を使用。最適化が進むとモデルベース報酬がハックされる危険にも言及。
   - 示唆：数値問題では完全一致を信頼できる主指標にする。ただし大規模GRPO学習とDC-M01の交差エントロピー学習を同一視しない。

3. **Baybas, D'Eramo & Brune (2026), Adaptive Reward Design in Reinforcement Learning: A Taxonomy and Survey. IJCAI 2026.** [論文](https://ijcai.org/proceedings/2026/863)
   - 外部フィードバック、学習段階、能力・成績などの信号に基づく報酬調整を整理。
   - 示唆：固定罰則と停滞状況に応じた罰則を区別し、報酬変更をログに残す。

4. **Skalse et al. (2022), Defining and Characterizing Reward Gaming. NeurIPS 2022.** [論文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html)
   - 代理報酬を最大化しても、本来の目的が改善するとは限らないことを形式化。
   - 示唆：手作りの類似度スコアだけでモデルを選ばず、未使用データの正解率を独立して記録する。

5. **Moskovitz et al. (2024), Confronting Reward Model Overoptimization with Constrained RLHF. ICLR 2024.** [論文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5eee634cb9729b8bcc2ec9f2a46a74ae-Abstract-Conference.html)
   - 報酬モデルの最適化を進めすぎると、代理指標と実際の評価が乖離する問題を研究。
   - 示唆：距離・反復罰則を際限なく強くしない。

6. **Miao et al. (2024), InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling. NeurIPS 2024.** [論文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f25d75fc760aec0a6174f9f5d9da59b8-Abstract-Conference.html)
   - 報酬モデルが本質的でない特徴に過剰適合する問題と、最適化しすぎの兆候検出を研究。
   - 示唆：将来ニューラル報酬モデルを使う場合に有用。今の数値課題には過剰な複雑性。

## 追加の有用研究

7. **Rafailov et al. (2023), Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023.** [論文](https://papers.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)
   - 好みのペアデータから別個の報酬モデルやオンラインRLサンプリングを介さず直接最適化。意味のある選好データと適切な事前学習済みモデルが前提で、数値の完全一致検証の代替ではない。

8. **Yu et al. (2025), Reward Models in Deep Reinforcement Learning: A Survey. IJCAI 2025.** [論文](https://ijcai.org/proceedings/2025/1199)
   - 報酬の情報源、機構、学習パラダイム、評価方法を俯瞰するサーベイ。

9. **Zhou et al. (2024), Tiered Reward: Designing Rewards for Specification and Fast Learning of Desired Behavior. Reinforcement Learning Journal 3, 1265–1288.** [論文](https://rlj.cs.umass.edu/2024/papers/Paper159.html)
   - 望ましい状態への到達と望ましくない状態の回避を段階的な報酬で表現。正解・部分進捗・失敗を分ける考え方に有用。

10. **Vinyals, Fortunato & Jaitly (2015), Pointer Networks. NeurIPS 2015.** [Google Research](https://research.google/pubs/pointer-networks/)
    - 出力トークンを再生成するのではなく入力位置を指す仕組み。可変長の出力候補に一般化できることを示した。
    - DC-M01の数値コピー失敗に関連。文字GRUに数字を再生成させるより、型付き値のコピーやメモリスロット参照が適切な可能性がある。

11. **Schwarzschild et al. (2021), Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks. NeurIPS 2021.** [論文](https://proceedings.neurips.cc/paper/2021/hash/3501672ebc68a5524629080e3ef60aef-Abstract.html)
    - RNNが単なるパターン暗記ではなく、推論時の反復回数を増やすことでアルゴリズム的な一般化を行えるかを検証。

12. **Ackermann et al. (2026), Gradient Regularization Mitigates Reward Hacking in RLHF and Verifiable Rewards. ICML 2026.** [論文](https://proceedings.mlr.press/v306/ackermann26a.html)
    - 報酬が正確な領域に留まりやすいように方策更新を安定化する研究。

13. **Morampudi et al. (2026), A survey of reward hacking in agentic large language model systems. Discover Artificial Intelligence 6, 825.** [論文](https://doi.org/10.1007/s44163-026-01980-z)
    - RLHF、RLAIF、RLVR、DPO、ツール使用エージェントにおける報酬ハック、評価器への過適合、報酬改ざんなどを整理した新しいサーベイ。

## DC-M01への結論

- 数値出力では完全一致を主信号にし、未使用データの完全一致率を独立して報告する。
- 距離報酬は診断・補助信号として使えるが、不正解が正解より有利にならないようにする。数値の相対誤差と文字列類似度は別指標として扱う。
- 同一誤答の反復は上限付きで減点し、反復回数を記録する。同じ数値の出現自体を罰してはいけない。入力に対して誤答である場合のみ対象にする。
- 現状の罰則は検証スコアとチェックポイント選択用であり、勾配を直接更新しない。報酬最適化器または誤答を訂正する教師データを追加するまで、罰則だけで反復癖が学習改善するわけではない。
- 現状の未使用数値の正解率0/20は、報酬係数だけでなくモデル構造・タスク表現の問題を示唆する。型付き整数、決定論的コピー／ポインタ処理、または適切な事前学習済みモデルを優先検討する。
- 検証データを延々と調整に使わない。罰則なし・距離罰則のみ・反復罰則ありを同一シードとデータ分割で比較し、別のテストセットを維持する。
