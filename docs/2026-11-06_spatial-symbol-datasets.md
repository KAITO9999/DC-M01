# 空間・2D↔3D・記号データセット調査（2026-11-06）

## 目的と制約

目的は単なる画像分類ではない。シーンの内部状態・幾何・視点と、その2D投影との対応を学び、視点変更や時間変化も扱える表現を作る。記号「△ ○ □ + − #」も固定ラベルとして覚えさせるのではなく、例から操作上の意味を推定できるようにする。

作業上の上限は1 GB。配布アーカイブと展開後サイズの両方が確認できる場合は分けて記載する。総容量を確認できなかったものは推定値を事実として扱わない。

## 候補比較

| 候補 | 公表サイズ | 得られる教師信号 | 主な不足 | 評価 |
|---|---:|---|---|---|
| CLEVR v1.0 no-images | 86 MB | オブジェクト属性、個数、比較、空間関係、論理合成。自然言語質問と機能プログラム・シーングラフ | このパッケージには描画画像がない。動作系列やメッシュ形状の教師ではない | 短期の記号的シーン推論に有用 |
| dSprites | 26.73 MiB | 737,280枚の64×64画像。形状、スケール、回転、X/Y位置が既知 | 単純化された2D形状のみ。3D幾何ではない | 短期の2D因子分離・変換学習に有用 |
| ModelNet10 | 二次データセット一覧でZIP 451.47 MB。Princeton公式ページはサイズを公表せず、10カテゴリのCAD、OFF形式、train/test splitを確認 | 実際の3D CAD形状。カメラ条件を固定したレンダリングにより2D/3Dの対応を作れる | 10カテゴリに限定。展開後容量と再利用条件は取得前に確認が必要 | 中期の実3D形状学習の有力候補 |
| MOVi-A〜E / MOVi-D | 信頼できる総ダウンロード容量を確認できず | 短い剛体動画。RGB、インスタンスマスク、深度。カメラ姿勢。MOVi-Dにはワールド座標位置、クォータニオン、速度、3D bbox、画像上位置/bbox、衝突イベント | 各variantは約9.75k train動画。確認したREADMEに全体容量の記載なし | 2D↔3D・時間変化を学ぶ長期候補。容量を測った部分集合で使う |
| 3D Shapes | ダウンロード255.18 MiB、展開後1.68 GiB | 480,000枚の64×64描画シーン。床/壁/物体の色、スケール、形、向きの因子ラベル | 展開後は1 GBを超える。一般的なメッシュや3D姿勢の教師ではなく、因子化された描画属性 | 補助ベンチマークには有用だが、展開後1 GB制限には不適合 |
| ARC-AGI-1 | 小さなJSONタスク群。ここではバイト数を断定しない | 800個のグリッド推論タスク（train 400 / public evaluation 400）。入出力例から変換規則を推定 | 3Dシーンデータではない。視覚幾何とは別系統の評価が必要 | 記号・規則転移に有用。評価splitは学習に混ぜない |
| ARC-AGI-2 | 小さな公開タスク群。ここではバイト数を断定しない | public training 1,000タスク、public evaluation 120タスク。ARC-AGI-1より抽象化・汎化の負荷が高い | 2Dグリッド推論であり直接の幾何教師ではない | ARC-AGI-1後の汎化評価向け |
| CLEVRER | 全体で20,000本の合成動画。公式配布manifestの総容量は今回未確認 | 移動、衝突、時間推論、反実仮想 | 1 GB以内の開始候補として全量は扱えない | 動画推論の補助候補。MOViの方が3D姿勢の直接教師が豊富 |
| Pix3D | 全データZIP 3.6 GB、raw scanned CAD付き5.8 GB、再構成結果パッケージ829 MB | 実画像と3D形状の対応 | 全データは上限超過。829 MBの再構成結果だけでは元のペアデータセットと同等ではない | 結果のみのアーカイブを元データの代替として扱わない |

### 主な参照元

- CLEVR公式: https://cs.stanford.edu/people/jcjohns/clevr/ 。no-images 86 MB、CC BY 4.0、scene graph、functional program、対象とする推論能力を掲載。
- dSprites: https://www.tensorflow.org/datasets/catalog/dsprites 。26.73 MiB、737,280枚、6つの制御された潜在因子。
- ModelNet公式: https://modelnet.cs.princeton.edu/download.html 。10-class orientation-aligned subset、CAD/OFF形式、train/test splitを確認。451.47 MBという容量は公式ページではなく https://hyper.ai/en/datasets/5222 の二次一覧に記載された値であり、実際の配布ファイルで再確認する。
- MOVi: https://github.com/google-research/kubric/blob/main/challenges/movi/README.md と https://github.com/google-research/kubric/blob/main/challenges/movi/movi_d.py 。2秒、24フレーム、12fps、256×256 / 128×128 variant。MOVi-Dのソースに3D位置・姿勢・速度と2D画像位置の情報がある。
- 3D Shapes: https://www.tensorflow.org/datasets/catalog/shapes3d 。ダウンロード255.18 MiBと展開後1.68 GiBを区別。
- ARC: https://arcprize.org/arc-agi/1 、https://arcprize.org/arc-agi/2 、https://arcprize.org/guide/1 。ARC-AGI-1は400 train / 400 public eval、ARC-AGI-2は1,000 public train / 120 public eval。公開train splitを学習に使い、公開evaluation splitを学習・フィードバック経路へ混ぜない。
- Pix3D公式: https://pix3d.csail.mit.edu/ 。

## 1 GB以内での推奨初期構成

1. **CLEVR no-images + dSprites + ARC-AGI-1 train split**を小さな初期カリキュラムにする。シーン関係、既知の2D形状因子、抽象グリッド規則を低容量で学べる。ただし、この組み合わせだけではピクセルから3Dを復元する学習にはならない。
2. **ModelNet10**を最初の実3D形状コーパスにする。二次一覧のZIP容量は約451 MB。取得前に実サイズ、展開後容量、利用条件を確認する。元アーカイブにRGBの多視点ペアが含まれる前提は置かず、制御可能なカメラでローカルレンダリングする。
3. **MOVi-Dの128×128部分集合**を主なクロスモーダル・時間拡張にする。選択したshardだけを取得/展開し、RGB・depth・segmentation・poseデータの実サイズを測定して1 GB制限を守る。1クリップあたりの実サイズを測るまでは安全なクリップ数を決めない。

3D Shapesは展開後容量が1.68 GiBなので、上限が展開後ストレージにも適用されるなら初期構成から外す。ダウンロードアーカイブだけが1 GB制限で、展開場所に別容量がある場合に限り別途検討できる。CLEVRのRGB全量、Pix3D全量、MOVi全variantは最初の制限付きパッケージに含めない。

## 相乗的な学習タスク

無関係なデータを単純連結するのではなく、複数の観測を同じ潜在シーン表現に結びつける。

各シーンについて、次の正本レコードを保持する。

- **幾何・状態:** mesh/primitive ID、object-local coordinates、world position、scale、rotation/quaternion、velocity、必要ならcollision state。
- **カメラ:** intrinsics、extrinsics、position、orientation。
- **観測:** RGB、depth、object mask/segmentation、normal、利用可能ならoptical flow。
- **投影ラベル:** 2D center、bounding box、visible pixels、可視2D点と3D/world座標の対応。
- **記号層:** scene graph、関係、シーンを変換するoperation program。

教師タスクを分類だけにしない。

- 3D状態 → 2D位置 / bbox / silhouetteの投影。
- 2D観測 + depth + camera → 3D位置と姿勢。
- 複数カメラ視点 → 同一の潜在オブジェクト/シーン状態。
- 時刻t → t+1の状態、速度、回転、衝突予測。
- 記号operation program → 変換後シーン。変化した視覚状態からoperationを復元する逆方向も学ぶ。

評価splitはフレーム単位のランダム分割ではなく、**未学習mesh ID、scene-generation program、camera path、transform combination**で分ける。同一シーンの隣接フレームや別視点がtrain/evaluationに分散するとリークしやすい。

### 記号の意味を固定しない

今回確認した既存データセットに、△ ○ □ + − #のような任意記号が使用例から操作的意味を獲得することを直接教えるものはない。CLEVRのfunctional programとARCのgridは補完材料になるが、記号演算の小さな合成タスク生成器は別途必要。

エピソードごとに記号と操作の対応をランダムに変える。あるエピソードの△はrotate、別のエピソードではreflectやaxis-swapを意味し得る。少数の入出力例を提示し、モデルが対応を推定して新しい物体や合成操作に適用するか評価する。単段操作と複数段の合成の両方を作る。対応表そのものは解答入力へ直接渡さず、例だけから推定させる。これにより普遍的な「△ = 固定操作」という丸暗記を抑える。

## 時間軸による優先度（2026-11-07再整理）

**短期の問題改善を最優先**にする。最初から3Dデータ量を増やさず、同じ問題を少ない計算・少ない教師で解くための空間関係・2D因子分離・少数例規則推論を先に固める。

- **短期・最優先:** CLEVR no-images + dSprites + ARC-AGI-1 training split。scene graph/functional program、既知の形状・位置・回転因子、grid変換を低コストに導入する。ARC-AGI-1は400 train / 400 public evalであり、evalは学習・反復チューニングに混ぜない。
- **長期・最優先:** MOVi-Dの計測済み部分集合 + procedural scenes。RGB/depth/segmentationと3D position/rotation/velocityを整合させ、視点変化・遮蔽・時間推移・物理相互作用を学ぶ。静止画像だけでは代替しにくい能力を補う。全variantを一度に取得せず、1 shard当たりの容量と展開容量を測って段階導入する。
- **長期・抽象推論補助:** ARC-AGI-2 public training split。2025版の公開train 1,000 task / public eval 120 taskは記号的解釈・合成規則・文脈条件の転移評価に有用だが、3D教師ではない。ARC-AGI-1で解法の基礎を確立後に追加し、公開evalは厳密にhold-outする。
- **中期・条件付き:** ModelNet10 + deterministic renderer。短期評価で「静的CAD形状とカメラ投影の対応」が不足と判明した場合だけ導入する。ZIP容量の二次情報（451.47 MB）は公式値ではなく、取得時に実サイズ・展開容量・利用条件を確認する。短期完了前に優先して取り込む必要はない。

### 優先順位のゲート

1. 短期セットで、未知の配置・記号割当・変換合成を含むhold-out問題の正答率、例数、探索回数、token/計算量を測る。
2. その成績が飽和し、静的形状の一般化がボトルネックならModelNet10を追加する。
3. 長期セットとしてMOVi-D部分集合を導入し、未学習scene/mesh/camera pathのsplitで時系列3D状態の保持率を測る。
4. ARC-AGI-2は空間/3Dスキルの代替にせず、別の抽象規則汎化軸として評価する。

## 注意すべき境界

データセット名に「3D」が含まれていても、3D幾何データが入っているとは限らない。dSpritesと3D Shapesは潜在ラベル付きの2D描画画像、CLEVR no-imagesは記号的シーン注釈、ModelNetは実CADメッシュ、MOVi-Dは時間整合された観測と3D状態を持つ。どの学習lossが妥当かを決める際は、この区分を崩さない。
