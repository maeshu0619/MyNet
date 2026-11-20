# SparsePCGC・6条件学習の変更と独立実測検証

調査・実装日：2026-11-20。変更前のcommit：`78bc3bdb668f0f14026bbdd8422dffcc1c55dc52`。

## 1. 結論と達成範囲

**`--test_route True` に限って、条件付きPlan価値推定・対入力Surrogate・学習型Patch操作・条件別経験管理を実装した。しかし、Actual圧縮性能やBD-rateの改善は確認できていない。目標達成・全問題解決とは報告しない。**

確認できたのは次の範囲である。

- 通常ルートの3 Step比較で、出力された損失・幾何・bits・操作数の各ログ行が変更前と一致した。パラメータ等には最大約 (6.0\times10^{-8}) の数値差があり、全Tensorのbit単位一致とは異なる。
- 完成Planを対象とする5出力の回帰器、条件均等Replay、条件別の更新回数に基づく探索・学習率制御が動作した。
- Actual由来の方策勾配によってPatchのWhere / Amount / Occupancy、条件適応パラメータが更新された。
- 限定したoffline回帰実験では、符号量変化のMAE・相関・同一frame/条件内の順位予測が改善した。
- 一方、学習済み重みからの同条件24 Step比較では、ActualとGeometryはわずかに悪化した。Patchの同一重みablationでも性能改善を確認できなかった。
- 未学習frameを使った6条件の個別推論・実符号化・復号・D1/D2測定は完了したが、**D1 BD-rateは +3.837005526%、D2は +3.358222166%** だった。

今回の状態は「必要な学習・検証経路を接続し、一部の回帰精度向上を確認した段階」である。全圧縮条件で品質を維持して符号量を大幅に減らす能力を獲得した、という意味ではない。

## 2. 保護対象・実験の隔離

変更前のGit状態はcleanだった。変更前ソースを別ディレクトリへ保存し、現在のファイルを巻き戻さずに、実験runnerからそのスナップショットをimportして対照実験を行った。

実験のルートを以下では `E` と記す。

```text
/data/maejima/log/independent_experiments/20261120_conditional_joint_of3k3wwp
```

初期状態は `E/head.txt`、`E/source_before.json`、`E/before/` 等に保存した。最終評価時には実装を固定し、`E/final_source_manifest.json` の168ファイルについて評価後もSHA256一致を確認した。既存学習済みモデル `20261116/.../120612_SparsePCGC/267.pth` は読み取り専用で利用し、SHA256不変を確認した。

SparsePCGC本体、G-PCC本体、OctAttention本体、既存checkpoint、既存ログ、`test.py`、`test_BDrate.py` は変更していない。既存の訓練processも停止していない。新たな実験のログ・checkpoint・キャッシュは `E` 以下へ保存した。失敗したpilotの成果物も上書きしていない。

変更は `multi_condition_training` が有効なSparsePCGC実験ルートで分岐する。通常の `python train.py` / `--test_route False` と他codecの経路へ、新規モジュールを適用しない。通常ルートの初期乱数を消費しないよう、新規モジュールの初期化も乱数状態を隔離した。

## 3. 変更ファイルと責務

| ファイル | 役割・変更範囲 |
|---|---|
| [conditional_plan_value.py](/home/maejima/MasterEx/myNet/models/modules/conditional_plan_value.py:28) | 新規。152次元の編集前後特徴、5出力Plan回帰器、状態価値baseline、条件均等Replay、専用Adam、予測精度・更新量記録 |
| [conditional_plan_context.py](/home/maejima/MasterEx/myNet/models/utils/pointcloud/conditional_plan_context.py:27) | 新規。編集前後の粗い親占有・周辺占有・GT Native整数CDFを用いた入力特徴33次元 |
| [conditional_patch_policy.py](/home/maejima/MasterEx/myNet/models/modules/conditional_patch_policy.py:24) | 新規。学習型Patch Encoder / Where / Amount / Occupancy、確率・log-probability計算 |
| [conditional_patch_geometry.py](/home/maejima/MasterEx/myNet/models/utils/pointcloud/conditional_patch_geometry.py:7) | 新規。最終占有集合を合法なAdd / Prune / Adjustへ分解、予算・競合検査 |
| [conditional_progress.py](/home/maejima/MasterEx/myNet/models/utils/training/conditional_progress.py:13) | 新規。条件別経験・成功更新数・探索進度・参照Plan・条件選択確率・学習率 |
| [network.py](/home/maejima/MasterEx/myNet/models/network.py:164) | True専用モジュール生成、条件別適応パラメータ、学習状態保存、推論への学習履歴持ち込み禁止 |
| [voxel_edit_controller.py](/home/maejima/MasterEx/myNet/models/modules/voxel_edit_controller.py:8411) | 個別操作Planの後へPatchを接続。最終座標・操作数・完全な編集traceを更新。共有回帰器を呼ぶ |
| [compression_conditions.py](/home/maejima/MasterEx/myNet/models/utils/training/compression_conditions.py:39) | 条件選択、Actual教師登録、条件別ログ、複数条件Validation |
| [joint_voxel_policy.py](/home/maejima/MasterEx/myNet/models/utils/training/joint_voxel_policy.py:123) | Actual方策の状態baseline、旧Critic回帰の分岐、Patch・条件適応層の勾配clip役割分離 |
| `autonomous_actual_replay.py` / `autonomous_local_search.py` / `autonomous_exploration.py` | Trueでは不完全なprefix模倣を無効化し、条件別探索・完全Plan参照を使用 |
| `sparsepcgc_autonomous_policy.py` | Trueの学習・推論で同じ合法候補supportを使い、学習時だけのPool Phase差をなくす |
| `train_runtime.py` | Trueの複数系列Validation、勾配capture対象、制限付き補助backward |
| `optim_amp.py` / `lr_control.py` | 条件固有パラメータのoptimizer groupとLR制御。Falseの既存処理は分岐外 |
| `loss/loss.py` / `loss/surrogate.py` / `surrogate/checkpoint.py` | 同一回帰器の共有、True旧Surrogate fitterの重複更新防止、Replay・専用optimizerの保存復元 |
| [train.py](/home/maejima/MasterEx/myNet/train.py:463) | 共有回帰器の接続、条件抽出確率に対するimportance補正、成功更新回数、Validationとcheckpoint適格性 |
| [args.py](/home/maejima/MasterEx/myNet/models/utils/config/args.py:3615) | True専用設定の追加・検証、状態schemaの分離 |
| `experiments/conditional_patch_actual.py` ほか5ファイル | 独立Actual実験、比較訓練・勾配probe、回帰精度検証、再集計 |
| `tests/test_conditional_joint_learning.py` | 新規の学習・推論・操作合法性・保存復元・数値契約の検証 |

既存ファイルのtracked差分は16ファイル、293行追加・7行削除。これとは別に上表の新規ファイルがある。

## 4. 変更後の構成と実行フロー

```mermaid
flowchart TD
    GT[GT点群] --> Cond[Stepごとに1つの圧縮条件]
    Cond --> Shared[既存幾何・構造・条件特徴]
    Cond --> Native[同条件GTのActual baseline / Native観測]
    Shared --> Base[既存の学習型 Where / Amount / 個別操作Plan]
    Native --> Base
    Base --> Patch[学習型Patch Where / Amount / Occupancy]
    Native --> Patch
    Patch --> Final[競合・操作上限検査 / 最終占有集合]
    Final --> Codec[同条件でActual encode / decode]
    GT --> Quality[元GTに対する編集・復号品質]
    Codec --> Quality
    Native --> Pair[編集前後の対入力152次元]
    Final --> Pair
    Pair --> Q[共有5出力Plan回帰器 / 状態baseline]
    Codec --> Labels[完成PlanのActual教師]
    Quality --> Labels
    Labels --> Replay[条件均等Replay / 回帰学習]
    Replay --> Q
    Labels --> PG[現在の標本のActual方策勾配]
    Q --> V[行動に依存しない状態baseline]
    V --> PG
    PG --> Optim[役割別clip / main optimizer]
    Optim --> Base
    Optim --> Patch
```

原則 **1 Step = 1条件 = 1つの編集済みPlanのActual評価** を維持する。未キャッシュのGT baseline / Native取得、定期Validationは別途必要であり、常にcodec呼び出しが1回だけ、という意味ではない。毎Stepに6条件・複数PlanをActual総当たりする仕組みは追加していない。

### 4.1 共有Plan回帰器とSurrogate

`PairedStateFeatures.__call__` は次の152次元を作る。

| 入力 | 次元 | 内容 |
|---|---:|---|
| GT / 編集後 / 両者の差 | 48 | 各16次元。位置の平均・分散・範囲・点数等。差を操作率で正規化 |
| GT Native観測 | 40 | SOPA/SLNE符号量・NLL統計、SLNE要約32次元、stage・対象数等 |
| 完成した操作の記述 | 24 | 各操作率、編集位置・移動、1～3階層の親占有変化等 |
| 編集後の粗い局所context | 33 | 親占有の前後、周辺親、GT整数CDFでの編集symbolコスト差、未知率 |
| baselineと条件 | 7 | 元符号量・stream比率・点数、log2 voxel size、AE、SR |

微小操作の差がfloat32の丸めで消えないよう、点群のmomentと差分はfloat64で計算してからfloat32へ変換する。これは入力特徴の数値表現の変更であり、Actual符号量・評価値の補正ではない。

回帰器は `Linear(152,128) → LayerNorm → SiLU → Linear(128,128) → LayerNorm → SiLU → Linear(128,5)`。

出力はSOPA変化、SLNE変化、wrapper等変化、編集後Geometry、復号後D1変化の5個。総rateは3stream出力の和であり、独立した矛盾する総rate教師を作らない。AE=0ではSLNE出力を0にmaskする。

**このaction-conditionedな5出力Qは、現段階では回帰・診断に利用している。推論時に多数の候補PlanをQで再順位付けして選ぶ機構や、QからActorへpathwise補助勾配を流す機構は導入していない。** Actorを更新する主信号は現在PlanのActual方策勾配である。実測で有効性が未確認のQを、そのまま方策更新へ使わないためである。このため、今回の回帰精度改善が直ちに圧縮性能へ反映されるとは限らない。

同じモジュールには、GT16 + Native40 + baseline/条件7のみを入力する `63 → 64 → 3` の状態baselineを設けた。こちらは操作内容に依存しないcontrol variateとしてActual方策勾配に接続される。編集後特徴をbaselineへ混入していないことをテストした。

### 4.2 Native context入力の範囲

`EditedCoarseContext` は `2**(AE+SR)` の粗さで親占有の変化を計算する。GTの既存Native整数CDFから取得できる確率を $p_i$、占有変化を $o'_i-o_i$ とすると、既知symbolについて次を入力特徴にする。

\[
 \widetilde{\Delta b_i}=$o'_i-o_i$\log_2\frac{1-p_i}{p_i}.
\]

これは**GT contextを固定した入力proxy**であり、編集後にSparsePCGC全体を再実行したActual符号長差ではない。未知のsymbolやGT占有と対応しないsymbolに確率を捏造せず、未知率を別特徴として渡す。SOPA/SLNEの編集後context全体は、完成PlanのActual教師に含まれるが、全てを入力側で厳密再計算する実装ではない。

### 4.3 学習型Patch Proposal

候補領域は点群の座標順から最大1024 anchorを均等に取り、2×2×2、4×2×2の領域を混在させる。最大64領域を提案する。これは領域のsupportを構成する固定規則であり、どの編集がrateを下げるかをHeuristicで決定する規則ではない。大域的な全領域・全maskの網羅ではない。

- Patch入力46次元：占有16、Native logit16、中心3、条件3、領域幅1、近傍占有6、密度1。
- Encoder：`46 → 32 → 32`、SiLU。
- Where：領域特徴から1 logit。
- 全体Amount：領域数0/4/8/16/32/64。
- 局所Amount：領域内で0～4 voxelの占有を反転。
- Occupancy：16位置の選択logit。既存占有を反転して編集後集合を提案する。任意の連続座標を生成するdecoderではない。

学習時はCategoricalおよびGumbel順位標本、推論時はargmax/降順を使う。選ばれた後に安全制約で棄却された潜在選択も、生成確率のlog-probabilityへ含める。無効領域・0領域・no-opを扱う。

既存Planの編集元・編集先を保護し、Patch同士の領域重複を除く。最終占有集合をAdd / Prune / Adjustへ分解し、各操作の上限は元GT点数の3%を維持する。Adjustは各軸1 voxel以内の移動であり、ユークリッド距離1以下とは異なる。離れた位置の削除・追加をAdjust1操作として過少計上しない。最近傍による分解は実行可能な操作への変換であり、rateの貪欲選択ではない。

なお、Patchは既存Planを置き換える万能なjoint optimizerではない。既存Planの後に、保護対象外の場所で共同占有変更を加える設計である。この制限が性能に及ぼす影響は未解明である。

## 5. 教師、目的関数、勾配

GT baseline総bitsを $B_0$、編集後の実stream総bitsを $B$、stream別bitsを $B_k$、元GTに対する復号後D1相当MSEを $D$、baselineの同品質を $D_0$ とする。現在の基本量は次である。

\[
 C=100\frac{B-B_0}{B_0},\quad
 y_k=100\frac{B_k-B_{0,k}}{B_0},\quad C=\sum_k y_k,
\]
\[
 P=\max\left(100\left(\frac{D}{D_0}-1\right),0\right),\quad
 J=3C+150\max(G-\tau_G,0)+P.
\]

ここで $G$ は既存の編集後幾何損失、今回の既定では対称二乗Chamfer、$\tau_G=0$。圧縮重み3・幾何重み150・復号品質重み1は維持した。wrapper/headerを含む総bitsを用い、streamごとの分母を変えていない。AE=0のSLNE教師は物理的に0である。D1 baselineが0の場合は、根拠のない相対値を作らず明示的にエラーとする。

5出力の教師は `(y_main,y_side,y_wrapper,150G,100(D/D0−1))`。幾何headの150は数値表現であり、方策損失へ接続する際は対応する単位へ戻す。回帰lossは5出力に対するSmoothL1と、状態baselineの3出力 `(C,150G,P)` に対するSmoothL1の和。専用Adam・LR `3e-4` で学習する。

Actual codecは微分不能である。主方策は概略

\[
 L_{\pi}=(J-\operatorname{stopgrad}V(s))\log\pi_\theta(a\mid s,c)
\]

のscore-function勾配と、既存のentropy・安全条件付き操作効率項を使う。実装ではC/G/P、既存のWhere control variateに分かれているため、この式だけが全コードlossではない。`joint_voxel_policy.py` の既存backward専用scaleによる除算と `train.py` の乗算は1回ずつ相殺する。選択確率のimportance補正も1回だけ適用する。

完成PlanのActual結果を、個々の候補の実測寄与として均等配布しない。Trueでは旧Candidate Critic / Plan Criticの回帰を停止し、共有のPlan回帰器が完全な教師を受ける。**個々の候補への反実仮想的な寄与を学習済み、という主張はしない。**

回帰器はmain optimizerから除外し、回帰更新時だけ勾配を有効にする。現在のhard/detached対入力からmain ActorへSurrogate pathwise勾配は接続していない。重複optimizer更新、過去Replayを現在のon-policy方策教師として扱うことを避けている。

## 6. Replay・条件別学習・推論の独立性

### 6.1 Replay

各条件最大1024例（recent512 + reservoir512）、CPU上にdetachした152次元特徴・教師・対応情報を保存する。利用可能な条件から均等に、recentとhistoryを交互に抽出する。既定batch48、毎Actual Stepに回帰1更新。最新標本はbufferに入るが、必ずその標本が全batchに含まれる保証はない。

過去教師は回帰専用。現在のActorに使うC/G/Pは現在のPlanをActualで測定したもの。Replay・回帰optimizer・条件進度はcheckpointに保存復元する。新しい特徴schemaは `paired_context_v3` であり、旧True checkpointのSurrogate状態とは互換ではない。

### 6.2 条件別進度とsampling

条件は `(AE,SR)=(1,0),(0,1),(1,1),(0,2),(1,2),(0,3)`、Voxel Size=1.0。最初の600 Stepは既存の回転割当、その後は学習不十分な条件への追加配分を可能にした。

\[
 p_c=\frac{0.5}{6}+0.5\frac{q_c}{\sum_jq_j},\qquad
 w_c=\frac{1/6}{p_c}.
\]

\(q_c\) は訓練cost、fixed Validation、成功更新数の不足、改善発見率を使う。\(p_c\ge1/12\) は確率の下限であり、有限の任意期間内に一定回数を必ず訪問する保証ではない。`w_c` により条件別の目的重みとsampling頻度を区別する。表示・Actual値をimportanceで書き換えていない。

探索はEpisode数ではなく、その条件で成功したmain optimizer更新数で進める。既定1200更新の広域探索の後、3600更新でsmoothstepにより局所化する。上限strengthは0.95。各条件が均等で1 Episode100 Stepなら約72 +216 Episode相当だが、adaptive割当では固定のEpisode境界ではない。失敗Stepや回帰器だけの更新で探索を早期縮小しない。

良い負のCをまだ見つけていない条件でも、同一frame・条件・Native fingerprintでの相対的に良いPlanを局所探索の参照にできる。過去Planによるhard置換・正解Planの模倣教師化はしない。参照は圧縮して最大600件・32MiB以内。`discoveries` はC<0、J<0、復号品質非悪化を満たす場合にだけ増加し、単なる参照更新とは分ける。

### 6.3 小規模な条件適応と学習率

Where・Amount・探索制御に条件別パラメータを追加した。初期値は0。Where/Amountは6個の独立Parameterとしてoptimizer groupを分け、未選択条件へ他条件のAdam momentumで更新が入らないようにした。共有特徴の全層を条件別複製したものではない。

条件固有Whereはmain LRの0.1、Amountは0.01。十分な条件別経験後、12回の測定Validationで改善しない場合に条件LR係数を半減し、係数の下限0.1。共有部は条件係数の最大値を使い、未学習条件がある段階で共有LRを一律に縮小しない。Fine Amountのfloorもgroup倍率と整合させた。

### 6.4 推論とValidation

学習・推論で合法候補supportとPool Phaseを揃えた。これは候補座標集合を一切作らないという意味ではない。複数PlanのActual oracle探索は推論へ持ち込まない。

eval時は学習用の参照Plan・Replay・過去最良行動の復元前にreturnする。未知GT、指定条件、そのGTのNative観測、学習済み重みから、既存方策とPatchをgreedy実行する。GT自身のcodec観測は必要だが、訓練frameの正解Planを読み出さない。

既定fixed Validationは4系列から各2frameの計8frame、6条件。最初のEpisodeと5 Episodeごとに測定する。実験の比較では全条件で同じ4frameに制限した。未測定回はcount0・skippedとしてbest更新対象外。Geometry基準が0のときは不適切な相対除算を避け、絶対条件と**同条件baselineに対する全Validation frameの復号D1非悪化**をbest checkpointの条件にした。現状の性能ではbestを全て棄却し得る。checkpointを保存できたことと、品質条件を満たすbestを獲得したことは別である。

## 7. 実装前のActual Patch比較

訓練用longdress1051・loot1000、6条件、単点および複数親の共同移動5種類を同じ約0.2%操作率で比較した。60編集Plan +12 baselineの実符号化・復号である。約0.2%は総操作率の目安で、個々のcountはraw JSONに残す。大きいPatchはatomicなため小さな端数差があるが、操作別上限は守った。

| Patch幅 | 評価数 | 平均C [%] | 最小～最大C [%] | D1・Chamfer・最大距離がbaseline以下 |
|---:|---:|---:|---:|---:|
| 1（単点） | 12 | +1.400429 | +0.169563～+3.211187 | 6/12 |
| 2 | 12 | +0.611972 | 0～+1.424317 | 3/12 |
| 4 | 12 | +0.549910 | +0.126850～+1.218730 | 3/12 |
| 8 | 12 | +0.271401 | −0.059701～+0.692752 | 2/12 |
| 16 | 12 | +0.157914 | 0～+0.372033 | 2/12 |

広い共同移動では単点より悪化を抑えた例はある。しかし全60件中C<0は2件だけ。これらは有限のランダム移動実験であり、共同操作の最適値や−5%の達成可能性を示すoracleではない。今回の小さい2×2×2 / 4×2×2 Patchはまず低コストの学習経路を検証する選択であり、最適範囲と判明したわけではない。

## 8. 回帰精度の比較

上記Actualラベルを保持したまま152次元特徴を再構成した。従来119次元prototypeと共通する部分は最大誤差0だった。longdressの30例で学習し、別frameのloot30例で内部校正した。3 seed・各300回帰更新。BD-rate用holdoutやfixed Validationを回帰学習に使用していない。

| 入力/出力 | LR | batch | CのMAE [percentage points] | Pearson相関 | 同一frame・条件内の順位一致率 |
|---|---:|---:|---:|---:|---:|
| 従来50次元・単一rate | 3e−4 | 48 | 0.418925 | 0.545929 | 0.344633 |
| 対入力152次元・5出力 | 1e−4 | 12 | 0.373580 | 0.687541 | 0.949153 |
| 同上 | 3e−4 | 12 | 0.188592 | 0.952734 | 0.971751 |
| 同上・採用 | 3e−4 | 48 | **0.161394** | **0.970465** | **0.983051** |
| 同上 | 1e−3 | 48 | 0.151499 | 0.977800 | 0.977401 |

MAEが最小の1e−3を機械的に採用せず、順位と更新安定性を考慮して3e−4を採用した。ただしこれは少数の同じ5移動profileを跨ぐ内部校正である。全候補・未知系列への汎化、学習済みActorの性能向上、微小な有効候補を識別できることの証明ではない。負の教師も2件だけなので、改善/悪化識別率の高さだけを成功根拠にしていない。

回帰頻度の比較は保存済み119次元prototypeの24教師を使用した。interval1/3/6で24/9/5更新、prequential MAEは24.336786/24.733031/24.834535だった。CPU回帰部分の全所要時間は約0.045/0.014/0.008秒。この有限結果を参考に毎Step1更新を選んだが、最終152次元での長期on-policy比較ではない。

## 9. 同条件の訓練・固定Validation比較

### 9.1 学習済み重みからの24 Step

同じ既存checkpoint `267.pth`、seed0、同じframe順、条件順、24個の編集Actual評価で比較した。**モデル重みだけのwarm startであり、旧optimizer・旧探索進度を含む完全resumeではない。** 新規head・optimizer・条件進度は初期状態。

| 指標 | 変更前 | 最終152次元実装 |
|---|---:|---:|
| 訓練24 Stepの平均Actual C [%] | +2.832616122 | +2.838047564 |
| 訓練平均Geometry | 0.0115415771 | 0.0116114599 |
| C<0のStep | 13/24 | 13/24 |
| C≤−5%のStep | 3/24 | 3/24 |
| baseline復号D1非悪化 | 3/24 | 3/24 |
| 平均Add率（点数比） | 0.0037161622 | 0.0037337420 |
| 平均Prune率 | 0.0050743652 | 0.0050868922 |
| 平均Adjust率 | 0.0010577895 | 0.0010680134 |
| 固定Validation平均C [%] | −2.727353051 | −2.723588680 |
| 固定Validation Geometry | 0.0030538585 | 0.0030682629 |
| 固定Validation J | +0.060668374 | +0.074125791 |

固定Validationは訓練対象外のlongdress1151 / loot1100 / redandblack1550 / soldier0636、各6条件、合計24測定。

| AE/SR | 変更前C [%] | 変更後C [%] | 変更後Geometry | 変更後P [%] |
|---|---:|---:|---:|---:|
| 1/0 | −1.565626 | −1.562851 | 0.002983764 | 4.917250 |
| 0/1 | −3.722475 | −3.715637 | 0.003042955 | 5.183671 |
| 1/1 | −1.993448 | −1.990024 | 0.003013774 | 3.548063 |
| 0/2 | −4.664881 | −4.664881 | 0.003063637 | 6.593265 |
| 1/2 | −1.664580 | −1.655030 | 0.003127412 | 12.753877 |
| 0/3 | −2.753110 | −2.753110 | 0.003178035 | 13.711789 |

Pは各frameの正のD1 MSE増加率の平均。PSNR低下のdB数ではない。表のPは保存されたJ/C/Gから同じ式で分離した値である。

### 9.2 同一重みでPatchだけ無効化

最終24 Step後の重みを固定し、同じValidation24測定で比較した。

| 条件 | C [%] | Geometry | J |
|---|---:|---:|---:|
| Patch有効 | −2.723588680 | 0.0030682629 | +0.074125791 |
| Patch無効 | −2.727362259 | 0.0030538910 | +0.060936461 |

現時点でPatchはCを0.003773578 percentage points、Geometryを約0.000014372悪化させた。短期学習したPatchの有効性は確認できていない。広い共同操作が無効という一般的結論でもない。

### 9.3 別seedとEpisode終了処理

seed1では各系列2/2/1/1frame、計6 Stepという**診断用短縮Episode**を明示し、Episode自然終了、6条件のmain更新、Validation、保存処理まで実行した。通常設定の100 Step/Episodeを変更したものではない。

| 指標 | 変更前 | 変更後 |
|---|---:|---:|
| 6 Step平均C [%] | +8.022044084 | +8.026607169 |
| 平均Geometry | 0.0321525162 | 0.0321913778 |
| C<0 / C≤−5 | 2/6・1/6 | 2/6・1/6 |
| baseline復号D1非悪化 | 0/6 | 0/6 |

各条件の成功更新数は1ずつ増えた。旧runnerの完了metadataでrequested limit7をsteps7と表記した対照成果物があるため、集計はActual行数6を採用した。新runnerは実行Step数と要求上限を分離する。

## 10. 勾配・clip・実更新

最終warm24の平均。Actual C由来の値は、既存のbackward専用scale10を考慮したeffective勾配である。計測した補助lossの生勾配をそのまま10倍弱い値として比較していない。置換後とclip後は幾何・復号品質・他の有効項を含み得るので、C単独と同じ量ではない。

| モジュール | 前Actual C L2 | 後Actual C L2 / RMS | 後・置換後L2 | 後・clip後L2 | 更新L2 | clip発生率 |
|---|---:|---:|---:|---:|---:|---:|
| Actor | 110.584 | 132.806 / 7.36673 | 161.124 | 1.60029 | 5.758e−4 | 75.0% |
| Proposal | 72.6223 | 72.5963 / 4.27037 | 88.6537 | 0.38556 | 5.456e−4 | 54.2% |
| Add Where | 36.3810 | 36.4514 / 0.276568 | 48.1807 | 0.330277 | 0.003205 | 54.2% |
| Prune Where | 26.8676 | 26.8109 / 0.302163 | 33.4543 | 0.284916 | 0.002044 | 54.2% |
| Adjust Where | 2.44292 | 2.44662 / 0.0251044 | 3.45780 | 0.0136066 | 0.002283 | 54.2% |
| Coarse Amount | 31.9389 | 32.0443 / 0.468012 | 89.7551 | 0.469664 | 1.928e−4 | 45.8% |
| Add Amount | 1368.07 | 1354.82 / 179.450 | 1937.76 | 0.331628 | 1.999e−5 | 45.8% |
| Prune Amount | 719.196 | 713.002 / 94.4395 | 1006.40 | 0.174335 | 3.226e−5 | 45.8% |
| Adjust Amount | 799.380 | 791.117 / 104.786 | 750.719 | 0.211100 | 2.780e−5 | 45.8% |
| Feature Adapter | 2.194e−5 | 2.167e−5 / 4.476e−7 | 2.485e−5 | 2.485e−5 | 0.001029 | 0% |
| Patch Encoder | — | 7.37397 / 0.145741 | 9.45642 | 0.439228 | 0.001915 | 87.5% |
| Patch Where | — | 1.37845 / 0.239957 | 1.85878 | 0.0782108 | 2.115e−4 | 79.2% |
| Patch Amount | — | 7.58189 / 0.397946 | 9.51322 | 0.481327 | 7.704e−4 | 87.5% |
| Patch Occupancy | — | 10.6115 / 0.461806 | 13.7108 | 0.607179 | 7.350e−4 | 79.2% |
| 条件別Where | — | 152.730 / 25.4549 | 203.226 | 0.543092 | 1.748e−4 | 54.2% |
| 条件別Amount | — | 2.12581 / 0.121525 | 2.66060 | 0.407507 | 5.704e−5 | 29.2% |

新規回帰器はmain optimizerと別。回帰勾配の平均L2はclip前後とも3.524107、RMS0.017290、平均更新L2は0.038779、相対更新率は0.00202788だった。旧Candidate / Plan Criticのゼロ勾配はTrueでの意図した凍結であり、新しい回帰器が停止したことを意味しない。

Patch Occupancyは21/24 Stepで非ゼロ更新。他の上表headは24/24だが、Adam momentumによる更新も含むため、全Stepで新しい有効Actual情報を得た証拠とはしない。初期0パラメータの相対更新率は分母が小さく大きく見えるので、絶対更新量も併記する。

全モジュールのbackward直後・置換後・clip前後L2、clip後RMS、実更新量・相対更新率は [勾配比較CSV](/data/maejima/log/independent_experiments/20261120_conditional_joint_of3k3wwp/final_summary_v2/gradient_stage_comparison.csv) を参照。勾配を同じノルムへ強制する変更はしていない。

### 10.1 条件間の勾配方向

同じGT longdress1051、同じ最終重み、同じ乱数状態から各6条件を独立に計測した。各Step後に全state_dictを元に戻し、2監査とも最終state差分0を確認した。Where監査seed0とAmount監査seed1は異なるcredit familyのため別に行った。

| Actual C由来の共有部 | 負のcosineの条件pair数 | 最小cosine | 最大cosine |
|---|---:|---:|---:|
| Add Where | 4/15 | −0.314558 | 0.993286 |
| Prune Where | 8/15 | −0.950522 | 0.999530 |
| Adjust Where | 8/15 | −0.435347 | 0.999972 |
| 共有Actor | 8/15 | −0.917519 | 0.998872 |
| 共通条件adapter | 8/15 | −0.884914 | 0.795952 |
| Feature Adapter | 12/15 | −0.559690 | 0.998502 |
| Coarse Amount（別監査） | 0/15 | 0.999462 | 0.999999 |

Fine Amount3種もこの1標本では0/15、cosineは概ね0.999997以上だった。条件固有Amountは別のParameter座標にあるためcosine0となる。これは条件ごとの予測が正しいことの証明ではない。

Whereで競合する標本は観測したが、1frame・1標本ずつのscore-function勾配である。期待勾配の永続的競合や、PCGrad等が必要と断定できない。単に全層へ勾配投影を追加して方策推定を変えることはしていない。

## 11. 従来ルートの保存確認

変更前スナップショット `main_before` と最終実装 `main_final` を同seed・同じ3 Stepで比較した。

- `StepLoss`、`StepGeometry`、`StepBits`、`StepOps` の全対象ログ行が一致。
- checkpoint/計測Tensorの最大絶対差は `5.960464477539063e-08`。
- 変更前コード自身の再実行 `main_control_repeat` にも `4.6566128730773926e-08` の差があった。

この結果は表示精度の損失・bits・操作数の一致、および短期の浮動小数点誤差内の動作保存を裏付ける。すべてのCUDA演算のbit一致、長期に全く同一の学習曲線となること、他codecでActualを再測定したことまでは保証しない。他codecのnative sourceは未変更で、関連既存テストは合格した。

## 12. Actual BD-rate評価

最終152次元の24 Step実験checkpointを用いた。評価GTは学習・回帰校正・固定Validationに使っていないlongdress1201（805746点）。6条件それぞれに個別Network推論を実施し、Baseline/MINEで同一条件を使った。

| AE/SR | Baseline bits | MINE bits | 同条件のC [%] | D1 PSNR差 [dB] | D2 PSNR差 [dB] |
|---|---:|---:|---:|---:|---:|
| 1/0 | 207728 | 204520 | −1.544327 | −0.1806 | −0.1128 |
| 0/1 | 133528 | 128616 | −3.678629 | −0.2150 | −0.1925 |
| 1/1 | 60552 | 59296 | −2.074250 | −0.1268 | −0.1614 |
| 0/2 | 40560 | 38776 | −4.398422 | −0.3431 | −0.4665 |
| 1/2 | 19544 | 19288 | −1.309865 | −0.6058 | −0.7410 |
| 0/3 | 14216 | 13792 | −2.982555 | −0.6969 | −0.7992 |

推論6回、実符号化・復号12回、PSNR測定12回、成功RD点12/12。MINE点数ではなく元GT点数でbitsを割ったbppを用いた。

\[
 \Delta=\frac{1}{q_h-q_l}\int_{q_l}^{q_h}
 [\log_{10}R_{\rm MINE}(q)-\log_{10}R_{\rm baseline}(q)]dq,
\quad BD=(10^\Delta-1)100.
\]

Akima補間、共通PSNR区間のみを積分、外挿なし。共通区間はD1が63.92～76.7208 dB、D2が64.8879～81.0273 dB。

| 指標 | 実測BD-rate |
|---|---:|
| D1 | **+3.837005526%** |
| D2 | **+3.358222166%** |

全条件で同設定のbitsは減ったが、全条件で復号PSNRも低下した。RD曲線で同じPSNRへ比較し直すとrate改善にならなかった。0.1～0.8dBの差を同値扱いしてCをBD-rateとして転記することはしていない。

出力は [Excel](/data/maejima/log/independent_experiments/20261120_conditional_joint_of3k3wwp/bd_context_final/results.xlsx)、[実行状態](/data/maejima/log/independent_experiments/20261120_conditional_joint_of3k3wwp/bd_context_final/run_status.json)、同ディレクトリの`summary.json`・`rd_points.jsonl`・manifest・RD図。

注意：D2法線は以前の独立実験でOpen3D KNN16から推定した同一GT法線を使用した。公式CTC配布法線による評価ではない。PSNRはnative評価toolが出力する精度を使用し、それ以降の表示丸めをBD計算に戻していない。1frameの結合検証であり、全系列の最終論文性能ではない。また、これは新方式を長期収束させたcheckpointではなく短期warm-start実験の重みである。

評価manifest上の手入力model-timeラベル`051912`とcheckpoint内部の実験開始time`051903`には差がある。評価に使用したモデルの識別は明示checkpointパス・SHA256を正とする。既存成果物の表記を黙って上書きしていない。

## 13. 計算コスト

不変のGT moment、親key/count、Native統計・lookupを再利用し、Patchと対入力特徴間でもNative lookupを共有した。学習で変化するEncoder出力を無条件cacheしていない。回帰はCPU bufferの小型特徴だけを再利用し、過去点群全体をGPUへ蓄積しない。専用回帰・Patchの追加による計算はゼロではない。

| 計測 | 変更前 | 変更後 |
|---|---:|---:|
| warm24 + fixed Validationの全所要時間 | 約449.0秒 | 約474.4秒 |
| main processのCUDA最大allocated | 9608.03 MiB | 9569.37 MiB |
| seed1診断EpisodeのCUDA最大allocated | 12566.68 MiB | 12513.11 MiB |

メモリ値は別processのActual codec workerを含まない。時間は勾配probe・Validation・キャッシュ状態・共有計算機の影響を含み、純粋なStep benchmarkではない。**今回、訓練時間の短縮は実証していない。** 小型回帰自体の頻度比較は前節のCPU値を参照。

通常ルートの最終3 Stepは9.6492/3.7580/3.3699秒、変更前コードの再実行は9.5762/3.6461/3.3745秒だった。最初のcold実行が遅かったことを最適化効果へ混同していない。

## 14. 検証・再現

134テストが合格した。主に確かめたのは、AE=0 mask、完全Planの教師整合、no-op、操作予算、Adjust距離、競合、private RNG、状態baselineの行動独立性、Replay/Adam保存復元、推論の学習memory拒否、条件LR、失敗更新時の探索非縮小、Native lookupの数値一致、粗い親占有に現れる/現れない編集の区別である。実装と同じ計算をなぞるだけでなく、対照実行・実符号化結果も別に取得した。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/maejima/miniconda3/envs/myOA/bin/python -B -m unittest \
  tests.test_conditional_joint_learning tests.test_compression_conditions \
  tests.test_conditional_exact_speed tests.test_sparsepcgc_credit_fixes \
  tests.test_bdrate_evaluation tests.test_bdrate_fixed_scales \
  tests.test_bdrate_diagnostics tests.test_autonomous_local_search \
  tests.test_autonomous_joint_learning tests.test_autonomous_conditional_baseline \
  tests.test_autonomous_learned_exploration tests.test_geometry_joint_policy
```

現在の新方式の訓練コマンドは従来通り `python train.py --test_route True`。通常ルートは `python train.py` または `python train.py --test_route False`。旧True重みを新方式へ使う際は、新規headを持つため完全互換resumeと扱わない。

独立比較runnerの例。出力先は存在しない新しいディレクトリを指定する。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/maejima/miniconda3/envs/myOA/bin/python -B \
  experiments/verify_conditional_joint_learning.py \
  --out /data/maejima/log/independent_experiments/NEW_joint_check \
  --steps 24 --validate 4 --seed 0 \
  --warm-start /data/maejima/log/20261116/MyNetwork_train/pretrained/120612_SparsePCGC/267.pth
```

対照側は同runnerの`--source-root E/before`を使用する。これは実験import先を変えるだけであり、現在のproduction sourceを復元・上書きする処理ではない。比較のActual予算・データ順・乱数を一致させる。

再集計は `experiments/summarize_conditional_joint_learning.py --root E --out 新しい集計先`。最終集計は [summary.json](/data/maejima/log/independent_experiments/20261120_conditional_joint_of3k3wwp/final_summary_v2/summary.json)。同ディレクトリに勾配段階比較・条件別Validation・条件間cosine・Patch pilot・回帰精度CSVも置いた。rawデータや既存xlsxを上書きしない。

先行pilotの空Categorical、Sequentialへの子モジュール登録、JSON整数型等の失敗は修正後に再実行した。ソース固定前のBD試行は評価途中のsource変更をprovenance検査が検出したため不採用。上のBD結果はその後、sourceを固定して全て再実行した成功runだけを使用している。

## 15. 原因分析と未解決項目

| 対象 | 変更前の問題 | 今回の修正・確認 | 解決状況・残る原因 |
|---|---|---|---|
| Plan価値推定 | 符号量変化の内訳や編集前後対応が乏しい | 完成Planのstream別Actual教師・152次元対入力・5出力を共有 | 限定offline校正は改善。online24 Stepは各条件4例で誤差が残る。未知行動への精度・方策利益は未確認 |
| Patch Proposal | 単点主体で複数占有変更の学習が乏しい | 共同occupancy反転、合法操作への分解、Actual方策勾配と実更新を確認 | 同一重みablationで小幅悪化。共同操作が有効な場所/組合せをまだ学べていない |
| Surrogate | 現在標本への偏り・条件忘却・入力差の消失 | 条件均等recent/reservoir、微小差分、GT Native/粗い編集context、共有回帰器 | 保存再生と回帰は動作。ActorへのQ補助勾配は有効性未確認のため未導入 |
| 条件別学習 | 1/6の経験で共通Episode scheduleが進む | 成功更新数に基づく探索・LR、確率下限付きadaptive割当、importance | 初期/保存復元/式の契約は確認。600 Step以降の実訓練・全探索収縮・長期改善は未検証 |
| 方策勾配 | 勾配の大きさと性能を混同し得る | C由来L2/RMS、置換・clip・更新、同frame条件間cosineを計測 | 勾配と更新は成立。Whereで相反方向の標本あり。大きなノルムを増やすだけでは性能は改善しない |
| 推論 | 訓練memory・Pool Phase差で能力評価を誤る恐れ | evalでmemory復元前return、候補support一致、6条件の個別推論 | 結合動作確認済み。ただし出力のRD性能は目標未達 |
| checkpoint | Geometry基準0や未測定Validationで誤選定 | measured Validation必須、同条件復号品質の厳密gate | 不適切なbest採用を防止。学習objective自体が品質非悪化を保証するわけではない |
| BD-rate | 同設定のC減少をRD性能と誤認 | 実decode→GT基準D1/D2→共通区間Akima積分 | 正しく評価できたがD1/D2とも悪化。−5%達成ではない |

### 15.1 最も重要な残存原因：学習目的とRD評価のずれ

ValidationのAE0/SR2では、約−4.6649%のrate改善に対し、復号D1 MSEの増加penaltyは約+6.5933%。現在の目的では、rate項が約−13.9946、編集Geometry項が約+0.4595なので、品質が悪化してもJは約−6.9418となる。つまり、**現在の目的は復号品質の悪化と引き換えのrate削減を許している**。best選定gateだけでは学習のこのtrade-offは変わらない。

BD評価でも全6条件でPSNRが低下し、低rate側で0.6～0.8dBに達した。これはActual raw Cが負である一方、BD-rateが正になる直接の観測根拠である。ただし全停滞をこの1要因だけで説明できると断定しない。

### 15.2 次に編集・検証すべき順序

1. **復号品質の制約とRD目的を訓練データ上で合わせる。** 同条件のCだけでなく、許容復号歪みを明示した制約付き目的、または訓練用RD傾きから求めるrate/distortion trade-offを独立比較する。係数を−5に合うように後付け調整しない。D2も最終検証に含める。評価holdoutから係数やモデルを選ばない。
2. **有効なnative scaleでの共同編集を増やす前に、可到達性を調べる。** 今回の小さいPatch/約0.2%ランダム実験は改善余地を証明していない。AE/SR後にも占有変化が残る局所操作、上位親・SLNEへの影響を、同じ操作上限の限定Actual試験で比較する。Patchを無条件に大きくする設計は採らない。
3. **QをActorへ使う前に未知の同frame候補順位を検証する。** 現在の高いoffline順位精度は5profileに限られる。on-policyの複数行動を限定的に教師化し、符号の正しさ・順位・校正を確認した後、勾配分散低減や小さい補助更新の実性能ablationを行う。Planの教師を候補へ一律配布しない。
4. **条件ごとの十分な経験を与えた長期比較。** 同じActual評価予算、複数seed、未知系列のfixed Validation、quality gate通過率で比較する。今回の24/6 Stepと回帰300更新を長期収束の証拠にしない。

上記は今後の修正案であり、今回実装済みとは記載しない。実装の正常動作・勾配の非ゼロ・回帰校正の改善と、研究目標である品質維持付きBD-rate改善を区別したまま、結果を残す。
