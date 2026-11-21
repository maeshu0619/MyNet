# Amountを共有する共同Voxel編集とRD補助学習の修正結果

2026-11-21。開始commit：`ac02bc82fe1f02fa5b00696f85ccc76e33e8f20b`。対象はSparsePCGCの `--test_route True`。通常／Falseのアルゴリズムは維持した。

## 結論

**操作能力の縮小と、複数量子化条件での座標受け渡しの不具合を修正した。ただし、全36条件での長期収束とBD-rate約−5%の達成を証明したものではない。**

- 同じ初期checkpoint・seed・6 Stepの試験で、平均操作率は約0.0252%から**0.5523%**へ回復した。比較対象の従来Trueは約0.5636%。正の要求予算は6 Stepすべてで実行できた。
- 同区間の平均Actual Cは**+1.035789794%**。探索時の操作能力が回復したことと、圧縮性能の改善は区別する。従来の6 Step平均−0.3647%より悪い。
- 探索なし、今回の追加訓練には使わなかったlongdress1151の6 AE/SR条件・v=1では平均C **−2.257527425%**。同一条件PSNRの非悪化は満たしていない。元checkpointの全学習履歴との独立性は未監査。
- v=1.25でnative readerの整数切捨てが意図した格子を壊す問題を、**同一MINEファイルのActual再符号化**で特定・修正した。復号点数315,849→539,069、D1 63.9598→68.4609 dB、D2 72.5970→72.8000 dB、符号量93,032 bitsは同じだった。
- 最終モデルのlongdress1201・6 RD点では **D1 BD-rate −0.429160%、D2 ＋0.515470%**。ただしAkimaのovershoot警告があり、同じ実測点をPCHIPで積分するとD1 **＋0.229118%**、D2 **＋0.726317%**。D1の改善符号も補間に依存しており、安定したRD改善とは主張できない。
- 通常／Falseの3 Step比較では、MINEのCodec入力・設定fingerprint・実bits・対象ログが一致。最終ソースとのTensor最大差は約1.16154e−4。同じ最終ソースの再実行でも約1.05643e−4の差がある。CUDA演算を含む更新のbit単位の完全一致は確認できていない。

## 保護対象と成果物

開始時のGit状態はclean。407 Pythonファイルを実験先の `before/` に保存した。既存のcheckpoint・ログ・レポートは上書きしていない。実行中のユーザー訓練PID 2778658は停止していない。中断したのは今回起動した試作・不成立の評価だけである。

以下では新しい実験先を `E` と記す。

```text
/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9
```

既存checkpoint `/data/maejima/log/20261116/MyNetwork_train/pretrained/120612_SparsePCGC/267.pth` を読み取り専用のmodel-only warm startに使用した。optimizer・Replay・条件進度は新規であり、完全resume実験ではない。

この元checkpointはstate_dictのみで、学習splitのmetadataを持っていない。1151／1201は今回の追加訓練1051〜1056には使っていないが、元checkpointから完全に独立した最終test成績とは扱わない。

SparsePCGC、G-PCC、OctAttentionの `compress/` 内ソースは変更していない。入力変換はmyNetのwrapperで実施する。

## 1. 操作量が縮小した原因と修正

| 要因 | 変更前のTrue共同Actor | 今回のTrue専用修正 |
|---|---|---|
| 総Amount | 既存Headの予算に加えて局所Amountを再抽選 | **既存Amount Headを総量の唯一の決定者**にする |
| decision／stop | 最大8 decision、途中stopで全体終了 | decision上限を総編集数へ適用しない。全体stopを廃止 |
| no-op | stop・局所0量・全体Amount0が重複 | 全体no-opは既存Amount0。Patch配分0は個別操作へ配分 |
| 初期化 | 新しいActorから元GT上で再構築し、既存Whereの能力が消えた | 個別Whereと学習済み操作優先度を再利用。新しい配分・優先度は残差で追加 |
| Patch失敗 | 一括棄却後に予算が未使用のまま終わる | 失敗は予算を消費せず、残量を学習済み個別Whereへ渡す |
| 合法性 | 全境界面を保護し、候補ごとの全点集合コピーもあった | bboxの代表anchor、移動上限、占有・重複検査を維持。変更点だけの所属検査を行う |
| Native探索 | 平均方策用logitを使い、サンプル係数が実行へ反映されない | 実行と独立Q標本へ、サンプル後の `combined_logits` を渡す |
| 旧Plan | 旧Planを完成してから捨てていた | 旧個別Planの選択・実行をTrueの新経路だけで省略 |

候補生成と特徴抽出は再利用するため、旧コード全体を削除したわけではない。旧Planに付随する診断・一部Tensor構築は残る。

候補数は実測で各操作45,950〜48,362件、最大の正の要求量は6,772件だった。この試験では既存の合法pool容量は律速でなかった。poolを完全に無制限にしたとは主張しない。

### AmountとWhereの責任

既存の3操作Amountは、0と15種類の正のbin、連続fine倍率から決まり、操作ごとに最大3%を維持する。データセット別に固定されたden6割合を新しく設定していない。

共同Actorは操作ごとに、予算のうちPatchへ配分する割合 `{0, .125, .25, .5, 1}` と参照幅 `{2,4,8}` を学ぶ。これは**総操作量の二度目の決定ではなく、既存予算の配分**である。後続操作は前の配分を参照する。

Patchの候補位置、方向、個別操作の優先順位は学習logitで選ぶ。選択後の占有集合・残予算・局所占有変化を更新し、Prune／Add／各軸最大1 grid voxelのAdjustへ分解する。失敗理由を分けて記録する。Codec gainで貪欲に順序付けしない。

Patchは疎な占有点から処理する。8³全セルを毎回dense展開するNetworkではない。現在の配置decoderは移動・追加・削除のテンプレートであり、任意の512-bit occupancyを出力する万能decoderではない。

## 2. Networkと訓練フロー

```mermaid
flowchart TD
    GT[元GTと voxel_size / AE / SR] --> Native[同条件GTのSOPA / SLNE観測とBaseline]
    GT --> Features[既存構造特徴と幾何特徴]
    Native --> Features
    Features --> Amount[既存3操作Amount Head]
    Features --> Candidates[合法個別候補と学習済みWhere logit]
    Amount --> Joint[予算共有共同Actor]
    Candidates --> Joint
    Native --> Joint
    Joint --> State[個別 / 2³ / 4³ / 8³の配分と占有更新]
    State --> Plan[完成した1 Plan]
    Plan --> Bridge[必要な場合のみ整数preimageへ変換]
    Bridge --> Codec[既存SparsePCGCで実符号化・復号]
    Codec --> Cost[Actual C / 編集Geometry / D1・D2 / RD補助]
    Cost --> PG[現在のActual方策勾配]
    Cost --> Replay[条件別回帰Replay]
    Replay --> Q[共有152次元Q / Surrogate]
    Q --> CV[検証時のみ補正付きQ control variate]
    CV --> PG
    PG --> Update[capture / restore / clip / optimizer]
    Update --> Joint
```

1 Stepは1条件・1完成MINE Plan。cold GTのBaseline／Native観測、固定Validationは別途必要である。Q補正用の追加標本は予測だけでActual encodeしない。

推論はgreedy。Replay、訓練GTの正解Plan、過去最良行動、Actual候補探索結果を参照しない。学習済みの関数と、未知GT自身から取得するNative観測だけを使用する。

## 3. 損失関数

Raw Actual圧縮率は変更していない。

\[
C=100\left(\frac{B_{\mathrm{MINE}}}{B_{\mathrm{GT}}}-1\right).
\]

新しい `rate_aux` では、従来の編集Geometryを基本とする。

\[
J=w_{com}C+\lambda_G\max(G-\tau_G,0)+\lambda_{RD}L_{RD}.
\]

実験値は `w_com=3`, `cp_lambda_geom=150`, `cp_tau_geom=0`, `conditional_rd_aux_weight=0.25`。係数を評価GTの結果から調整していない。0.25は初期候補であり、最適係数が実証されたとはしない。`--conditional_rd_aux_weight 0`で圧縮＋編集Geometryだけの比較ができる。

同一AE/SR設定でのPSNR非悪化hinge・dual罰則は `rate_aux` では使用しない。従来の `constrained` と `rd` は比較用に保持した。

\[
L_{RD,k}=100\left(\frac{B_{\mathrm{MINE}}}{\widehat B_{GT,k}(q_{\mathrm{MINE},k})}-1\right),
\quad k\in\{D1,D2\}.
\]

D1とD2の参照曲線は独立に作り、両方が有効なときだけ平均して補助項を使う。範囲外や曲線不足は理由を記録し、外挿しない。RD補助未成立のStepでは、主目的C＋編集Geometryで学ぶ。RD補助0という計算上の扱いと、同品質で改善率0を測定したことは区別する。

学習信号は測定済みJを使ったscore-function勾配。概略は `(J-b)∇logπ−β∇H`。離散編集やActual codecを微分可能とは扱わない。専用回帰器の予測は、固定したQによる補正付きcontrol variateとしてのみ任意利用でき、既定alpha=0を維持した。

**同一条件の圧縮率C、編集G、点ごとのRD補助、曲線全体のBD-rateは別の指標である。** いずれかを別名でプロットしない。

今回の6 StepのGeometryログはCD中心で、Fitは `disabled_without_addition_provenance`、値0だった。Fitが有効に学習したとは報告しない。

## 4. GTのRD曲線と係数比較の限界

`experiments/precompute_training_rd_curves.py` を新設。明示的な `split=training` のmanifestだけを受け付ける。1 GTについて、既定ではAE/SRの6条件v=1、AE0/SR2の追加5サイズ、混合Validation panelの不足4条件、計15条件を実測する。`--full-grid`で36条件へ拡張できる。

今回は訓練GT longdress1051で最初に11実符号化・復号とD1/D2を取得した。測定時間合計約165.49秒。その後、新しい `training_rd_bank15/` にこの11測定をGT／codec照合後に読み取り再利用し、4条件を新たに実符号化して15条件を揃えた。古いbankは上書きしていない。全100訓練frameの事前計算を済ませたわけではない。

同一品質では最小bitsを残し、より高品質・より低rateの点に支配された点を除くPareto基準を明記した。その後log10 bitsをPCHIP補間し、外挿しない。これは訓練用の参照補間であり、最終BD-rateのAkima積分とは異なる。

キャッシュはGTの実path・stat、codec重みとmetricのSHA、resolutionを検査する。明示的offline bankは読み取り専用。未指定時は新runのprivate bankへ、既に支払ったGT roundtripだけを蓄積する。毎Stepに追加の全条件encodeを行わない。

6 Step試験ではoffline bankがあるGTは1つだけなので、RD補助が実際に有効だったのは1/6。3目的の長期学習比較・最適係数選択は未完であり、`rate_aux`のBD最適性を断定しない。

## 5. Voxel SizeとNative入力の整合

### Step間の座標系

`set_condition` が `sparsepcgc_effective_qs` も更新するよう修正した。以前はparse時のv=1派生値が一部の構造計算へ残った。AE/SR/m、Native観測、GT cache、Surrogate入力とActual teacherは現在の条件で分離する。

### Native readerの切捨て

Native `data_utils/inout.py::read_ply_o3d` は最初にint32へ変換する。これはcodecソースを変えずに確認した事実である。

v=1.25、意図したgrid座標q=3では、物理座標vq=3.75がreaderで3に切り捨てられ、`round(3/1.25)=2`へ変わる。q=2と衝突し、SRに渡す点数まで変わっていた。

True専用wrapperは、既に要求grid上の非整数座標について整数preimageを作る。

\[
r=\operatorname{round}(vq),\qquad
\operatorname{round}(\operatorname{trunc}(r)/v)=q\quad(v\ge1).
\]

元GTが整数座標なら入力は変えない。BaselineとMINEへ同じwrapperを適用し、decoderやbitstream形式は変えない。追加side情報は不要。最終品質は標準decoderが返す物理座標で測る。

| 同一MINE、v1.25／AE0／SR1 | 修正前 | 修正後 |
|---|---:|---:|
| MINE入力点数 | 539069 | 539069 |
| 復号点数 | 315849 | 539069 |
| Actual bits | 93032 | 93032 |
| D1 PSNR [dB] | 63.9598 | 68.4609 |
| D2 PSNR [dB] | 72.5970 | 72.8000 |

Baselineは68.4923 / 72.8485 dB。入力SHAを固定し、Network・操作・重みを変更せず確認した。符号量が同じでもside内の点数情報が変わり、SR復号品質が大きく変わる例である。

`native_grid_actual/summary.json` にbefore/afterを保存。native loaderの最適化を変更して切捨てを隠すことはしていない。対応確認は整数GTと列挙6サイズ。sub-unit voxel sizeは新経路で明示的に拒否する。

## 6. 条件別学習とValidation

AE/SRの6系列は維持し、1 Stepで1設定を選ぶ。Voxel Sizeは `[1,1.25,1.5,2,3,4]`。最も経験が少ないAE/SR系列の更新回数を基準に、既定300更新ごとに1サイズずつ追加する。

同じAE/SR内では有効なサイズを巡回する。条件ごとのReplay抽出はAE/SRだけでなくvoxel_sizeも分ける。探索の縮小は各tripleの実optimizer更新数で管理し、6サイズ設定なら従来family予算1200/3600を200/600へ配分する。新規サイズが古いglobal clockで即座に探索終了することを避ける。

制御フローだけの12,000反復では36条件へ到達した。新サイズの最初の提示は約1,940 / 3,733 / 5,579 / 7,587 / 9,363 Step。**12,000回のActual訓練ではない。**

新しい固定Validation既定panelは6測定のまま、各AE/SRへ順にv=1 / 1.25 / 1.5 / 2 / 3 / 4を割り当てる。panelをcheckpoint間で固定し、追加の36条件総当たりを毎回行わない。全36組合せの汎化保証ではない。

実測した `final6` のValidationは比較用v=1の6条件で、平均C−2.257527425%、G0.003145192。新panelと全36条件の長期Validationは別途必要である。復号PSNR非悪化の診断値はfalseのまま保存し、checkpoint目的への適格性と別名で扱う。診断をtrueへ改変しない。

`final6` はcurriculumの既定を最終調整する前に起動したため、保存argsの拡張閾値は1200。測定した最初の6 Stepはいずれもstage 0であり、現在の既定300でも同じ条件になる。300で全36条件を学習済みとは記載しない。新しい混合panelのActual動作は後述のBD評価で確認したが、新panelでの長期checkpoint選定は未検証。

## 7. 操作量・損失の実測

共通の既存267.pth・seed0・longdress1051〜1056、各AE/SRを1回ずつ。新規head・optimizerは新規。比較用の前回6 Step成果物は前セッションの外部対照として区別する。

| 方式 | 平均C [%] | 編集G | 合計操作率 [%] |
|---|---:|---:|---:|
| 従来True・前回対照 | −0.364695 | 0.007350741 | 0.563614 |
| 品質制約＋旧共同Actor・前回 | −0.011520 | 0.000299271 | 0.025213 |
| 新Amount共有Actor・今回 | +1.035790 | 0.010386675 | 0.552276 |

| Step / AE-SR | Add | Prune | Adjust | Actual C [%] |
|---|---:|---:|---:|---:|
| 1 / 1-0 | 528 | 565 | 106 | +2.860858 |
| 2 / 0-1 | 75 | 2027 | 187 | −1.819107 |
| 3 / 1-1 | 81 | 1657 | 59 | +0.682274 |
| 4 / 0-2 | 811 | 4764 | 5761 | +6.386789 |
| 5 / 1-2 | 740 | 0 | 0 | −1.284625 |
| 6 / 0-3 | 2182 | 6772 | 26 | −0.611451 |

精密値はJSONを正とする。正の要求予算は全て実行。棄却は390 / 323 / 28 / 2036 / 170 / 23件あったが、同一分布内の後続候補で補えた。操作数を報酬に足したり、損失を良く見せるためにno-opへ置換した結果ではない。

## 8. 勾配・Q・実更新

6 Step平均。後述のGT-only baseline追加前の測定である。Actual C由来のL2は、既存backward-only scaleを考慮した値。新旧で目的の単位が異なるため、以前のlog-rate勾配の大きさと直接比較して性能を主張しない。

| Module | C由来 L2 / RMS | clip前L2 | clip後L2 | 更新L2 | clip率 |
|---|---:|---:|---:|---:|---:|
| Add Where | 13.502 / 0.10244 | 15.7776 | 0.49465 | 0.004786 | 100% |
| Prune Where | 9.7778 / 0.11020 | 9.7216 | 0.57252 | 0.003947 | 83.3% |
| Adjust Where | 1.6004 / 0.01642 | 2.0824 | 0.02062 | 0.003766 | 50% |
| Coarse Amount | 27.377 / 0.39985 | 31.1314 | 0.93330 | 0.000257 | 83.3% |
| Add Amount | 2468.58 / 326.97 | 2926.68 | 0.88869 | 0.0000364 | 100% |
| Prune Amount | 274.14 / 36.31 | 316.66 | 0.13174 | 0.0000274 | 100% |
| Adjust Amount | 809.31 / 107.20 | 911.41 | 0.30833 | 0.0000546 | 100% |
| Joint allocation | 15.463 / 0.54332 | 17.4310 | 0.54871 | 0.000860 | 83.3% |
| Joint reference level | 14.518 / 0.65855 | 16.6084 | 0.48315 | 0.000641 | 83.3% |
| Feature Adapter | 1.34e−6 / 2.76e−8 | 1.56e−6 | 1.56e−6 | 0.000830 | 0% |

ノルムの強制均等化・倍率増加・clip上限の引上げは行っていない。高頻度clipは残る。更新が非ゼロだから圧縮を改善する方向と断定しない。

Q／Surrogateは同じ152次元対入力モデルと条件別Replayを共有する。既存入力には編集位置・移動・祖先占有変化、周辺occupancy、固定GT-CDF差分33次元が既に含まれるので、同じ情報の別Networkを追加していない。

今回のオンライン評価は条件ごとにn=1で、相関・同一frame順位精度は算出できない。MAEと成分誤差は保存した。新しい局所特徴の必要性や、Qによる性能改善を実証したとはしない。Q補正alpha=0が既定。過去の教師を回帰Replayへ用いることと、現在の方策勾配に使うことは分離する。

## 9. 計算時間とFalse保護

訓練6 Stepの表示時間は35.82 / 22.94 / 26.60 / 28.12 / 26.32 / 27.24秒。Network共同Actor部は概ね2〜3秒。D2測定、GT／Native準備、実符号化・復号が残る。1秒／Stepや大幅な全体高速化を達成したとは報告しない。

訓練6 Step＋Validation6測定は484.25秒。main process CUDA allocated最大9564.55 MiB。別processのcodec workerを含まない。キャッシュ状態と共有計算機上の競合が異なる試験を速度改善率へ変換しない。

Trueの新しいStepログは、全Voxelのdecision辞書を毎回複製せず、操作種・参照階層ごとの集計へ縮約した。選択・方策log-prob・Q用の編集座標は計算中に保持する。原auditの非破壊と集計操作数の一致をテストした。これはログ出力・メモリの冗長性の削減であり、codec時間の削減ではない。

Falseは変更前snapshotと変更後を各3 Step実行。GT cacheの有無によりcold GTの呼出し数は3→0だったが、**各StepのMINE入力SHA・Codec fingerprint・bitsは一致**。StepLoss／Geometry／Bits／Opsのログも一致した。

最後の3 Step比較と、同じコードを再実行した対照は次の通り。表は全Stepの最大絶対Tensor差で、相対誤差や更新率ではない。

| 比較 | model | gradients | optimizer | 対象ログ |
|---|---:|---:|---:|---|
| 変更前snapshot → 最終ソース | 1.16154e−4 | 9.28610e−6 | 9.37924e−7 | 一致 |
| 変更前snapshot → 同じsnapshot再実行 | 1.96919e−5 | 9.17003e−6 | 9.15883e−7 | 一致 |
| 最終ソース → 同じ最終ソース再実行 | 1.05643e−4 | 1.09073e−5 | 1.07787e−6 | 一致 |

変更差は同じソースを再実行したときと近い規模だが、これだけで全差分の原因を証明したとはしない。Falseのために決定性設定やclip・損失・操作ルールを変更して一致を作ることはしていない。**操作・Forwardの対象ログ／bitsの一致と、勾配・更新の完全一致は区別する。**

## 10. 実行方法

新しい既定True：

```bash
python train.py --test_route True
```

比較用の従来True：

```bash
python train.py --test_route True --conditional_design previous
```

旧共同Actor＋品質制約：

```bash
python train.py --test_route True --conditional_design previous \
  --conditional_joint_actor True --conditional_rd_mode constrained
```

訓練manifest `{"split":"training","files":["実在する訓練GT.ply", ...]}` を作り、offline bankを事前計算する：

```bash
python -B experiments/precompute_training_rd_curves.py \
  --training-manifest TRAINING_MANIFEST.json --out NEW_RD_BANK --full-grid
python train.py --test_route True --conditional_rd_curve_root NEW_RD_BANK
```

出力先は新規のみ。評価GTをmanifestへ入れない。評価時は `test_BDrate.py --checkpoint ...` が新checkpointのTrue構成を読み、各RD点で個別に推論する。既存単一条件モデルはこの自動切替の対象外。

## 11. 変更ファイル

| ファイル | 責務 |
|---|---|
| `models/modules/budgeted_joint_actor.py` | 新規。総Amountの再抽選を除き、個別・Patchの配分と合法実行 |
| `models/modules/voxel_edit_controller.py` | True専用dispatch、旧Plan実行省略、実際のNativeサンプルを使うlogitと方策確率 |
| `models/network.py` | True専用Actor生成。Falseでは追加初期乱数を消費しない |
| `models/utils/training/training_rd_curves.py` | 新規。GT照合、Pareto／PCHIP、範囲外拒否、訓練baseline収集 |
| `models/utils/training/quantization_reference.py` | 新規。GT-onlyのno-edit幾何／RDを算出・保持し、方策のbaselineへ使用 |
| `models/utils/training/conditional_rd_objective.py` | rate＋編集Geometry＋RD補助。旧目的も保持 |
| `models/utils/training/compression_conditions.py` | 派生qs、サイズcurriculum、条件別ログ、固定panel、品質診断とcheckpoint条件の分離 |
| `models/utils/training/conditional_progress.py` | triple経験・探索clock、RD単位に沿った進度 |
| `models/modules/conditional_plan_value.py` | voxel_size別Replayの均等抽出、state VをGT-only基準からの残差教師へ分離 |
| `models/utils/training/train_runtime.py` | True Validationの生目的値とGT基準からの相対値を区別 |
| `models/utils/loss/autonomous_codec_context.py` | 現行GT-only baselineのQ参照 |
| `models/utils/loss/actual_encoder.py` | True専用grid bridgeとcache semantics |
| `utils/bdrate/codec_grid_bridge.py` | 新規。native int32 readerでも同じgridへ入る整数preimage |
| `utils/bdrate/learned_worker.py`, `codecs.py` | 新Trueのみ入力wrapperを適用。codecソースは変更しない |
| `utils/bdrate/checkpoint_policy.py`, `runner.py`, `test_BDrate.py` | 新checkpointの構成復元、条件ごとの個別推論 |
| `models/utils/config/args.py`, `train.py` | True既定・旧route切替、目的の統合、条件別更新、checkpoint基準 |
| `experiments/` の独立コード、`tests/test_budgeted_joint_actor.py` | Actual／勾配／座標／保存復元／条件制御の検証 |

## 12. 未解決と必要な検証

1. 操作量を回復しても探索6 Stepの圧縮率は改善していない。長期・複数seedの学習比較が必要。
2. 現在のPatchは限定した疎な編集テンプレート。全occupancy配置の改善可能性を調べ尽くしていない。
3. 全100訓練frameの36条件RD bankは未作成。bank不足時にRD補助が使われない点に注意する。
4. Qの新行動分布での校正、順位精度、control variateの分散低減は未証明。既定無効を維持する。
5. Fine Amountなどの高頻度clip、条件間の学習競合、Fit未成立は残る。勾配の増大を解決と同一視しない。
6. 6サイズ×6 AE/SRの全組合せのActual訓練・長期Validationは未完。制御フロー試験を学習成功と呼ばない。
7. BD-rateは未知1 frameの短期モデル評価。公式CTC法線ではなくGT推定KNN16を共通使用する。修論の最終成績には独立した複数系列・複数RD点数の確認が必要。

評価中の失敗と中断は保存し、成功した最終測定と混ぜない。以下に最終BD-rate、追加の浮動小数サイズ訓練、テスト・hash確認を記録する。

## 13. 追加調査：量子化だけで生じるGeometryと方策baseline

### 原因

vが1より大きい場合、編集0でも元GTと量子化後GTのCDは0ではない。今回のlongdressでは、no-editの対称Chamferはv1.25で **0.6919856899**、v1.5で **0.9221656997** だった。従来のscore-function標本にこの大きな定数成分まで残すと、行動と無関係な量子化コストが勾配を大きくする。

これは**no-edit参照値**であり、対称Chamferの数学的な下限とは呼ばない。特に逆方向距離は編集により改善し得る。保存ファイルの旧名 `quantization_geometry_floor.json` を根拠に「下限」と主張しない。

### 最小修正

新しい `quantization_reference.py::prepare_reference` は、サンプル行動を参照せずGTの量子化幾何と測定済みGTのRDからJ0を計算する。state valueはJ−J0を回帰し、方策baselineはJ0＋V_residualとする。任意の行動依存Qを無補正で引く処理ではない。raw C・G・RD・JのForward定義は変えない。

GT参照CDは正確な最近傍計算で求め、scalar参照を最大2048件、GT近傍参照を128 MiB／2件の範囲で保持する。推論にはこの訓練用参照bankを持ち込まない。条件管理・発見判定ではJ−J0とRD−RD0を別名で使い、条件自体の量子化誤差と行動効果を分ける。表示損失は元のraw値を維持する。

### 同条件2 Stepの実測

同じ元checkpoint、seed0、入力順・条件・Actual教師で `float_train2/` と `centered_float2/` を比較した。

| 条件 | raw C [%]：前後一致 | G：前後一致 | J：前後一致 | Add / Prune / Adjust：前後一致 | J0 |
|---|---:|---:|---:|---:|---:|
| v1.25 AE1 SR0 | +15.963691706 | 0.709840894 | 242.090338488 | 163 / 1232 / 2971 | 174.360417339 |
| v1.5 AE0 SR1 | +2.376715811 | 0.924402833 | 145.790572380 | 107 / 172 / 11 | 138.324854952 |

1行目のRDはD1=399.356195%、D2=302.428840%、平均350.892517%であり、依然として悪い行動だった。RDを小さく見せる補正は行っていない。GTのこのcodec設定自体が他設定のPareto envelopeより非効率なため、no-edit側RDも282.250255%になる。2行目は対応GTの曲線不足でRD補助不成立。

| Module | Step 1 clip前L2：前→後 | Step 2 clip前L2：前→後 |
|---|---:|---:|
| Coarse Amount | 202.3694 → 56.5959 | 392.8319 → 19.9104 |
| Add Amount | 91528.4819 → 25588.1988 | 65930.1457 → 3341.4957 |
| Prune Where | 569.5944 → 159.2402 | 77.1385 → 3.9087 |
| Joint Actor | 876.5489 → 245.0795 | 478.8472 → 24.2681 |

この2標本の勾配は減ったが、統計的な分散低減、clip問題の解消、圧縮性能改善を証明したものではない。完全列挙可能な小方策では、定数baselineの有無で期待目的勾配が一致するテストを追加した。全モジュールのL2・RMS・clip・更新率は集計JSON、C／G／RD等の個別probeは `summary_final/float_gradient_sources.csv` に残す。旧来の集計source名 `geometry` はRDとbaselineを含むため、`edit_geometry_only`、`rd_auxiliary` を別probeで測定した。これらは診断用で、訓練lossへ二重加算しない。

2 Stepの実行時間は95.70秒／59.13秒、main CUDA peakは後者6006.01 MiB。ただしGT／codec cacheのcold／warm状態が異なるので、この差を修正の高速化率とは扱わない。

## 14. 実符号化・復号と最終BD-rate

成功した評価は `bd_grid_verified/`。`final6/experimental_model.pth` を固定し、longdress1201の元GTから各RD点で個別に推論した。6 MINE推論、12実符号化・復号、12 D1/D2測定、12/12 RD測定が完了した。元GT点数805,746を両方式のBPP分母に共通使用する。

| AE / SR / v | Baseline bits | MINE bits | 同条件C [%] | ΔD1 [dB] | ΔD2 [dB] |
|---|---:|---:|---:|---:|---:|
| 1 / 0 / 1.0 | 207728 | 205296 | −1.1708 | −0.2174 | −0.0708 |
| 0 / 1 / 1.25 | 95720 | 93032 | −2.8082 | −0.0314 | −0.0485 |
| 1 / 1 / 1.5 | 31008 | 30680 | −1.0578 | −0.0656 | −0.1121 |
| 0 / 2 / 2.0 | 14048 | 13760 | −2.0501 | −0.0500 | −0.2248 |
| 1 / 2 / 3.0 | 5264 | 5208 | −1.0638 | −0.4403 | −0.4413 |
| 0 / 3 / 4.0 | 3464 | 3424 | −1.1547 | −0.1523 | −0.3934 |

品質の測定対象は**元GT対最終復号点群**。Codecの主stream／補助stream／wrapperを別に保存し、総bitsとの対応を記録する。AE0ではSLNE sideは0。GTのKNN16推定法線を両方式で共用したが、公式CTC法線との同等性を主張しない。

| 指標 | Akima BD-rate | 共通PSNR区間 [dB] | 同じ実測点のPCHIP感度確認 |
|---|---:|---:|---:|
| D1 | **−0.429159614%** | 44.7832〜76.6840 | **＋0.229117558%** |
| D2 | **＋0.515470297%** | 48.9595〜81.0693 | **＋0.726317389%** |

共通区間だけでlog10 BPP差を積分し、外挿しない。Baseline／MINE両方にAkimaの負傾斜overshoot警告と曲線交差警告がある。6点が広い品質範囲に分布しており、補間方式を変えるだけでD1の符号が変わった。**この6点のD1値を確定的な性能向上と扱わない。** 10〜15点の追加Actual測定による補間誤差検証は未実施。良い補間法の値だけ選択することもしない。

同じ測定点からの代数的な反実仮想分解では、品質移動を除くrate側はD1 −1.7627%、D2 −1.7657%、品質移動側はD1 ＋1.3575%、D2 ＋2.3222%相当だった。これは別々の実験で因果効果を測ったものではない。それでも**各点で符号量が減ることと、同品質のRD曲線が改善することは別**だと確認できる。現在は操作能力を戻しただけでは復号品質との交換を解決できていない。

報告BDのcheckpointはv1で6追加更新した短期モデルであり、後から行った `centered_float2` のcheckpointではない。GT-only baseline追加によってBDが改善したという主張はしない。追加変更後、同じ `final6` モデル・v1.25 AE0 SR1の推論を再実行し、XYZとPLY全体SHAが一致した：`989f93d9e5e55878d8d38bf8618fa6fadd4a593deeb49f98c03c013deea7a992`。全36条件での現在の訓練済み精度を測ったわけではない。

Excel：[実測results.xlsx](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/bd_grid_verified/results.xlsx)。[状態と測定回数](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/bd_grid_verified/run_status.json)、[全RD点](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/bd_grid_verified/rd_points.jsonl)も保存した。

## 15. 最終検証・対応状況と次の優先事項

| 要件 | 確認結果 | 残る制約 |
|---|---|---|
| 二重Amount・stop制限 | 総量の決定を既存Headへ一本化。正の予算6/6で実行 | 学習された総量が最適かは未証明 |
| 操作能力 | 0.0252%→0.5523%に回復 | 平均Cは従来対照より悪く、圧縮成功とはしない |
| 個別／階層Patch | 同じ予算と占有状態を共有。幅2/4/8を学習選択 | 独立した各階層の品質制約下Actual優位性は未確立 |
| C＋G＋RD | rate_aux実装、constrained／rdを保持 | 3目的・係数の長期統制比較は未完 |
| 条件整合 | AE/SR6種と6サイズ、grid入力不具合をActualで修正 | 全36組合せの訓練・BD評価ではない |
| GT RD bank | 訓練GT1枚15条件のActual測定 | 全100frameのbankは未作成 |
| 方策勾配 | GT-only baselineでForward不変を2 Step確認 | Fine Amount等は依然clipが多い |
| Q／Surrogate | 対入力・Replay共有、六成分回帰を維持 | 条件ごとn=1。rate MAE 0.167〜5.800ポイント。相関・順位・CV効用は未証明 |
| Qの方策接続 | 補正付きCVは任意利用でき、既定無効 | 未検証Qによる強制選択を行わない |
| 推論 | 訓練bank／Replayなし、条件ごとの個別推論を完走 | 元モデル全履歴からの完全holdout独立性は未確認 |
| BD-rate | D1 −0.429%、D2 ＋0.515%を実測 | 補間感度が大きく、−5%目標未達 |
| False保護 | guard監査、3 Stepの操作・bits・対象ログ一致 | 勾配・更新のbit完全一致は未確認。再実行でも差がある |
| 状態保護 | 元checkpointのSHA不変。ユーザーprocessを変更せず | 新schemaへの旧optimizer／Replay完全resumeは未検証 |

保持した旧headのうち、予算を二重決定していた `joint_amount` や後付けPatch専用headは、新しいbudgeted経路では使用しないため勾配0になる。旧checkpoint・比較経路の互換性のためmodule自体は残した。学習対象から意図せず切断されたものとは区別する。

追加・既存の関連テストは**107件合格**。予算、合法no-op、棄却時の残量、Where／配分の勾配、座標変換、GT-only baselineの期待勾配・cache・乱数不変、RD範囲外拒否、checkpoint構成復元、Replay／条件管理、codec入力などを確認した。テスト合格をBD性能改善の証拠にはしない。

最終静的確認では変更・追加Python25ファイルのAST解析と `git diff --check` が成功。12 RD行すべてで `bits / 元GT点数 == bpp`、SOPA＋SLNE＋wrapper＝総bitsを検査した。Excelの7シートを読み取り確認した。最終499 PythonファイルのSHAを `delivery_all_python_manifest.json`、確認結果を [delivery_verification.json](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/delivery_verification.json) に保存した。

今回の新しい訓練stateは `rate_aux_budgeted_v3_gt_reference` namespaceを使う。以前の学習stateを上書きしない。異なるschemaのoptimizer／Replayをそのまま完全resumeできるとは保証せず、今回の比較はmodel-only warm startとした。

優先する追加検証は次の順。

1. **実際の復号品質を保つ編集の学習**：現在の6 RD点では全点でPSNRが低下した。訓練用の複数GTでbankを揃え、C＋G、C＋G＋RD、constrained、rdを同じActual回数で比較する。評価GTで係数を調整しない。
2. **新baselineを用いた長めの複数seed学習**：2 Stepの小さい勾配だけでは有効性を判断できない。条件ごとの固定Validation、clip後実更新、量0への退避と有効編集の識別を継続して測る。
3. **Qの同一frame・条件内順位精度**：Actual教師を増やした後にCVを有効化比較する。現状のn=1ではQ補助を既定有効にする根拠がない。
4. **評価密度と独立性**：新規の学習履歴が追跡できるモデル、複数未学習系列、10〜15 RD点でD1／D2を再評価する。Akimaのovershootと符号不安定性を解消せずに論文の最終BD値としない。

### 再集計とソースの対応

[集計JSON](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/summary_final/summary.json)、[6 Step全モジュールの勾配・実更新CSV](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/summary_final/gradients.csv)、[追加2 Stepの損失別勾配CSV](/data/maejima/log/independent_experiments/20261121_amount_rd_4emhpzx9/summary_final/float_gradient_sources.csv)を参照。

再集計は `experiments/summarize_amount_rd_recovery.py --root E --out NEW_DIRECTORY`。既存出力があれば停止し、元データを変更しない。初期snapshot、測定開始時manifest、最終manifestを別々に保存する。BD測定後に7ファイルと新規GT参照moduleを訓練baseline／ログ／state namespaceのため追加修正した事実も `post_bd_change_review.json` に記録した。全最終ソースがBD測定開始時と同一だったと偽らない。上記の同checkpoint推論SHA一致は1条件での追加確認である。

主なコードの根拠：

- [BudgetedJointActor.propose／_propose](/home/maejima/MasterEx/myNet/models/modules/budgeted_joint_actor.py:28)：予算、配分、Patch／個別実行と方策確率。
- [ConditionalRDObjective.evaluate_rate_aux](/home/maejima/MasterEx/myNet/models/utils/training/conditional_rd_objective.py:94)：raw C／G／補助RDとGT基準値の区別。
- [prepare_reference](/home/maejima/MasterEx/myNet/models/utils/training/quantization_reference.py:12)：GT-onlyの参照とcache。
- [TrainingRDCurves](/home/maejima/MasterEx/myNet/models/utils/training/training_rd_curves.py:43)：GT照合、参照曲線、外挿拒否。
- [select_training_condition](/home/maejima/MasterEx/myNet/models/utils/training/compression_conditions.py:43)：条件選択・Voxel Size curriculum。
- [integer_grid_preimage](/home/maejima/MasterEx/myNet/utils/bdrate/codec_grid_bridge.py:10)：native readerと意図したgridの整合。
- [policy_switches](/home/maejima/MasterEx/myNet/utils/bdrate/checkpoint_policy.py:7)：推論時は構成のみ復元し、訓練bankや過去行動を持ち込まない。

`bd_recovered/` は引数guardで失敗、`bd_verified/` はgrid問題の調査時に中断した試行。途中の `recovered6*` の中断結果も最終評価へ混ぜていない。最終成功は `final6`、`centered_float2`、`bd_grid_verified` をそれぞれ上記の検証範囲で使用する。
