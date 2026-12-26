# Route11の二段階継承と短期Actual検証

## 実装

Route10の検証済み16更新Checkpoint `d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232` と、それが使っていたRoute9側の重みから開始した。第1段で42.pthの候補観測、RootのFamily・Count、分散Prune、局所編集を実行し、第2段でRoute10の条件付きActorと採点器がMerge・Restoreを選ぶ。整数Voxelを操作する既存の合法化処理、SOPA確定長、直接SR、Codecを共用している。旧Route11は `--from-unedited` または既存runの設定から起動する。

訓練では、第1段の実測RDを75%、最終出力の実測RDを25%用いて第1段の離散方策を更新する。旧方式の同一訓練条件における保存済みActual損失を、初期の行動非依存Baselineに使う。第2段では移送前と探索で選んだ移送後の両方を測る。Actorはサンプリング確率に対応する実測の差から学習し、採点器は両方を測ったときの採択確率に対する期待RDと、D1/D2別の教師で更新する。42.pthの既存のサンプリング経路は `--observer-every` の間隔で更新する。同品質レートによる損失は、Original GTに対する実復号PSNRと総物理bitsを使用し、同品質範囲外とMSE代替をログに記録する。D1/D2それぞれについて、編集後の総bitsをその復号品質と等しい基準レートで割った対数損失を計算する。学習では二軸の平均と悪い方に同じ重みを置く。点ごとの損失と全9点BD-rateを別に扱う。

実装 → [入力・42.pth Forward](../experiments/route11/inherited_input.py)、[両段の決定](../experiments/route11/inherited_policy.py)、[Actual学習と信用割当て](../experiments/route11/inherited_training.py)、[訓練・評価・再開](../experiments/route11/inherited_run.py)。

## 更新0の再現

8i longdressとMVUB sarahで各9点を比較し、18点すべてで旧Route10のRoot・第1段編集、移送候補と選択、整数Voxel、N0/N1とordered X2、圧縮stream・復号PLYのハッシュ、総bits、D1/D2 PSNRが一致した。旧Route10の編集済み座標は照合側にのみ使用した。新経路の42.pthは未編集の入力から計算した。恒等量子化の幅1.0では、旧方式が元PLYのバイトハッシュを候補生成のseedに使っていたため、同じ座標をバイナリPLYに書き直しただけで2点の結果が変わった。元の未編集PLYを入力識別に用いて修正した。

| 系列 | 第1段 D1／D2 Akima | 更新0・最終 D1／D2 Akima | 更新0・最終 D1／D2 PCHIP |
|---|---:|---:|---:|
| 8i longdress | −3.9077%／−4.2093% | −3.9658%／−4.2677% | −3.9284%／−4.2820% |
| MVUB sarah | −2.7952%／−3.0016% | −3.1967%／−3.4246% | −3.1226%／−3.4510% |

sarahの幅3.0では、キャッシュを使わず最終Planを再符号化して4,632 bitsを確認した。主stream・補助stream・復号PLYのSHA-256も一致した。

[第1段の候補集合の照合（幅3.0、2系列）](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/observer_small_eval/first_shortlist_checks.json)・[独立再符号化の出力](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/fresh_infer/streams.json)・[18点の一致結果](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/exact_rd/summary.json)・[各点の物理bitsとPSNR](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/exact_rd/rd_points.csv)

## 短期Actual

同じ初期重み、形状順、幅3.0、seed 247で比較した。訓練中の平均RDは違う行動を標本化した結果で、方式の優劣は固定条件の推論で判定する。Actual件数はキャッシュを除く。

| 学習箇所 | 更新 | 新規Actual | 訓練で選んだ出力の平均RD損失 | クリップ |
|---|---:|---:|---:|---:|
| 第1段のみ | 4 | 9 | −0.03618 | 4/4 |
| 第2段のみ | 4 | 4 | −0.05335 | 0/4 |
| 共同 | 4 | 7 | −0.03058 | 4/4 |
| 旧RDをBaselineにした共同 | 4 | 0 | −0.03058 | 3/4 |
| 旧RDをBaselineにした共同＋42.pth | 2 | 5 | −0.02716 | 2/2 |

第1段のみではRoot、分散Prune、Fine、局所Actor、採点器の重みが変化し、第2段は差分ゼロだった。第2段のみでは第1段の差分がゼロで、Actorと採点器の双方が変化した。共同学習の勾配クリップを調べ、初期の信用割当てで未編集点群を原点とする大きな利得が、旧方策との差を上回ると判断した。このため、初期Baselineを旧方式のActual値に移し、第1段の方策勾配を対数RDの単位で計算するよう変更した。同じ4条件の再試験では選択と実測結果が一致し、クリップ前の第1段ノルムは5.07～418.73から0.066～1.83へ下がった。Actualは対照の測定値を同じ編集の入力ハッシュで再利用した。さらに、42.pthを毎更新で微調整する2更新の試験では、Amount側とWhere側の両経路に勾配が入り、42.pthの学習対象重みのL2差分は0.000866だった。第2段のActorと採点器も同時に更新された。第1段のクリップ前ノルムは1.66～8.01だった。両方で引き続きクリップが発生しており、勾配の尺度が下がったこととは別に安定性の確認が必要。幅3.0の対照では細幅専用のTopヘッドは呼ばれない。david・幅1.75で第1段のみを実測した別試験では、Topにも勾配ノルム0.00806が入り、既定の訓練幅に1.75を含めた。

longdress・sarahの幅3.0で、同一seed二つずつを使った共同学習4更新の候補診断では、4候補の整数編集が更新0とすべて同じだった。D1/D2両軸改善は双方0/4、候補を適用したときの平均RD損失は双方 −0.01144。重みと確率には変化があったが、この条件では候補そのものの品質向上を確認できなかった。

[42.pthも更新した短期試験](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/observer_joint/training.csv)・[同一seedの候補診断](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/joint_probe/probe.json)

[第1段のみ](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/first/training.csv)・[第2段のみ](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/second/training.csv)・[共同学習](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/joint/training.csv)・[損失の図](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/joint/total_loss.png)

旧RDをBaselineにした4更新Checkpointも、代表2系列の全9点で更新0と同じ候補集合と最終選択を出した。Akima・PCHIPは第1段・最終出力とも表の値と一致した。この試行で確認したのは処理の継承と重み更新で、旧Route10を上回る学習効果は確認できていない。

[4更新後の全9点結果](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/anchored_rd/summary.json)

2更新目で保存してから4更新まで再開した実行は、連続4更新と、重み・Optimizer・Torch／NumPy／Pythonの乱数・Archive・行動・実測値が一致した。時間とキャッシュ利用件数は比較から除いた。txt、CSV、Step図とEpisode図を生成し、`--mode plot` による再生成も確認した。単体・回帰テスト20件が合格した。

[連続訓練との一致検証](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/resume_equality.json)・[旧RDをBaselineにした4更新](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/continuous/training.csv)

## 42.pthまで更新したモデルの全9点評価

| 系列 | 2更新後 D1／D2 Akima | 更新0との差 D1／D2 | 2更新後 D1／D2 PCHIP |
|---|---:|---:|---:|
| 8i longdress | −3.9580%／−4.2717% | +0.0078／−0.0040ポイント | −3.9221%／−4.2835% |
| MVUB sarah | −3.1904%／−3.4181% | +0.0063／+0.0065ポイント | −3.1167%／−3.4444% |

longdressは第1段だけでD1/D2を0.0191／0.0260ポイント改善したものの、第2段を含めるとD1が悪化した。第2段が有効な12条件のうち11条件で候補集合が変わった。第1段を更新すると、第2段が処理する点群と候補が同時に変わるため、両段を個別に測る必要がある。longdressの幅1.0では、最終出力の差分に21,063点の削除と20,998点の追加があり、総bitsの差は−8 bitsだった。細幅の配置選択は、同じ幅3.0での短い学習でも変わった。42.pthには10分の1の専用学習率を設け、小さい更新幅の対照を追加した。

同じ探索条件と実測値で42.pthの学習率を \(10^{-5}\) から \(10^{-6}\) へ下げると、2更新時点の重み変化はL2で0.000866から0.0000865へ下がった。第1段のほかの学習率は維持した。幅3.0では両系列で更新0と同一の復号結果・総bitsだった。幅1.0のlongdressでは16 bits減り、D1/D2 PSNRは0.0008／0.0007 dB低下した。sarahの幅1.0は総bitsが同じで、D1/D2 PSNRは0.0001／0.0002 dB向上した。この4点は安定性の診断に使い、学習率を下げた版の全9点や正式4指標の改善は未検証。

[学習率を下げた版の4点診断](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/observer_small_eval/results.json)・[細幅用ヘッドのActualログ](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/fine_head/training.csv)・[学習率を下げた42.pthのログ](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/observer_small/training.csv)・[42.pth更新後の全9点評価](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/observer_rd/summary.json)

## 資産保護

作業前にGit状態、Route10・Route11のソース、Route10の採用重み、Route9とNativeの依存重み、旧Route11のCheckpointを退避した。SHA-256で元の重み、設定、比較結果とログを照合した。Route10の正式基準は固定 −3.431876%／−4.069209%、開発 −3.536262%／−4.406932%。正式採用の条件は固定と開発の全4指標で非劣化と、少なくとも1指標の改善とした。

[退避記録](/data/maejima/log/independent_experiments/route11_inherited_20261221.ymUdog/protected.sha256)・[起動・再開・推論手順](../experiments/route11/README.md)

既存Route10が正式基準。新しい最良Checkpointの採用と−5%到達は確認できていない。今回の実測は短期試行と代表系列の比較まで。
