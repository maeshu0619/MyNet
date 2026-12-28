# Route12：実測条件付きRD学習の独立試験経路

`--counterfactual-policy`は旧Route12の編集器・入力特徴・推論2枠・Plan合成を維持し、**学習中だけ**一つの判断を変えた合法Planを実測する。`--shared-policy`と旧`--integrated-plan`の既定動作は維持する。正式最良モデルを置き換えるオプションではない。

今回の短期比較と受入判定は[検証レポート](../../reports/20261228_route12_counterfactual_validation.md)を参照。全9系列・正式固定/開発Validationの非劣化が確認されるまでは、長期訓練を性能改善の解決策として推奨しない。

4更新版の訓練系列全9点では、lootのD1/D2 Akimaが−3.489198/−3.440811%から−3.546179/−3.489177%へ改善し、davidは同値だった。一方、別seedでは悪化し、loot幅2.5の局所悪化もある。正式採用条件を満たした結果ではない。

## 動作確認した短期訓練

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --counterfactual-policy --cpu-diagnostic \
  --learn second --cf-learn joint --cf-adapter --cf-isolated-heads \
  --episodes 4 --steps-per-episode 4 --max-updates 4 \
  --series loot david --train-widths 3 --exploration 0 \
  --observer-every 0 --second-lr .01 --validate-every 0 --budget 80
```

これはCPU診断用の短期設定であり、`.01`を全既存Networkへ適用する設定ではない。旧Actorの630重みは維持し、独立した114残差パラメータを学習する。Scorerは`--cf-learn joint`なら実測二軸教師で補助学習する。`--cf-learn actor/scorer`で寄与を分離できる。

`--exploration 0`でも、学習専用の反実仮想分岐は測定する。通常の推論出力はgreedyとし、探索日程だけの改善を除外するための設定である。分岐数は`--cf-branches 3`（最大3、少ない合法選択肢では減る）。同じ判断前状態を固定し、候補の一つだけを別の合法行動へ変え、以後を既存greedy生成器で完成させる。

通常の条件付き探索やstage探索、初段PGも`--learn joint`などで指定可能だが、今回の残差学習と初段全体共同学習の性能は区別する必要がある。`--cf-core-trainable`は旧Actor共有層も解凍する比較用で、既定では無効。`--cf-isolated-heads`は`--cf-adapter`と併用する。

## 保存と再開

実際に表示されたrunを`RUN`へ設定する。日付別ログ、Step/Episode CSV、Checkpoint、Episode終了時のPNGを従来と同じ方法で保存する。

```bash
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/表示された実際のrun
python -B train.py --test_route 12 --counterfactual-policy --cpu-diagnostic \
  --resume --run-root "$RUN" --episodes 4 --max-updates 8 \
  --validate-every 0 --budget 120
```

`--max-updates`は絶対停止位置。保存したhorizonを変えずに短期区切りで進められる。再開時に引数の既定値で構造や損失を上書きしない。参照Actorは毎回保護済み初期重みから構築し、更新後のActorを参照初期値にしない。

## 決定的評価

```bash
python -B train.py --test_route 12 --counterfactual-policy --cpu-diagnostic \
  --mode probe --run-root "$RUN" --group train --series loot david \
  --width 3 --probe-seeds 247 248 --output "$RUN/probe" --budget 150
python -B train.py --test_route 12 --counterfactual-policy --cpu-diagnostic \
  --mode evaluate --run-root "$RUN" --group train --series loot david \
  --output "$RUN/rd_nine" --budget 200
python -B train.py --test_route 12 --counterfactual-policy --mode plot --run-root "$RUN"
```

推論時には反実仮想のActual良否比較を行わず、同じ2候補生成器とScorerを使用する。評価コマンドは選択確定後にOriginal GTとの品質を測定する。`--checkpoint "$RUN/initial.pth"`を評価へ追加すると更新0と比較できる。出力先はCheckpointごとに分け、既存結果を上書きしない。

CPUは独立したNative契約であり、hybrid正式値と混同しない。CPUでは固定/開発正式評価を禁止している。GPUが使用可能になった後のhybrid検証が必要である。

## 対照

同じ開始コマンドで`--learn none`を指定すると、同じ反実仮想探索・測定予算の重み固定対照となる。`--cf-adapter`なしは旧Actor共有層の直接更新対照。各runは別フォルダとし、新規Actualと再利用を別々に集計する。

Network構造・数式・制約は[設計補足](../../reports/20261228_route12_counterfactual_design.md)に記載する。小規模な条件付き期待RDの最小化は、全候補空間の期待RDやBD-rateそのものの厳密最小化ではない。

新方式のScorer単独・Actor単独・共同、行列/独立head、期待値/局所標本PG、別seedの各比較は実施したが、全体として一つの長期推奨設定には確定していない。新規長期訓練より、非線形な状態依存headと初段の局所creditを次に検証する。
