# Route12：予定Stepの前半で探索を絞る実測RD学習試験

`--half-rd-policy`で起動する独立試験版です。旧`--integrated-plan`等は維持します。短期検証で固定条件の実測RD改善を確認しましたが、長期収束・正式Validationの非劣化・−5%達成は未確認です。既存最良モデルを置き換えません。

幅限定版の訓練2系列・全9点平均AkimaはD1 −4.043371%、D2 −4.047106%。継承初期より改善しましたが、前回CF試験の最良平均には僅かに届きません。以下は長期**研究試験用**のコマンドであり、過去最高を更新できると検証済みの推奨モデルではありません。

## 新規訓練

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --half-rd-policy --cf-width-support --episodes 100 --steps-per-episode 100 --validate-every 10
```

100 Episode × 100 Step = 10,000予定更新です。探索率は0.45から0.08へcosineで低下し、約5,001更新で下限になります。**損失やBD-rateが半分まで単調に下がる保証ではありません。** 温度は実際に条件付きRD教師へ使う1.0を維持します。後半は学習率倍率を1→0.4へ下げます。段階・予定長はCheckpointへ保存します。

このコマンドの引数・起動経路は短期CPU Actualで確認しました。GPUが他の訓練で使用中の場合は同時実行せず、空くまで待ってください。今回のGPU本経路での長期実測は未実施です。CPU診断を再現する場合は`--cpu-diagnostic`を追加します。CPUとhybridの速度・Codec契約を混同しません。

起動時にRun・日付別ログ・有効設定を表示します。既定の保存先は
`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/HHMMSS_route12_.../`です。
各Episode終了時にCSV・PNG・Checkpoint、固定訓練条件のActual probeを更新します。Validationは指定Episode間隔で固定・開発の全9点を測定するため、通常Stepより大きな追加コストがあります。

## 再開・評価・図の再生成

`RUN`は**今回の新方式で作成したRun**に置き換えます。

```bash
python -B train.py --test_route 12 --half-rd-policy --resume --run-root RUN --episodes 100 --validate-every 10
python -B train.py --test_route 12 --half-rd-policy --mode evaluate --run-root RUN --checkpoint RUN/best_probe.pth --group train --series loot david --output EVAL_NEW_DIR
python -B train.py --test_route 12 --half-rd-policy --mode plot --run-root RUN
```

Episode数は累積目標、再開時の予定Step数・探索日程は保存値を維持します。旧`052625_route12_ozkwdl6t`は別schemaのため、この新方式へ`--resume`できません。新しいRunを開始してください。今回の試験は旧最良重みから初期化します。

`best_probe.pth`は固定**訓練条件**のD1/D2各軸が初期より悪化せず平均実測RDが改善した診断Checkpointです。全9点の最良BD-rateや正式採用モデルを意味しません。正式Validationで4指標の非劣化を満たす場合の`best.pth`とは区別します。
条件を満たした場合だけ生成されます。未生成の場合は評価対象として`initial.pth`または`latest.pth`を明示してください。

## 現在の設計

追加の`--cf-width-support`は、学習残差を保存済み訓練Voxel幅だけに適用します。幅は入力条件から判断し、形状ID・GT・保存Planを参照しません。範囲外では継承Actor出力を厳密に保持します。これは訓練していない量子化条件への更新波及を防ぐ対策であり、訓練内の形状・幅での非劣化を保証するものではありません。

- 継承した基本編集と最終一回のPlan適用、後段2候補・Scorer・合法性・Native/SRは維持。
- この安全性重視の比較では基本編集・旧後段Actor本体630・Scorerを凍結し、継承した24次元Tanh表現上の**6ヘッド×24=144個の追加重みだけ**を学習。全Network共同学習の完成版とは位置付けません。
- 後段のFamily/Scale/Source/Destination/Amount/Placementについて、合法な一判断を変更した最大3分岐をActual測定。推論と同じgreedy prefixを用い、前半は広域、後半は既存判断の近傍へ探索を寄せます。最終採択の探索も記録します。
- 主な更新目的は実測RDの条件付き期待値と初期方策へのKL。正のランキング損失へ置き換えて曲線を整える処理はありません。実測RDが負なら最適化損失も負になり得ます。
- `policy_probe.csv/png`は同一入力・幅・探索なしのActual性能です。探索中の`training.csv`や`total_loss.png`、全9点BD-rateと別々に判断します。

短期再現例：`--cf-width-support --episodes 4 --steps-per-episode 4 --series loot david --train-widths 3 --validate-every 0 --cpu-diagnostic`。実測結果と失敗対照は[検証レポート](../../reports/20261228_route12_half_training.md)を参照してください。
