# v1互換の自己探索・Root更新安定化

既存v1/v2、Routeの入口、Native Codecは変更しない独立runner。
8i新規Train4/Validation4を既知の露出manifestから除外して固定する。
新しい未知TestやTeacher探索は実行しない。

```bash
python -B -m unittest experiments.route8.selfplay_stable.tests
python -B -m experiments.route8.selfplay_stable.run --run-root NEW_RUN --stage prepare --jobs 3
python -B -m experiments.route8.selfplay_stable.run --run-root NEW_RUN --stage train --updates 8 --actual-budget 48 --hours 4 --jobs 3
python -B -m experiments.route8.selfplay_stable.run --run-root NEW_RUN --stage report
```

学習にはrun-rootのtests_passed.jsonが必要。未存在ならrunnerが単体テストを実行して合否を保存する。
全9点のGT/凍結Prune観測をprepareしてから開始する。

## 設計

- Actor、49組Root格子、既定の候補と階層greedyはv1を直接再利用。
- Primary lossはv1のprefix REINFORCE。Root/後続の勾配を別計測するが、共有パラメータに架空の独立更新量を割り当てない。
- guardは訓練GT全9条件のRoot分布に対し、更新前と更新後、初期と更新後のKLを計測する。
- Adam提案に対しbacktrackingを行う。勾配ノルムの強制均等化や行動の固定ではない。
- guard、KL正則化、空間候補被覆は独立設定。D特徴・格子変更・混合greedyは導入しない。
- 同じGTの異なる2条件を1更新に使い、量子化条件を層別に巡回する。単一条件のActual報酬の定義は変えない。
- Point rewardは負のworst D1/D2 log matched rate。全9点BD-rateと区別する。
- Add/Pruneが基本実行。SwapとCountは合法X0 Add/Pruneへ分解されるmacro。
- 候補被覆の比較では既存v2の疎な座標生成だけを再利用し、Rootと後続Countの量候補はv1を維持する。
- 同じAdd/Prune座標集合のみ統合。同じNative入力でも次状態の合法候補が異なる場合があるため、中間状態を無条件には統合しない。
- Codec/原点/量子化/73byte side/Original GT評価/法線の規約は共通Frameを再利用する。

## 数式と限界

最終報酬をR、選択前prefix報酬をr_tとすると、Actor lossは
`-mean_plan sum_t (R-r_t) log pi(a_t|s_t)`。
EntropyまたはFamily一様×Family内一様事前へのKLを訪問状態で局所正則化する。
正則化について、将来の状態到達確率を含む完全な累積探索報酬勾配とは主張しない。

Root制約は訓練入力に対する経験的KLであり、未知入力でのRoot維持を保証しない。
全9点の追加損失は初期比較に導入しない。curve不整合は九点Validationで明示する。
実測改善がなければ長期学習を開始しない。
長期移行が適格だった場合だけ、`--stage extend --updates 16 --actual-budget 96`で追加更新できる。
追加更新後も全9点Validationを実行し、以前の最良checkpointは保持する。

`--lr`、`--temperature`、`--epsilon`、`--beta`、`--root-step-kl`、`--root-anchor-kl`を指定可能。
既存のrun-rootと異なる設定で再開することは禁止し、新しいrun-rootを使う。

各対照は同じv1重み、Adam moment、seed、入力順から開始。
共有cacheで重複物理encodeを避けるため、新規encode数・logical transitions・optimizer更新数を全て記録する。
完全な同一計算量の因果比較とは主張しない。

長期移行ゲートは全4フレームstrict-validでv1よりD1/D2が改善し、
後続が両指標0.02ポイント以上改善し、実bitsとRDを同時改善するX2編集が存在すること。
0.02は事前の移行判断基準であり、PSNRやBD-rateを書き換えるものではない。

結果はreport/REPORT.md、results.xlsx、生値とSMA3、RD図、各step checkpointへ保存する。
Validation成功を独立Testでの条件A/B達成と呼ばない。

## 品質比較なしの推論

```bash
python -B -m experiments.route8.selfplay_stable.infer --checkpoint CHECKPOINT.pth --input INPUT.ply --output NEW_OUTPUT --voxel-size 2 --peak 1023
```

checkpointの候補生成設定を復元し、MPEG品質計算やTeacher候補再選択は行わない。
凍結42.pth・Native観測・状態更新のCodec処理は必要なので、Actor単体速度とシステム全体時間は区別する。
Decoder入力はresult.jsonのdecoder_inputsにある既存形式のstreamのみ。
この独立入口は旧train.pyのRoute8 dispatchを変更しない。

## 累積KL飽和の独立診断

訓練で初期anchor制限による更新停止が観測された場合、初期4対照を完了した後に次を実行できる。

```bash
python -B -m experiments.route8.selfplay_stable.run --run-root NEW_RUN --stage local-compare --updates 8 --actual-budget 48 --jobs 3
python -B -m experiments.route8.selfplay_stable.run --run-root NEW_RUN --stage report
```

初期方策からの恒久距離上限だけを外し、一更新KL・同じ初期重み・moment・seedは維持する。
comparison_done.jsonは保持し、追加結果をcombined_comparison.jsonへ保存する。
長期移行基準は緩めない。初期検証モデルを上書きせず、各検証済みcheckpointを別名で保存する。
