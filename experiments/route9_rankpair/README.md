# Route9 RankPair

64更新を基準にした独立試験。restoreは旧Actor・採点器・候補・採択を既存Actualで再生し、固定・開発計72点のbits、PSNR、主副streamと復号点群hashを照合する。

bankは訓練分割から旧採択Planと実行可能な候補を同じRootでActual測定する。fitはこのbankで行う短期Replay更新。Actorのペア順位学習と上位重み付き順位学習、採点器の二軸回帰・順位付き回帰・較正を比較する。probeは学習形状と除外形状で候補確定後に不足分のActualを測る。validateは固定・開発を同じ9幅で計測する。推論は予測だけで挑戦候補と旧採択候補を比較する。

## 再現

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_rankpair_repro_XXXXXX)
"$PY" -B -m experiments.route9_rankpair.restore --run "$RUN/restored"
"$PY" -B -m experiments.route9_rankpair.bank --run "$RUN/bank" --actual-budget 80
"$PY" -B -m experiments.route9_rankpair.fit --run "$RUN/pair" --bank "$RUN/bank" --variant pair --seed 911 --updates 2
"$PY" -B -m experiments.route9_rankpair.fit --run "$RUN/pair" --bank "$RUN/bank" --resume --updates 4
"$PY" -B -m experiments.route9_rankpair.probe --run "$RUN/probe" --bank "$RUN/bank" --arm "pair=$RUN/pair/last.pth" --actual-budget 75
"$PY" -B -m experiments.route9_rankpair.validate --run "$RUN/formal" --checkpoint "$RUN/pair/last.pth" --mode calibrated --cache-from "$RUN/restored" --cache-from "$RUN/probe"
```

採点器のみの正式対照は別runで `validate --actor legal` を指定する。上位重み付きActorは `fit --variant top2`。ログ・CSV・Step/Episode図は実行先と日付別フォルダから参照できる。 `average_rate` は旧採択Plan比。Regretは実測した候補集合内の最大利得との差。

fitは固定bankでの短期Replay確認用。128更新への延長で新しいActualデータは増えない。
