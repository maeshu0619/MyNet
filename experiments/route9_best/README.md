# Route9 64更新の推論

標準Route9の推論でCheckpointを省略すると、固定・開発各4フレーム×9点で実測したActor64＋採点器64を使用する。Actorと採点器の書き出しのSHA-256を確認してから、同じRoot・Native Codec・優先順位で実行する。既存の明示Checkpointを使う推論と訓練の起動方法は従来どおり。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
"$PY" -B train.py --test_route 9 --stage infer --input /path/to/input.ply --voxel-size 1.75 --output /path/to/new_output
```

出力には既存フォーマットの主・補助streamと復号PLYが含まれる。この基準は固定D1/D2が −3.334535%/−3.975408%、開発D1/D2が −3.467182%/−4.339662%。Akimaの保存値であり、新規入力の性能を保証するものではない。

`archive_audit` は保存候補を使った改善余地と編集規模別の診断。 `count_trial` は64更新の選択結果に対し、訓練分割だけで復元点数を増減する独立試験。どちらも既定推論に反映しない。

次のコマンドは、保存済みActualを集計し、新しい出力先で復元点数の診断を再現する。最後のコマンドは、N1増加を実現できなかった条件だけを再試行する。

```bash
AUD=$(mktemp -d /data/maejima/log/independent_experiments/route9_best_repro_XXXXXX)
"$PY" -B -m experiments.route9_best.archive_audit --output "$AUD/archive_audit.json"
"$PY" -B -m experiments.route9_best.count_trial --run "$AUD/count" --budget 70 --level 0
"$PY" -B -m experiments.route9_best.count_trial --run "$AUD/count_n1" --budget 42 --level 1
"$PY" -B -m experiments.route9_best.count_trial --run "$AUD/count_n1_recovered" --budget 6 --level 1 --recover "$AUD/count_n1"
```
