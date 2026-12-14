# Route9 Retention

Route9 Actor 64更新を参照する独立研究経路。旧Selector、Native、Route9 Actorのコードと選定は参照のみ。新規の公式選定は行わず、各run内で全4 Akima指標が非劣化かつ1軸以上改善した試験重みだけを `performance_best_trial.json` に登録する。

`policy.py` はRootまたは訓練Archive上で実行可能な整数X0編集を先に作る。Family、符号化セルに対する変更量、Whereはその編集の属性とする。合法性を確認した後の行動の正確な離散確率を使う。推論は既存の固定候補2枠とActor候補最大2枠。参照Actorが入力から生成した候補を1枠保持し、残る候補を学習Actorから選ぶ。採点器64は凍結。推論の候補比較は予測値のみ。Actual品質は訓練、監視、Validationで使用する。

`pg` は同一状態の2抽選に対する方策勾配の対照。 `paired` は同じ状態で測った良否の順位学習、正報酬を確認した参照行動への制約、Replayを追加する。これらの測定済み対照はon-policy標本には加えない。Scopeの選択はサンプル対象と同じ整数Planを使う。`calibrated` はさらにActual報酬へのHuber較正を加える短期対照。 `--pareto-gate` は凍結採点器が両軸で非劣化と予測する候補に交換を限定する試験設定。Geometryの候補領域の列挙は事前に制限されるため、学習による改善対象は合法候補内の選択に限る。

## 実行

Bashから実行する。出力先は新規runを指定する。短期試験の達成基準は報告書を参照する。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_retention_long_XXXXXX)
"$PY" -B -m experiments.route9_retention.run train --run "$RUN" --variant paired --updates 128 --seed 309 --actual-budget 2000 --validation-budget 400 --validate-every 32
"$PY" -B -m experiments.route9_retention.run train --run "$RUN" --resume --updates 256 --actual-budget 4000 --validation-budget 800 --validate-every 32
"$PY" -B -m experiments.route9_retention.run train --run "$RUN" --resume --updates 512 --actual-budget 8000 --validation-budget 1600 --validate-every 32
"$PY" -B -m experiments.route9_retention.run validate --run "$RUN" --checkpoint "$RUN/steps/000064.pth"
"$PY" -B -m experiments.route9_retention.run plot --run "$RUN"
```

保存は毎更新。 `steps_per_episode` の既定値は16。 `--steps-per-episode` で指定でき、再開時は保存値を使う。長期訓練の初めの8更新は比較用4条件、それ以降は訓練分割8i・6量子化幅をseedに依存する固定順で一巡する。追加訓練の採否はActor直接比較と固定・開発の正式Validationで別々に決める。 `--actual-budget` と `--validation-budget` はrun内の累積上限。

任意点群への推論は `infer --run "$RUN" --checkpoint "$RUN/steps/000064.pth" --input /path/to/input.ply --voxel-size 1.75` 。学習中のArchiveは推論で使用しない。 `training.jsonl`、 `training.csv`、 `episodes.csv`、候補CSV、Step/Episode図、Validation結果をrun内に保存し、日付フォルダからも参照できる。
