# Route9 Actorの独立実験

既存Integratedと各checkpointを参照する。推論と正式Validationは既存Selector互換。採用済みSelectorは各runの基準として保存される。新方式の正式Validationは試験結果を保存し、選定済みモデルは維持する。

`legacy` は旧on-policy更新、`robust` は単位を正規化した飽和利得、`bounded` はRDの単位と原点での傾きを維持した飽和利得、`control` は同じFamily・Amount・Whereからの決定的配置をActualで比較する方式。現在の方策がサンプルした行動の確率を使い、条件付きの比較候補は独立のbaselineと採点器の教師に使う。観測利得やMPEG結果の値はそのまま記録する。`where.py` は抽選されたWhereの実編集を調べる候補比較用。

## 試験用の長期実行と再開

PowerShellではなくBashで実行する。以下の長期コマンドは試験用。初期モデルの保護と32更新間隔の正式Validationが有効。更新数と予算は累積。実保存先は指定しない場合にRoute1と同じ日付別、指定した場合は日付別フォルダに参照を作る。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_actor_long_XXXXXX)
"$PY" -B -m experiments.route9_actor.train --run "$RUN" --strategy control \
  --updates 128 --seed 309 --actual-budget 1500 --validate-every 32 --validation-budget 500
```

同じrunを続ける場合。

```bash
"$PY" -B -m experiments.route9_actor.train --run "$RUN" --resume \
  --updates 256 --actual-budget 3000 --validation-budget 1000
"$PY" -B -m experiments.route9_actor.train --run "$RUN" --resume \
  --updates 512 --actual-budget 6000 --validation-budget 2000
```

保存済み128更新の正式Validationとログ復元。

```bash
"$PY" -B -m experiments.route9_actor.validate --run "$RUN" \
  --checkpoint "$RUN/steps/000128.pth"
"$PY" -B -m experiments.route9_integrated.run plot --run "$RUN"
cat "$RUN/selected.json"
```

`last.pth` と `steps/` はOptimizer、乱数、Archive、Replay、Curriculumと行動記録を保存する。旧runから訓練済みArchiveを任意で導入する場合は、新規訓練に `--archive /path/to/old.pth` を指定する。同じ基準・訓練分割を照合する。テスト形状やValidationのArchiveを導入しない。

同一条件のActor単独比較は `python -B -m experiments.route9_actor.probe --help`。共通seedを各Actorに使い、`--vary-state-seed` で形状別にseedを変更できる。候補に採点器によるフィルタは適用しない。 `--center-arm` はそのarmだけWhereを実編集に結び付ける比較。同じ整数Planと測定条件の保存結果は再利用するため、実符号化の新規件数と各armの抽選件数は区別する。
