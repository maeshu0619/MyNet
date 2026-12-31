# 同じ実測経験を使うScorer学習の比較

`calibrated.py`はReport46と同じNetwork・508,102要素・9点BD-PG・探索・合法性を使用する。追加の変更は、曲線を測定して共同更新した後に、その曲線の実測BD教師と同じ候補特徴を使い、Scorerだけを追加で教師学習すること。

理由：Report46 Aの4曲線時点で、同じ候補入力の初期Scorerと現在Scorerを比較すると、採択変更0/24、順位正答54/72で変わらなかった。学習率変更だけで十分とはいえないため、既に得られた教師経験を十分に利用できるかを分離して試す。これだけでBD改善を保証しない。

`--scorer-steps 8`では、共同更新内の1回に加え7回のScorer専用更新を行う。追加分は`.15*(Huber+.25 sign)+.04 rank`を最小化する。ActorのgradをNoneにするため、そのパラメータだけでなくAdamのstep/momentも追加更新しない。観測/基本編集の追加更新も行わない。測定済みの有効な候補教師がない場合は追加更新を省略する。

過去の方策log確率を再利用するものではない。9点すべては同じ方策で生成し、BD-PGは共同更新時の1回だけ。追加Scorer更新は同じ完了曲線の教師回帰・順位学習であり、追加Codec呼出しは0。教師BD値はScorer更新中不変である。次の曲線から、更新されたScorerが新しい候補を判断する。

## 記録と数え方

- `optimizer_updates`は**共同更新ラウンド数**。Scorer専用の反復は`history.json`と`curve_*.json`の`scorer_refit.extra_steps`、各`traces`へ別記する。
- `traces`は実際の各教師損失、raw/clip後norm、実更新要素数。主PGと補助の監査は共同更新時を表し、追加教師更新と区別する。
- `optimization_loss`/`Loss.png`は従来と同じ、共同更新の実測全曲線損失1点/Episode。追加7回のScorer損失をPG損失であるように混ぜない。すべての追加損失は元JSONから再描画可能。
- Joint8曲線とScorer64回を「64曲線のBD学習」と数えない。実測は8曲線/72 Training Steps。追加Optimizer計算時間を含む実時間で比較する。

## 実行入口

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report46_route12_final/calibrated.py
$PY -B "$ENTRY" --dry-run --curves 8 --horizon-curves 32 --validation-every 8 --scorer-steps 8

# 上限付き比較。正式な長期訓練の許可ではない。
$PY -B "$ENTRY" --curves 8 --horizon-curves 32 --validation-every 8 \
 --scorer-steps 8 --budget 1000 --reuse-run /data/maejima/log/20261231/MyNet_train/195607

# この入口で作成したRunは、同じ入口で復元する。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS
$PY -B "$ENTRY" --run-root "$RUN" --resume
```

評価/推論/plotの引数は`README.md`と同じ。ただし`ENTRY`は`calibrated.py`を使う。通常Report46と追加Scorer版のsource manifestを混ぜて再開しない。

今回の比較結果と採否は`Report46.md`へ記録する。未実施の継続訓練や未知点群の性能を達成済みとは扱わない。
