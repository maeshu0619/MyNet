# 候補生成も探索するRoute12対照

`--broad-rd-policy`は独立した研究オプションです。既存の最高性能モデルを上書きしません。

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --broad-rd-policy --cpu-diagnostic \
  --episodes 4 --steps-per-episode 4 --series loot david --train-widths 3 --validate-every 0
```

この短期構成で実際にActual訓練し、同じ探索日程の`--learn none`対照と比較します。CPUは診断用で、hybridの速度・正式評価と混同しません。

探索で実際に標本化した候補列にも実測RDの方策勾配を与える対照は、同じコマンドへ`--behavior-pg 1 --second-baseline anchor --credit-estimator expected`を追加します。この追加対照も16更新で実行しました。保存された実際の標本化確率との一致を毎更新検査し、条件付き教師の確率を代用しません。

- 初期は後段候補生成と最終選択の両方を探索率0.85で確率的に実行。生成温度は1.35。
- 予定Stepの半分までに探索率0.08、生成温度0.8へ低下。
- 学習用の条件付きActual教師は同じ状態の現在Actorによるgreedy prefixから生成。実行済みの探索行動をその教師候補で置き換えることはありません。
- 旧合法生成器、2候補枠、Scorer、基本編集を維持。追加144重みを学習し、基本編集・Scorerはこの対照では凍結。
- `training.csv`の探索中Actual RDと、`policy_probe.csv`の探索なしActualを分けて評価。どちらも全9点BD-rateとは別です。
- 既存と同じ日付別ログ、PNG、Checkpointを生成します。

初期から約−4%の**決定的**BD-rateを維持することと、初期のランダム探索で失敗を経験することは両立します。探索時の損失・BD-rateの単調低下や最終性能は保証しません。

正式な4指標非劣化を未確認の試験版です。長期訓練を推奨する完成版とは扱いません。結果・制約は[検証資料](../../reports/20261228_route12_broad_exploration.md)を参照してください。
