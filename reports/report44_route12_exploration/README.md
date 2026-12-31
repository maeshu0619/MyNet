# Report44：探索頻度の対照実験

Report43のNetwork/508,102学習要素/BD主目的/候補上限2/合法性/Codecを変更しない。実験adapterは本ディレクトリだけ。元の`experiments/route12/full_*.py`等を編集しない。3フレーム一巡の3曲線は多様性・安定性だけを調べ、高探索率の初期BD悪化を理由に除外しない。

比較は初期epsilon 0.26/0.45/0.60、floor0.08、seed247、訓練loot/redandblack/david、予定horizon32を固定する。全方式で同じcosine減衰率を用い、16曲線完了後（curve17以降）にfloorへ達する。8で打ち切ってもスケジュールを圧縮しない。探索温度とAmount標準偏差は元epsilon0.26の時間則へ共通化した。Where実温度は元の合法pool境界と標本Amountに条件付くため、全点で同じ数値という意味ではない。

`--observer-stage full`で研究上の範囲を揃える。固定対照は同じNetworkの全重みを固定し、Optimizer登録と実更新を区別する。固定対照を段階移行待ちにして学習側と異なる範囲にしない。jointは508,102要素、noneは実学習0要素でNetwork要素数は共通。Scorer初期値626要素の訓練用参照は同一候補入力での評価診断だけに使い、推論・教師採択・Optimizerには含めない。

## 比較の保存ソース

6比較Runは同じ保存revision（entry SHA先頭d840859499d8、protocol 4270ce83224f）を用いる。後から追加した任意Amount幅用の引数を旧Runへ黙って追加しない。再開ガードがこの差を検出したため、比較Runは検証したsnapshotのまま続行する。

```bash
cd /data/maejima/log/independent_experiments/report44_comparison_code/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python

# e26_joint/e45_joint/e60_joint と、それぞれのnoneを同じ条件で比較する。
# 既存比較の8曲線到達例。元の全設定・horizonを維持する。
$PY -B runtime_exploration.py \
 --run-root /data/maejima/log/independent_experiments/report44_e45_joint_cpu \
 --cpu-diagnostic --observer-stage full --series loot,redandblack,david \
 --curves 8 --horizon-curves 32 --validation-every 0 --checkpoint-every 1 \
 --epsilon .45 --epsilon-floor .08 --learn joint --credit rb --budget 400 --resume
```

実際の再開コマンド（安全なreuse-rootを含む）は`e*_to8_saved_command.json`。初回の同設定は`--resume`を除き、必ず未使用run-rootを選ぶ。`--validation-every 0`は6条件の上限付き対照実験用であり、探索結果でbestを更新しない。探索なしの開発4評価は独立出力へ行う。

```bash
$PY -B runtime_exploration.py --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/report44_e45_joint_cpu \
 --checkpoint /data/maejima/log/independent_experiments/report44_e45_joint_cpu/curve_000008.pth \
 --cpu-diagnostic \
 --series development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df \
 --output /absolute/NEW_development --budget 240
```

この8曲線評価は完了している場合だけ実行する。完了状況と各評価コマンドは`development8_jobs.json / development8_e*_command.json`。CPUをhybridの代替証拠にしない。他ユーザーGPU利用中はCPUのみ。

## 学習と減衰の分離

各frame/cycleで同じseed・epsilon・温度・sigmaのjointとnoneを比較する。noneのtheta0に対するjointのその曲線更新前theta_(t−1)を比較するため、同じ探索率での学習前後差を得られる。これを最終theta8の性能とは呼ばず、theta8は別のgreedy開発評価で確認する。3曲線時点の全initial tensor一致、最初の9点出力一致、固定対照の重み/Optimizer不変は`pilot_equivalence.json`。

raw Jは3フレームの難しさの差も含む。`frame_centered_curve_metrics`と`same_epsilon_pairs.json`を併用し、raw曲線の下降だけで学習成功と判断しない。8曲線のフレーム露出は3/3/2で全比較共通。開発平均は各フレームを等重みで計算する。

Scorer初期/現モデルの同一候補での誤差・順位、候補の条件付き選択確率と順位、Actual教師による両軸改善割合、Amount bin/実Prune数/Where変更を保存する。固定参照は診断だけで、探索候補や最良Planを推論へ強制しない。確率監査はRNG不変を検査する。古いlog確率をPGへReplayしない。

## 温度・Amount幅の独立した追加比較

現在workspaceの`entry.py`には`--temperature`と`--amount-sigma-scale`を独立に指定する入口がある。既定scale1の元幅を保ち、temperatureだけでAmount sigmaを変更しない。任意幅の入口は5件の単体試験で確認したが、実点群の幅比較を行うまでは効果を主張しない。旧比較をこの新revisionでresumeせず、新規Runで使う。

## 集計

```bash
cd /home/maejima/MasterEx/myNet
$PY -B reports/report44_route12_exploration/analyze.py
$PY -B reports/report44_route12_exploration/plot.py
```

`training_comparison.json`は全完了曲線（悪化を含む）、`same_epsilon_pairs.json`は対応差。初期化cacheと新規Actual消費を分け、同じ上限でも実消費が異なることを記録する。Cacheは点群/量子化/Codec/品質契約/Codec入力digest/side headerで一致する物理値だけを使う。

8曲線後に開発greedyと獲得候補の学習証拠を確認し、有望な方式だけ16、その後32へ進める。高探索率の最初の3曲線だけで長期能力を否定しない。正式長期訓練は自動開始しない。既存best・Report43の報告/コードは上書きしない。

生成確率の改善集計は実際の確率的提案枝だけに限定する。greedy枝で保存されたsoftmaxは内部スコアであり実際の標本化確率ではなく、PGにも使わない。表の確率は探索枝と当該stateに条件付きで、全候補空間の最終採択確率ではない。
