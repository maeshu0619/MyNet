# Route12 前処理全体の実測9点BD共同学習（Report43）

独立した入口は`--test_route 12 --full-bd-policy`。既存の`--bd-curve-policy`はReport42の対照として保存する。**正式長期訓練の判定はNO-GO**。学習疎通・CPU短期試験と、探索なし開発両軸改善・新規hybrid適格性を混同しない。数値・未達条件は`reports/report43_route12_full/Report43.md`を参照。CPUの8曲線後、訓練lootはD1 −3.489198→−3.515154%、D2 −3.440811→−3.450063%。一方、開発4平均は−3.536262/−4.406932%→−3.521209/−4.421223%となり、D1非劣化を満たさない。現在V5の連続2対保存再開2は25項目一致、回帰69試験合格。8曲線の性能値はV4保存ソースで評価し、V5と同じ最初の2曲線で22項目一致を確認した。

## 実装の契約

1 curve＝1 Episode＝同一重みで9量子化条件＝9 Training Steps＝最大1共同更新ラウンド。条件は`1,1.25,1.5,1.75,2,2.25,2.5,3,4`。主目的は実Codecの主＋付加bitsと元GTに対する復号D1/D2から求めるstrict Akima BDで、PCHIPも保存する。

\[
J(C)=(B_1+B_2)/4+\max(B_1,B_2)/2.
\]

`--credit rb`は量子化条件別の反実仮想信用を使う。観測・基本側のbaselineは現在行動から独立な初期greedy点への差し替え曲線。追加Actorは現在Anchorをbaselineとし、提案に条件付けた実際の採択コインを平均化する。各候補ごとに実測9点BDを再計算し、RD点を平均しない。`--credit curve`は全曲線共通の過去EMA信用を使う対照。`replace`は条件別の標本採択信用。古いlog確率のReplayはしない。

`optimizer_updates`は共同更新ラウンド数。1ラウンド内でfirst/second/observerの各AdamWを呼び出す（最大3回、観測固定でも登録中のOptimizer呼出はあり、grad無しなら更新無し）。実際の重み更新要素数は別に記録する。

Scorerは全9点の反実仮想D1/D2利得によるHuber0.15・順位0.04で更新し、PGによる更新とは区別する。基本KL0.10、追加KL0.02、観測KL0.01は補助。観測KLはAmountと実prefix最終試行直前の同一残余合法pool（n−1件を除外、n=0は全pool）の条件付きWhere正則化。無効曲線は既定で全点を保存して更新前停止する。`--invalid-curve penalty`は宣言済みの別制約コストであり、架空BDではない。

## 学習範囲・段階

|研究段階|追加する学習対象|学習可能要素|
|---|---|---:|
|1|基本6群・追加Actor Core/Residual・Scorer|17,598|
|2|観測の有効操作head・Amount・Where・特徴gate|73,662|
|3|Encoder全432,096・Adapter2,344|508,102|

N0/N1保持は追加編集の現在Anchorに対する制約。観測Prune/基本Countが元入力の絶対点数を変更することとは別である。

現在前処理は644,062要素、最大78.8902%。fusion57,920はEncoderの内数。固定参照・外部Codec・bufferを混ぜない。未使用Root672、観測別モード135,288は固定。Encoder/Adapterは元42.pthの現在モデルを更新し、推論で固定Encoderコピーを重ねない。BN統計量はeval固定、学習対象affineは更新できる。

`--observer-stage auto`の研究解凍条件は有効勾配・実更新と、`max(--research-warmup,--minimum-stage-curves)`以上の当該段階曲線数。Stage1は基本と追加Actorの両方、Stage2は観測headの主目的由来の学習証拠が必要。これは表現能力を調べるための上限付き解凍であり、正式モデルの採用許可ではない。bestの選定条件を弱めない。`fixed/heads/full`は独立した直接指定診断。

探索は各qの重み独立epsilonコインで切り替える。Amountは3操作のCategoricalと条件付きNormal、Whereは全合法poolのGumbel/Plackett–Luce順位。固定初期分布に基づくsoft探索priorと2%広域温度を明記し、候補を強制除外しない。棄却を含む実試行prefixの尤度を記録する。探索無効時は現モデルのgreedy経路。Add/Adjustの潜在行動はPruneとの競合条件となるが、Route12へ渡す観測Planは従来通りPrune。これを全Add/Adjust Planの直接継承とは説明しない。

## 実行環境と検証済み短期コマンド

研究室の`myOA` Pythonを使う。以下のCPU診断は新規GPU処理を行わない。CPUの物理評価とhybridの物理評価は別契約であり、cacheを跨いで数値を流用しない。正式hybridはCodec/SR worker用の`sparsepcgc`環境とGPU割当が必要。現在のNetwork本体はCPU実行。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python

# 実行確認したV5の短期試験と同じ設定。出力先は必ず未使用名。
$PY -B train.py --test_route 12 --full-bd-policy \
 --run-root /data/maejima/log/independent_experiments/route12_full_CPU_NEW \
 --cpu-diagnostic --observer-stage full --series loot \
 --curves 2 --horizon-curves 8 --credit rb \
 --validation-every 0 --checkpoint-every 2 --budget 160
```

上記のValidation無効は疎通・保存再開診断用。学習成功や正式なモデル選定の設定ではない。履歴の探索BDからbestを更新しない。再開は同じソース・実行環境・horizon・探索・学習率・データ分割で`--resume`を加える。`--curves`は今回の累積到達点だけ変更可能。

```bash
$PY -B train.py --test_route 12 --full-bd-policy \
 --run-root /data/maejima/log/independent_experiments/route12_full_CPU_NEW \
 --cpu-diagnostic --observer-stage full --series loot \
 --curves 2 --horizon-curves 8 --credit rb \
 --validation-every 0 --checkpoint-every 2 --budget 160 --resume
```

`--reuse-run /absolute/previous_run`は繰り返し指定できる。点群・量子化・完全なCodec入力・モデル/実装契約・評価設定の一致する実測cacheだけを読む。学習対象Encoder/head/Adapter/方策出力のcacheは再利用しない。外部CodecのPythonソース・重み、Python/Torch/NumPy/SciPyも保存し、resume/evaluateで不一致を拒否する。古いソースguardの回避はしない。

## 開発Validation・best評価・任意PLY

```bash
# 同じrevisionの完了済みrunを選ぶ。CPU runには --cpu-diagnostic を付ける。
$PY -B train.py --test_route 12 --full-bd-policy --mode evaluate \
 --run-root /absolute/run --checkpoint /absolute/run/latest.pth \
 --cpu-diagnostic \
 --series development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df \
 --output /absolute/NEW_development --budget 200

# bestの評価は同じ入口の --checkpoint を /absolute/run/best.pth にする。
# Validation無効の診断runのbestは初期モデルのまま。

$PY -B train.py --test_route 12 --full-bd-policy --mode infer \
 --run-root /absolute/run --checkpoint /absolute/run/best.pth \
 --cpu-diagnostic --input-ply /absolute/input.ply --voxel-size 1.75 --peak 1023 \
 --output /absolute/NEW_inference --budget 50
```

inferは入力から候補を作り`inference/edited_integer.ply`とストリームを保存する。これは量子化後整数座標であり逆量子化済み物理座標ではない。外部正解Plan/教師法線/品質値は推論不要。新規合成形状のDecoder互換と、未登録名の既知形状で実編集を検証した。未知の実形状での汎化実証は未完。

Report43のV4学習済み候補はV4 snapshotで評価した。現行V5へ黙って移さない。検証済み復元先`/data/maejima/log/independent_experiments/report43_v4_code/myNet`で`train.py`の代わりに`runtime_entry.py`を使い、元のrun-root/checkpointを指定する。詳しい実行記録はReport43を参照。

## 保存・選定・グラフ

`initial/latest/best/stageN_best/stageN_entry.pth`、指定間隔の`curve_NNNNNN.pth`を分離する。best更新は**探索なし開発4平均でD1/D2双方が初期非劣化、かつ統合BDが改善**したときだけ。初期bestは初期モデル。独立Testを選定に使わない。Optimizerモーメント、RNG、EMA、参照分布、段階、履歴、sources/source_snapshotを保存する。曲線途中では更新せず、再開時は未完曲線を古いlog確率と混ぜない。

- `curve_*.json`: 全9点、物理RD、候補、Plan/stream/復号hash、BD主目的単独/総/clip後勾配、更新数・相対更新量。
- `curves.csv`: curve=Episode平均、累積Training Step、Optimizer更新、探索BD/J、PG/補助Loss、探索率・温度・段階・時間・Actual。
- `validation.csv / validation_history.json`: 実施位置だけのgreedy開発BD。
- 最重要画像: `validation_d1.png`, `validation_d2.png`, `validation_objective.png`。
- 最適化損失: `optimization_loss.png`。実測BDの`training_objective.png`とは別。
- `training_objective_mean.png`: 実測値と直近5完了曲線の平均を併記。欠測を埋めない。
- `greedy_plan_changes.png / greedy_physical_changes.png`: 元となるValidation物理hashがある場合だけ出力。

横軸は実際に完了した累積Training Step、PNG更新は完了Episodeごと。点ログ内の`policy_first/pg/loss/backward_seconds/optimizer_seconds`は継承collectorの診断値で、実際に更新した損失・Backward時間ではない。summaryの`pg_loss/optimization_loss/primary_pg_audit`が本経路の更新記録。`update_seconds`は収集から更新までで、Optimizer単体時間ではない。

```bash
$PY -B train.py --test_route 12 --full-bd-policy --mode plot-csv \
 --run-root /absolute/run --output /absolute/NEW_plots
```

保存済み開発評価の元9点から無編集/提案のRD表とstrict BDを再生成する読み取り専用入口も実行確認した。新規Codec評価は行わず、元grid内容hash・点群/Codec/品質契約・全stream bytesを照合する。不足rowは補完せずエラーにする。

```bash
$PY -B reports/report43_route12_full/export_rd.py \
 --run-root /absolute/completed_evaluation \
 --baseline-run /absolute/initial_evaluation \
 --output /absolute/NEW_rd_export
```

`rd_points.csv`に全9点のmain/side/total bits、元GT分母bpp、D1/D2 PSNR、N0/N1、契約を保存し、`bd_results.json`にAkima/PCHIPと共通品質区間を保存する。元rowと物理hashは`measured_rows.json`。初期開発4では72行（無編集36＋提案36）とBDの厳密再現を確認済み。新規診断の特徴cache約550MBはreportディレクトリ内の`.gitignore`で公開対象から除外した。既存の実験データやGit履歴の削除は行っていない。

## 正式長期訓練の扱い

現時点で正式長期訓練の推奨コマンドは確定していない。新規hybrid適格性、探索なし開発両軸改善、採用の再現性が未達のため、自動開始しない。承認後に検討する上限付き設定の例は下記。**CLIは実装済みだが、この32曲線設定の性能・時間は未検証**。

```bash
$PY -B train.py --test_route 12 --full-bd-policy \
 --run-root /data/maejima/log/independent_experiments/route12_full_APPROVED_NEW \
 --observer-stage auto --series loot,redandblack,david \
 --curves 32 --horizon-curves 128 --validation-every 8 --checkpoint-every 8 \
 --credit rb --epsilon 0.26 --epsilon-floor 0.08 --temperature 1 \
 --research-warmup 2 --minimum-stage-curves 2 \
 --first-lr 1e-5 --second-lr 1e-4 --observer-lr 1e-5 \
 --adapter-lr 1e-6 --encoder-lr 1e-6 --observer-kl 0.01 --clip 1 --budget 2000
```

再開候補は同じ全設定に`--resume`。初期値はコードが署名付き既存編集Checkpointと42.pthから継承する。`--checkpoint`で任意の別モデルをtrainへ黙って持ち込むことはできない。正式な採否はReport43のGO条件を満たしてから判断する。旧Route12は従来のBD_FORMAL_README/JOINT_READMEに従い、旧Runを保存ソースで実行する。

### CPU計算予算の追補

新規Actualあり学習449秒/曲線、開発4評価3539秒を8曲線ごと、初期開発評価4183秒として外挿。訓練用初期基準・モデルロード・待機・余裕時間は別途必要。hybridの見積もりではない。

|曲線数|学習のみh|定期開発h|初期開発を含む計h|
|---:|---:|---:|---:|
|32|3.99|3.93|9.08|
|64|7.98|7.87|17.01|
|128|15.96|15.73|32.85|
|256|31.92|31.46|64.55|
|512|63.85|62.92|127.93|

研究解凍だけでは当該段階のstageN_bestを作らず、未採用のstageN_entryだけを保存する。段階bestは開発選定条件を満たした場合に保存する。今回Validation無効の診断ではbestはinitialの重み・観測stateと一致し、recordsは0のまま（completion.json）。
