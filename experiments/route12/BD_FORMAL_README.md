# Route12：実測9点BD方策学習（Report42）

**正式な長期訓練はNO-GO。** Where8更新は開発lootで微小改善したが、開発4平均は両軸で微小悪化した。既存最良を置き換えない。以下は実装済みの実行入口と承認後の検証手順であり、改善済みの正式手法として推奨するものではない。長期訓練は自動開始していない。

正式訓練の判定・実測結果は `reports/report42_route12_bd/Report42.md` を参照すること。起動できること、方策勾配が流れること、探索なしBDが改善することは別の検証項目である。Report41のv1 Checkpointを新しいv2へ暗黙変換しない。旧Runはその保存済みソースで実行する。half/shared/staged-joint/Route10/Falseの入口は変更していない。

## 実装の契約

1曲線＝同じ重みで9量子化条件を計測する1 Episode＝9 Training Steps＝最大1 Optimizer更新。量子化幅は `1,1.25,1.5,1.75,2,2.25,2.5,3,4`。更新途中のRD点や古いlog確率を混ぜない。物理bitsは主ストリームと補助情報を含み、品質は元GTとの復号比較。Akimaが主指標、PCHIPも同じ9点で確認する。

\[
J_{BD}=\tfrac14(B_{D1}+B_{D2})+\tfrac12\max(B_{D1},B_{D2}),\qquad
L_{PG}=(J_{BD}-b_{\rm previous})\sum_{q=1}^9\log\pi_\theta(a_q\mid s_q).
\]

初回のbaselineは同一初期重みの決定的9点曲線、その後は同じ訓練フレームの過去曲線EMA。baselineの計算はRNGを保存・復元し、現在の標本行動に依存しない。追加候補は従来と同じ最大2件・合法性・Plan合成。基本編集PGと追加提案PG、観測の条件付きPrune順位PGを実測BD報酬から計算する。整数演算やCodecを通常の微分で通過させない。

補助項は基本方策KL（0.1）、追加方策KL（0.02）、観測pool KL（0.01）、Scorerの全曲線反実仮想BD利得Huber（0.15）。追加Scorerは決定的な採否を教師回帰で学ぶ。Scorerのargmaxの微分をPGと称しない。未測定の全行動空間に対する厳密な期待値でもない。Ranking損失は本経路では使用していない。

`--objective point-j` は同じ9点収集・同じ更新周期における、各点Jと各点log確率の積の平均を使う対照である。過去の別runnerの更新順序まで同一と主張しない。`--learn none` は探索条件を保った重み固定対照、`--epsilon 0 --learn none` は探索・更新とも無効。

## 段階と学習範囲

| Stage | 編集判断の学習 | 観測側の学習 | 学習対象要素数 |
|---|---|---|---:|
| 1 | 基本6群＋追加Actor Core/Residual・Scorer | 固定 | 17,598 |
| 2 | 同上 | Where MLP | 18,176 |
| 3 | 同上 | Where＋Adapter | 20,520 |
| 4 | 同上 | Where＋Adapter＋fuse_mlp | 78,440 |

Rootの未使用672要素は対象から除外。観測の元42.pthは固定参照・固定候補pool・Amount・Add/Adjust用に保持する。Where 578、Adapter 2,344、融合末尾57,920要素を別の適応パラメータとして継承する。参照値への重み強制置換はしない。

Adapter/fusionは固定pool内のPrune元点を参照し、固定Prune位置headを介してWhere特徴へ残差を加える。原観測へ現在のAdapterを上書きしないため、他操作とAmountの分布を変更しない。実行上の競合・合法性によって後続の採用集合が変わる可能性は残る。固定prefixは384ch融合前表現のみを厳密cacheし、現在の融合層・Adapter・Whereは再計算する。BNの統計量はevalで固定し、対象のaffineパラメータは学習できる。

`--observer-stage auto` ではStage1から開始。開発ValidationでD1/D2がともに初期および段階入口以下、統合BDが段階入口から改善して当該段階の最良値を悪化させず、当該段階の対象モジュールに主目的PG（Scorerのみ教師損失）由来の非ゼロ勾配と実更新の累積証拠があり、Stage1では最終Plan、Stage2以降ではPrune集合が段階入口から変化、かつ当該段階で最低2曲線という条件を満たす場合だけ次へ進む。Adapter/fusionへは別々の累積曲線位置で連続2回の安全な改善確認を要求する。同じ位置の再呼び出しは加算せず、悪化/無効Validationで確認数をリセットする。期間が経過しただけで解凍しない。改善しなければ同じ段階に留まる。`fixed/where/adapter/fusion` の直接指定は、対応する段階の独立診断用である。

## 設定と入口

Pythonは研究室の `myOA` 環境を使う。hybridではSparsePCGC/SR workerが別環境 `sparsepcgc` で常駐し、GPUは既存workerのlockによって共有する。Network本体は現在CPU実行。`--cpu-diagnostic` の結果をhybridの証拠へ読み替えない。

```bash
# 開始：新規出力先を指定する。正式GOまでは短期検証に限る。
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd_NEW \
 --observer-stage auto --series loot,redandblack,david \
 --curves 8 --horizon-curves 8 --validation-every 2 \
 --epsilon 0.26 --epsilon-floor 0.08 --budget 1000

# 再開：同じrun、同じソース、同じhorizon・学習率・分割・探索設定を指定。
# --curvesだけは完了曲線以上の累積目標へ増やせる。
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd_NEW \
 --observer-stage auto --series loot,redandblack,david \
 --curves 8 --horizon-curves 8 --validation-every 2 \
 --epsilon 0.26 --epsilon-floor 0.08 --budget 1000 --resume
```

`--horizon-curves` は最初に決める予定総曲線数で、resumeで変更できない。探索率はこのhorizonの中点までcosineでfloorへ低下し、その後は維持する。`--curves` は今回実行する累積到達点。途中停止を理由に探索スケジュールを圧縮しない。Validationなしの `--validation-every 0` は独立診断用であり正式推奨ではない。

学習率の出発値：基本1e-5、追加1e-4、Where1e-5、Adapter1e-6、fusion1e-7。AdamW decay0、モジュール単位clip1。最適値やBD改善を保証する値ではない。各段階のgateを満たす前に次段階の性能を主張しない。

## Validation・best評価

既定の開発Validationは宣言済み4フレーム。訓練フレームや独立Testを `--validation-series` へ渡すと拒否する。評価入口は登録済みの複数IDをカンマで指定できる。

```bash
python -B train.py --test_route 12 --bd-curve-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_bd_NEW \
 --checkpoint /data/maejima/log/independent_experiments/route12_bd_NEW/best.pth \
 --series development/8i_loot_loot_vox10_1152_9f7fd7c6 \
 --output /data/maejima/log/independent_experiments/route12_bd_best_eval_NEW --budget 200
```

同じ入口で `initial.pth` を指定すれば更新0、`latest.pth` なら最新の完了曲線。各系列の全9点を保存する。CLIは登録された開発用フレームを評価するもので、これを独立Testと呼ばない。

## 任意PLYの推論入口

```bash
python -B train.py --test_route 12 --bd-curve-policy --mode infer \
 --run-root /data/maejima/log/independent_experiments/route12_bd_NEW \
 --checkpoint /data/maejima/log/independent_experiments/route12_bd_NEW/best.pth \
 --input-ply /absolute/path/input.ply --voxel-size 1.75 --peak 1023 \
 --output /data/maejima/log/independent_experiments/route12_bd_ply_NEW --budget 50
```

登録済みPlan・教師法線・正解PSNRを使わず、入力から候補をForward生成する。Native/SRプレビューと実際の符号化は必要。`inference/edited_integer.ply` とストリーム情報を保存する。これは入力座標系における量子化後整数PLYであり、逆量子化した物理座標と混同しない。実行検証の対象・結果はReport42を参照すること。

## 保存・選定・不正曲線

`initial.pth / latest.pth / best.pth / stageN_best.pth` を別保存する。初期bestは性能保証のため初期モデル自身。更新は探索なし開発D1/D2が双方非劣化かつ統合BDが改善した場合のみ。訓練探索曲線の最良値でbestを更新しない。Optimizer全モーメント、共通/観測/Python/NumPy/Torch/CUDA RNG、EMA、stage、選定値、履歴を保存する。再開は曲線完了境界のみ。未完曲線は旧log確率を再利用せず最初からやり直す。ソース・初期モデルhashの不一致は拒否する。

非単調や共通品質区間不足を含むstrict無効曲線は、既定では全点を診断保存して更新前に停止する。点の任意除外・補完はしない。明示した `--invalid-curve penalty --invalid-cost 100` では、実BDは欠測のまま保持し、制約違反行動に事前定義の別コストを返す拡張目的になる。これをBD=100%と報告しない。初期基準曲線そのものが無効な場合はpenalty指定でも停止する。この拡張は正式な性能改善の代替証拠にはならない。

## ログと再描画

- `curve_*.json`：全9点、候補、物理bits、復号PSNR、stream/Plan hash、BD-PG単独の勾配と補助込み勾配、実更新。
- `curves.csv`：Episode（curve）平均、実Training Step、Optimizer更新数、探索BD、J_BD、PG/補助Loss、stage、時間、Actual。
- `validation.csv / validation_history.json`：実施した位置だけの決定的開発BD。
- 最重要画像：`validation_bd.png`、`validation_objective.png`。`training_bd.png` と `optimization.png` は別図。
- `sources.json / source_snapshot / provenance.json`：再現用ソースとモデル/Native契約。Worker待機と曲線計測時間を区別する。

```bash
python -B train.py --test_route 12 --bd-curve-policy --mode plot \
 --run-root /data/maejima/log/independent_experiments/route12_bd_NEW
```

PNGはAgg/Pillow検証後atomic replaceし、完成曲線（Episode）ごとに更新する。未測定BDや途中曲線を0として描かない。読み取り用の正常PNGを保存途中で破壊しない。

## Stage1の安全な停滞解除（Report42追加）

固定観測のA/Bを8曲線比較すると全編集群に更新があってもgreedy Planは不変で、Whereを含むCでは実編集と開発BDに小さな変化があった。この診断を根拠として、Stage1に限り、8曲線以上、対象全編集群の有効勾配・実更新、連続した2回の開発ValidationでD1/D2およびJ_BDが初期・入口に非劣化、greedy PlanとJ_BDが停滞、という条件でWhereへ進める。単なる時間経過による解凍ではない。停滞を改善と表示せずbestも更新しない。Stage2→3、3→4には従来の改善・Prune変化・当該モジュールの実効学習条件を維持する。未達ならその段階に留まる。

## 不変なCodecプレビューの再利用

`bd_preview.ContractPreview` はbackend/Codec契約、Python/Torch/NumPy/SciPy、依存ソースhash、元点群hash、量子化幅、Anchor全座標hash、N0/N1・原点、候補Codec署名、特徴JSONとordered X2のhashを照合して既存プレビューを読む。検証receiptのない旧cacheを外部再利用しない。現在のActor/Scorer/Where/Adapter/fusionの出力は毎回計算し、プレビューJSONに含めない。元点群KDTree・axis orderの再利用と、固定観測の再利用は別のcacheである。性能差はReport42の同条件ペア試験を参照すること。

## 保存ソースでの旧Run評価

ソースhash不一致時にguardを無効化しない。Report42の旧revision評価は `reports/report42_route12_bd/export_saved.py` で検証済みsnapshotを新規ディレクトリへ復元し、`runtime_entry_template.txt` の記録付きasset-root Adapterで実施した。継承Selectorのreceiptがモデルの内容に加え元の絶対パスも署名しているためで、元モデルや署名ファイルは変更していない。これは研究室パス依存の対処であり、第三者環境への完全な可搬性を証明しない。

## 点別ログの注意

`curve_*.json` のpointsに残る `policy_first/policy_second/pg/loss/backward_seconds/optimizer_seconds` 等は継承collectorの診断値で、実際に更新した総損失やBackward時間ではない。本経路が最適化する値はsummaryの `pg_loss/aux_loss/scorer_loss/optimization_loss` と `primary_pg_audit/gradient_audit`。`update_seconds` は9点収集から更新までを含むtransaction時間で、Optimizer単体時間ではない。

## Report42の採用判定と承認後のコマンド候補

開発4の初期はD1 −3.536262% / D2 −4.406932%、Where8更新後は−3.536097% / −4.406854%。この候補は全4でのbest条件を満たさない。pilotのlootだけで保存されたbestを全4のbestへ読み替えない。正式な長期訓練開始はNO-GOであり、次の3フレーム32曲線設定は未実行の検証候補。CLI引数は実装・構文確認済みだが、この長期設定の改善効果は未検証。承認なしに実行しない。

```bash
# 承認後の上限付き検証候補（正式な改善モデルの長期訓練ではない）
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW \
 --observer-stage auto --series loot,redandblack,david \
 --curves 32 --horizon-curves 128 --validation-every 8 \
 --epsilon 0.26 --epsilon-floor 0.08 --minimum-stage-curves 2 \
 --first-lr 1e-5 --second-lr 1e-4 --observer-lr 1e-5 \
 --adapter-lr 1e-6 --fusion-lr 1e-7 --clip 1 --budget 2000

# 同じ設定で32曲線の累積到達点まで再開
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW \
 --observer-stage auto --series loot,redandblack,david \
 --curves 32 --horizon-curves 128 --validation-every 8 \
 --epsilon 0.26 --epsilon-floor 0.08 --minimum-stage-curves 2 \
 --first-lr 1e-5 --second-lr 1e-4 --observer-lr 1e-5 \
 --adapter-lr 1e-6 --fusion-lr 1e-7 --clip 1 --budget 2000 --resume
```

32曲線後の探索なし開発4で両軸非劣化・統合BD改善が複数回確認され、継続を承認した場合だけ、同じ引数の`--curves 32`を`--curves 128`へ変更して`--resume`する。horizonは128のまま。128/256/512を今回実行したとはしない。初期化中断はinitialから復元でき、完了した0曲線境界にはlatestも保存する。0曲線再開で初期Validationや履歴を重複追加しない。

```bash
# 最新モデルのValidation。選定に使えるのは宣言済み開発4のみ。
python -B train.py --test_route 12 --bd-curve-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW \
 --checkpoint /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW/latest.pth \
 --series development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df \
 --output /data/maejima/log/independent_experiments/route12_bd42_validation_NEW --budget 300

# bestモデルの開発4評価（独立Testではない）
python -B train.py --test_route 12 --bd-curve-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW \
 --checkpoint /data/maejima/log/independent_experiments/route12_bd42_APPROVED_NEW/best.pth \
 --series development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df \
 --output /data/maejima/log/independent_experiments/route12_bd42_best_NEW --budget 300
```

`--mode infer`の入力・出力例は前節の通り。Report42では実在する未登録名のPLYで圧縮・復号と`edited_integer.ply`出力を確認。ただし既知の訓練形状を別名にした試験であり、未知形状への汎化実証ではない。

### 実測からの時間予算

Where/hybridの平均約121秒/曲線、測定済み開発4のValidation時間を8曲線ごとに加算する。GPU待機は含めない。

|曲線数|Training Steps|学習のみ h|開発4・8曲線ごとを加算 h|余裕50%＋初期化20分 h|
|---:|---:|---:|---:|---:|
|32|288|1.07|1.85|3.11|
|64|576|2.15|3.70|5.89|
|128|1152|4.30|7.41|11.44|
|256|2304|8.59|14.81|22.55|
|512|4608|17.19|29.63|44.77|

最後の列の50%余裕と初期化20分は計画用の仮定で、実測値ではない。系列・段階・新規Actual率に依存する。固定観測・全warmで測った16.5秒/曲線をWhere/fusionの長期速度へ代入しない。詳細はReport42の`time_estimates.json`。

## 最終ゲート・再開の追補

Adapter/fusionへの移行には、同じ位置の再評価ではなく別の更新位置で連続2回の安全な開発改善を要求する。悪化・無効評価で確認回数をリセットし、確認数と位置を保存する。初期化直後の0曲線にもlatestを作り、0曲線再開でbaseline/初期Validationを重複追加しない。初期化中の中断ではinitialから再開する。最終revisionの実点群連続2対0→1→2再開は全重み・Optimizer・RNG・EMA・BD・Planで一致した。initialも再開によって書き換えない。

特徴枝の同Checkpoint上の読み取り専用診断では、Whereのみ/Adapter追加/fusion追加で訓練loot全9点のPrune集合は同一、logit差は最大約2.38e−7。特徴層の2更新での性能寄与は未証明であり、実更新数だけで次段階の成功を主張しない。
