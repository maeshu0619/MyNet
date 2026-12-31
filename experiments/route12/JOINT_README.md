# Route12 staged joint（Report37実験経路）

既存half/sharedの既定動作を変えず、`--staged-joint-policy`で選択する。観測42とCodecは固定。推論は既存の最大2候補とScorerの二軸採択。基本の各判断、追加Actor core/144残差、Scorerを段階的に更新する。

## 段階

総予定Stepの0–10%は追加residual＋Scorer、10–20%は追加coreも解凍、20–40%は基本Root/Selectorも解凍、40–100%は基本6群と追加3群を共同更新。Root未使用decision/dualの672要素は除外する。`--joint-core-after`と`--joint-boundaries`で変更可能。再開時は主要ソースhashも照合し、無断のコード変更を検出した場合は停止する。途中停止は`--max-updates`で、予定長を変えず再開する。

最終RDから基本PG、Anchorとの差から追加PG、Scorer Huber(.15)/順位(.04)、初期方策との同条件KLを使用。Report38ではKL>0.05で段ごとのLR倍率を半減（下限.05）、変更間隔を100環境Step以上とし、KL<.005なら×1.25で回復する（上限1）。状態はOptimizerへ保存する。KLによるLR低下だけで成功とはしない。KL参照は訓練のみで、推論時の正解行動強制はない。旧経験の無条件PG Replayはしない。

## 実行例

以下は実装したCLIの構文。正式hybridでの更新0・短期採否はReport37の検証状況を確認すること。研究性能を保証するコマンドではない。既存GPU訓練との同時実行は避ける。

```bash
# 正式候補：初期開発評価→段階的訓練→定期開発Validation→最終開発評価
python -B train.py --test_route 12 --staged-joint-policy \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal \
 --episodes 100 --steps-per-episode 100 --schedule-steps 10000 \
 --first-lr 0.00001 --second-lr 0.0001 --exploration-mode stage \
 --joint-core-after 0.1 --joint-boundaries 0.2 0.4 --validate-every 10

# 再開（同じRun。予定horizonと段階は保存設定を維持）
python -B train.py --test_route 12 --staged-joint-policy --resume \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal --episodes 100

# 正式候補の開発/固定評価。固定はモデル選択に使わない
python -B train.py --test_route 12 --staged-joint-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal \
 --checkpoint /data/maejima/log/independent_experiments/route12_joint_formal/best.pth \
 --group development --output /data/maejima/log/independent_experiments/route12_joint_eval_dev

# 任意PLY（新しい空のoutputを指定。実Codecプレビューあり、正解Plan/PSNR/法線不要）
python -B train.py --test_route 12 --staged-joint-policy --mode infer \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal \
 --input /absolute/path/input.ply --width 3 --peak 1023 \
 --output /data/maejima/log/independent_experiments/route12_joint_custom

# 既存CSVからPNG再生成
python -B train.py --test_route 12 --staged-joint-policy --mode plot \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal
```

`best.pth`は開発D1/D2双方非劣化＋少なくとも一軸改善時のみ生成。未生成ならlatestをbestと呼ばず初期/旧保護モデルも比較する。最終自動評価はlatestの開発評価。bestの評価は上記で別途実行。独立Testの自動再選定はしない。

日付別リンク、MyNetwork_train.txt、training.csv、episodes.csv、PNG、初期/latest/Episode/bestを保存。新schemaなので旧halfのOptimizerを直接resumeしない。登録済み祖先Checkpointからの初期化を維持する。

## 診断

`--cache-only`はCodecを起動せず一致する既測定値のみ再利用し、不一致ならCacheMiss。`--cpu-diagnostic`は別のCPU契約で新規符号化し、hybrid正式BD-rateとして扱わない。CPU診断は`--validate-every 0 --skip-initial-evaluation`を指定する。これらを正式訓練設定へ流用しない。

任意PLY adapterは入力と同じ未編集Codec観測を新規作成するため、初回は遅い。座標範囲/点数制限は継承しており完全無制限ではない。`edited_integer.ply`は整数格子、実ストリームの物理原点/幅はresult.jsonのactualを参照。

## Report38：保存形式・高速化・実行手順

**正式長期訓練はNO-GO。** 最新revisionのhybrid更新0全18条件、開発全9点、短期学習後の非劣化・改善の確認を先に行う。上の10000更新例はReport37の設定記録であり、新方式の推奨値として無条件に実行しない。稼働中のRunは停止・再開していない。

詳細は[Report38](../../reports/report38_route12/Report38.md)。CPUの同一warm条件3反復では、固定観測を再Forwardした5.274秒から1.805秒へ短縮し、勾配・Optimizer・更新後重みが一致した。限定条件の65.78%短縮であり、hybrid/全系列/coldでの速度保証ではない。4更新の比較では学習による推論RD改善は未検出。

新しいRunは詳細を`events/`のSHA付きJSONへ保存し、Checkpointはその参照を保持する。`training.csv`はscalar列、詳細候補・勾配監査はeventsを参照する。**再開・移送時はCheckpointだけでなくevents、config、source_manifest/source_snapshotも保持する。** Episode平均は実際に完了したTraining Step位置へ描く。Optimizer呼出数は別列に保存し、Validationも実施Step位置だけを表示する。PNG生成はEpisode終了時。

`--cache-fixed-observation`は固定42の中間観測だけをRun内で再利用する。入力byte、量子化、旧grid、重み、コード、Codec契約、context等のキーと生成物SHAを検証する。学習する基本判断、追加Actor、Scorer、最終Planや確率は毎回計算する。初回未知入力ではForwardを実行する。学習対象化した観測の結果は再利用しない。

以下はCLI確認済みの手順。hybridの正式性能は未検証であり、GPU競合が解消した後の検証枠で実施する。既存Runと異なる新しい空ディレクトリを指定する。

```bash
# 短期診断：共同更新を早めた別スケジュール。正式horizonの性能評価とは区別する
python -B train.py --test_route 12 --staged-joint-policy \
 --run-root /data/maejima/log/independent_experiments/route12_joint_r38_pilot \
 --episodes 4 --steps-per-episode 8 --schedule-steps 32 --max-updates 8 \
 --joint-core-after 0 --joint-boundaries 0 0.01 \
 --first-lr 0.00001 --second-lr 0.0001 --cache-fixed-observation

# 以下の長期候補は上記の必須検証を通過した後に使用する（現在はNO-GO）
python -B train.py --test_route 12 --staged-joint-policy \
 --run-root /data/maejima/log/independent_experiments/route12_joint_r38_formal \
 --episodes 20 --steps-per-episode 100 --schedule-steps 2000 \
 --first-lr 0.00001 --second-lr 0.0001 --exploration-mode stage \
 --joint-core-after 0.1 --joint-boundaries 0.2 0.4 --validate-every 5 \
 --cache-fixed-observation

# 同一revision・同一Runの再開。horizonとcache指定を含む設定は保存値を使用
python -B train.py --test_route 12 --staged-joint-policy --resume \
 --run-root /data/maejima/log/independent_experiments/route12_joint_r38_formal --episodes 20

# 開発全9点、Akima/PCHIP。固定・独立Testを再選定に使わない
python -B train.py --test_route 12 --staged-joint-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_joint_r38_formal \
 --checkpoint /data/maejima/log/independent_experiments/route12_joint_r38_formal/latest.pth \
 --group development --output /data/maejima/log/independent_experiments/route12_joint_r38_eval

# 元Runを変更せずログから再描画（出力先は別の空フォルダ）
python -B train.py --test_route 12 --staged-joint-policy --mode plot \
 --run-root /data/maejima/log/independent_experiments/route12_joint_r38_formal \
 --output /data/maejima/log/independent_experiments/route12_joint_r38_replot
```

CPUだけで短期診断する場合は`--cpu-diagnostic --validate-every 0 --skip-initial-evaluation`を追加する。再開・評価でも同じ`--cpu-diagnostic`が必要。CPU結果をhybrid正式基準と比較しない。`--max-updates`はその呼出しでの追加数ではなく累積停止Step。探索Phaseと段階的解凍Stageは異なるスケジュールであり、両方をログに残す。2000更新は共同学習1200Stepを確保する暫定候補で、必要時間はhybrid pilotと新規Actual数を測ってから確定する。

### 編集前revisionで走り続けている旧Run

変更後の作業木から古いRunを無条件にresumeしない。source guardを解除せず、保存ソースを隔離bundleへ出す機能を用意した。今回は既に`/data/maejima/log/independent_experiments/report38_saved_bundle/myNet`へexport済みで、**訓練は再開していない**。Native workerが必要とする兄弟`compress`も参照できる構造にしている。元Run停止後にユーザーが旧revisionを継続する場合だけ、次の手順を使う。

```bash
cd /data/maejima/log/independent_experiments/report38_saved_bundle/myNet
python -B train.py --test_route 12 --staged-joint-policy --resume \
 --run-root /data/maejima/log/independent_experiments/route12_joint_formal --episodes 100
```

この旧revisionへの再開にReport38の修正は適用されない。旧Runから新方式へのOptimizer/ログ移行は検証しておらず、同じRunで混在させない。
