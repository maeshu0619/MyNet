# Report47：実装済みCLIと実行範囲

**既存約−4%モデルを置き換える正式採用はNO-GO。以下の64曲線は追加研究用の計画で、性能認定済みの正式設定ではない。自動実行していない。** 未学習からのgreedy改善は実測したが、目標性能・長期収束・hybrid回帰を保証するものではない。

`train.py`は9点greedy回帰・8曲線のCPU学習・保存復元・独立evaluate・未登録PLY推論を実行した入口。`broad_amount.py`は同じNetworkのAmount探索だけを修正した独立入口で、独自のreceipt/source guardを持つ。別入口で既存Runを再開しない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report47_route12_scratch/broad_amount.py

# 構文・設定を表示するだけ。64曲線を予定し、まず16曲線まで。
$PY -B "$ENTRY" --dry-run --cpu-diagnostic --diagnostic \
  --series loot,redandblack,david --curves 16 --horizon-curves 64 \
  --validation-every 8 --checkpoint-every 8 --budget 3000 \
  --epsilon .60 --epsilon-floor .08 \
  --reuse-run /data/maejima/log/20270101/MyNet_train/132454 \
  --reuse-run /data/maejima/log/20270101/MyNet_train/165701 \
  --reuse-run /data/maejima/log/independent_experiments/report47_cpu_dev4_initial

# 承認後の追加研究用。初期前処理は新規コンストラクタで、旧bestをロードしない。
# 同じ設定の--dry-runを外した形。性能目標の達成済みコマンドという意味ではない。
$PY -B "$ENTRY" --cpu-diagnostic --diagnostic \
  --series loot,redandblack,david --curves 16 --horizon-curves 64 \
  --validation-every 8 --checkpoint-every 8 --budget 3000 \
  --epsilon .60 --epsilon-floor .08 \
  --reuse-run /data/maejima/log/20270101/MyNet_train/132454 \
  --reuse-run /data/maejima/log/20270101/MyNet_train/165701 \
  --reuse-run /data/maejima/log/independent_experiments/report47_cpu_dev4_initial
```

64曲線=576 Training Steps、正常なら最大64回の共同Optimizer更新。初期ε0.60→下限0.08を予定期間の中点までcosine減衰する既存則を維持し、学習率は25%地点からcosineで下限20%まで減衰する。全508102要素の登録は最後まで維持する。4～8曲線で能力の最終判断をしないが、8曲線ごとのgreedy開発評価で実測傾向を確認する。

`--reuse-run`は依存関係が一致する物理符号化・復号・品質測定だけの再利用であり、モデル重み・行動確率・教師Planを初期化へ持ち込まない。基準キャッシュの再利用は非推移的なため、直接の親を明示する。学習対象Encoderの出力は再計算する。

学習率：基本1e−5、追加Actor1e−4、Scorer1e−3、観測Head/Adapter/Encoder各1e−6。群別clip=1、AdamW WD=0、温度倍率1、Amount sigma倍率1、観測KL係数0.01。未学習に最適と証明した値ではなく、実測で改善した対照設定を保持する。学習率増大の2曲線試験でgreedyが変わらなかったため、その設定は推奨しない。

上記は、操作量の局所priorを外す`broad_amount.py`の追加研究候補。通常の狭いAmount対照を再現する時は、開始前に`ENTRY=reports/report47_route12_scratch/train.py`へ変更する。既存Runの入口を途中変更してはいけない。新しい方式の2曲線後は両軸改善、4曲線後はD1/D2間の交換があるため、最適な設定や一般的な収束を実証したわけではない。

```bash
# 実際に開始時表示された同一Runのパスを設定する。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS

# 同一入口・同一horizonで再開。まず16曲線の中断を復元する。
# horizon8の今回の診断Runを64へ変更する操作ではない。
$PY -B "$ENTRY" --run-root "$RUN" --resume --mode train --curves 16 --budget 3000

# 16曲線の開発評価と時間予算を確認し、承認後にだけ64へ延長する構文。
# 予定horizonは開始時から64で、減衰則を後から変更しない。
$PY -B "$ENTRY" --run-root "$RUN" --resume --mode train --curves 64 --budget 3000

DEV=development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df

# 訓練プロセスが当該Runを使用していない時に実行。出力先はNEW。
# bestは探索なし開発評価で選ばれた場合のみ学習済みbestと呼ぶ。
$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate --cpu-diagnostic \
  --checkpoint "$RUN/best.pth" --series "$DEV" \
  --output /absolute/NEW_best_evaluation --reuse-run "$RUN" \
  --reuse-run /data/maejima/log/independent_experiments/report47_cpu_dev4_initial \
  --reuse-run /data/maejima/log/20270101/MyNet_train/165701 --budget 300

# 任意PLY。入力座標に対応するvoxel-sizeとpeakを明示する。
# GT法線・PSNR・保存済み正解Planは推論に渡さない。
$PY -B "$ENTRY" --run-root "$RUN" --mode infer --cpu-diagnostic \
  --checkpoint "$RUN/latest.pth" --input-ply /absolute/input.ply \
  --voxel-size 1.75 --peak 1023 --output /absolute/NEW_inference --budget 50

$PY -B "$ENTRY" --run-root "$RUN" --mode plot --output /absolute/NEW_plots
```

新しいRunは`/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/`、JST実日時で自動作成。resumeは同一ディレクトリを使う。CLIは既存のformal parserを継承し、`--initial-checkpoint`など未実装の引数は存在しない。

GPUは他ユーザーが使用中のため今回の新規検証はCPUのみ。`--cpu-diagnostic`を外したhybridは今回の未学習revisionで未認定であり、正式hybridコマンドとして紹介しない。CPUとhybridの数値を直接比較して同等性を主張しない。

## 既に初期化を完了した研究Runの再開

`181915`は訓練0曲線・Optimizer更新0回で、3訓練フレームと開発4初期評価を保存した。これはCPU2の元runtimeであり、高速runtimeへ途中変更しない。以下は`prepared_resume16_dry_run.json`で構文と復元設定を確認した追加研究用コマンドで、自動実行していない。

```bash
/home/maejima/miniconda3/envs/myOA/bin/python -B \
  reports/report47_route12_scratch/broad_amount.py \
  --run-root /data/maejima/log/20270101/MyNet_train/181915 \
  --resume --mode train --curves 16 --budget 3000
```

## 固定SRキャッシュを使う新規CPU Run

`cached_cpu.py`は同じ学習方式で、CodecのBLAS1設定と厳密SRキャッシュだけを独立runtimeとして追加する。既存CPU2 Runのresumeには使わない。9点・学習範囲・行動確率・主目的を減らして速度を演出しない。別Native契約の物理キャッシュも流用しない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report47_route12_scratch/cached_cpu.py

# dry-run済み。まず16曲線までに上限を置く追加研究用で、到達性能を認定した正式設定ではない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B "$ENTRY" \
  --cpu-diagnostic --diagnostic --series loot,redandblack,david \
  --curves 16 --horizon-curves 64 \
  --validation-every 8 --checkpoint-every 8 --budget 3000 \
  --epsilon .60 --epsilon-floor .08

# 開始時に表示された新Runの実パスを指定。horizonは開始時から64のまま。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B "$ENTRY" \
  --run-root "$RUN" --resume --mode train --curves 16 --budget 3000

# 開発BD・Actual・時間予算を確認し、承認後にだけ64曲線へ延長。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -B "$ENTRY" \
  --run-root "$RUN" --resume --mode train --curves 64 --budget 3000
```

同じENTRY/RUNで上記evaluate/infer/plotのCLIを使用する。`best.pth`は探索なし開発評価に基づく。訓練中の別プロセスで同じRunへ書き込まない。初期化・Validation・coldな未知編集のSR計算はなお必要であり、duplicate SRの98%以上短縮を全体速度へ適用しない。長期実行や既存約−4%への到達は未検証。正式モデル置換はNO-GOのままである。
