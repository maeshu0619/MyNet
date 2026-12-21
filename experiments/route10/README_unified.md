# Route10 統合RD試験版

この文書は移行前の再現記録です。現行の統合型学習は `train.py --test_route 11` から起動します。 [Route11の実行手順](../route11/README.md)

`--unified-rd` は量子化済みの未編集点群から開始します。凍結Route9や42.pthによる編集は推論経路に入りません。標準・完成Plan版はそれぞれ従来のコマンドで使えます。

## 設計

- Actorが合法な操作・階層・Source・Destination・Amount・Placementを条件付きで選び、最大2操作を組みます。局所Add／Prune、Swap、分散Prune、Count、親単位Prune、Merge／Restoreに対応します。複数点の配置は、学習した操作パラメータから決定的に実現します。
- 候補ごとに仮の整数編集を作り、Keepを含む最大3択から採点器で選びます。推論では上位候補のSOPA確定長と、設定に応じて直接SRの特徴を使います。Actual符号化・復号とMPEG評価は採択後の候補に限ります。
- 学習では生成した候補をActual評価し、物理bitsとOriginal GT基準のD1/D2から損失を計算します。Actorは候補生成の結合log probabilityでREINFORCE更新します。採点器は候補の実測損失を選択確率で重み付けした期待損失を最小化します。
- `--objective worst` は同品質対数レート差のD1/D2の大きい方です。`mean` は平均、`mse` は復号MSEとの比較、`cd` は符号量変化率と近似CDを使う対照です。RD補間は外挿せず、範囲外処理とMSEへの代替をログに記録します。
- `--balanced-count` はX2を保ちつつ、N1を減らした後でN0を維持・増加する候補を追加します。`--credit leave-one-out` は各提案を除いた場合との実測期待損失差でActorを更新する対照です。

## 開始・再開

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 10 --unified-rd \
  --backend hybrid --proxy quantized --objective worst \
  --global-count --nonempty-proposals \
  --episodes 2 --steps-per-episode 100 --schedule-steps 400 \
  --train-widths 1.25 2.25 3.0 --validate-every 1

# コンソールに表示された実行フォルダを指定
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実行フォルダ名
python -B train.py --test_route 10 --unified-rd --resume --run-root "$RUN" --episodes 4
```

`--inherit-standard` は標準Route10のActorの対応重みを初期値に使う対照です。推論時は統合版のCheckpointだけを読みます。`--frozen` は更新しない対照。`--proxy original` はOriginal GTから候補の被覆特徴を計算します。`--reuse-actual-features` は訓練中に候補のActual復号座標を幾何特徴に再利用する対照です。`--backend cpu` による比較は診断用です。全9点評価には基準カーブと同じ `hybrid` を使います。

`--episodes` は再開時も通算値です。`--budget` は新規Actual符号化の通算上限。`--probe` は留保した2条件で候補品質・Regretを記録します。評価測定の代価は上限に含まれます。

## 推論・全9点評価

```bash
# 学習runを保護するため評価設定だけを独立フォルダへコピー
EVAL=$(mktemp -d)
cp "$RUN/config.json" "$EVAL/config.json"
python -B train.py --test_route 10 --unified-rd --mode infer --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --group internal --series sarah --width 3 \
  --output "$EVAL/infer"

python -B train.py --test_route 10 --unified-rd --mode evaluate --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --reuse-run "$RUN" \
  --group internal --output "$EVAL/rd"

# 任意の入力PLYを、候補のActual評価なしで採択・符号化
INPUT=/path/to/input.ply
python -B train.py --test_route 10 --unified-rd --mode infer --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --input-ply "$INPUT" --width 3 \
  --output "$EVAL/encode" --budget 1
```

登録済み系列を評価します。`--group fixed` と `--group development` は正式比較用です。任意PLYの入力時はSOPA確定長と直接SRから基準特徴を構築し、候補生成のContextには中立値を使います。この経路のBD-rateは別途検証が必要です。`--mode plot --run-root "$RUN"` は保存済みログから図を再作成します。日付別ログと実行フォルダにStep／Episode CSV、損失図、Checkpointを保存します。

性能の正式基準は [標準Route10の評価済みCheckpoint](/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/manifest.json) です。

短期試験では、内部の8i・MVUB各1フレームの全9点Akima平均が初期 −0.222%／−0.202%、4更新後 −0.205%／−0.179%でした。標準モデルを採用したまま、統合版を独立した研究用として保存しています。 [短期Actual試験の報告](/data/maejima/log/independent_experiments/route10_unified_20261221.msIDX3/REPORT.md)
