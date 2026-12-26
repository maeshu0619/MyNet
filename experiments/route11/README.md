# Route11の二段階共同学習

量子化した入力から、旧Route10と同じ二段階で編集します。第1段は42.pthのPrune観測を使い、Route9のRoot、Count、分散編集、局所Actorと採点器で基本編集を決めます。第2段は旧Route10のActorと採点器を使い、階層・移送元・移送先・量・配置を選びます。候補の合法性、確定SOPA符号長、直接SR、Native Codecは既存実装を使います。

既定の `--pipeline shared` は、訓練で実測した第2段候補の復号座標と物理bitsを採点特徴にも再利用します。推論はSOPA確定長と直接SRによる既存の候補選択を使います。旧訓練経路の対照は `--pipeline legacy --intermediate-quality full --curriculum inherited --exploration .18` です。既存runの再開ではそのrunの設定を保持します。

`--intermediate-quality deferred` は第1段の中間状態のMPEG品質測定を遅延し、学習信号に使う第1段の最終出力でOriginal GTとの品質を測ります。Nativeの符号化とSR観測は実行します。`--intermediate-quality full` で各中間状態も品質測定する対照を実行できます。

両段の重みは検証済みのRoute10から継承します。第1段と最終出力のActual RDを記録して共同学習します。順位Replayは同じ第1段出力に属する経験だけを比較し、後半は成功Sourceの近傍も探索します。Rootには初期方策へのKL制約を加えます。`--root-anchor 0` は制約を外す対照です。品質はOriginal GTと最終復号点群のMPEG D1/D2で測ります。

`--learn first`、`--learn second`、`--learn joint` で学習箇所を指定します。共同学習では既定で16更新ごとに42.pthの既存のAmount・位置方策にもActualの学習信号を与えます。42.pthの学習率は既定で第1段の0.1倍です。`--observer-every 0` で42.pthを凍結した対照を実行できます。

## 訓練・再開

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 11 --episodes 16 --steps-per-episode 100 --validate-every 8

# 起動時に表示される run ディレクトリを指定
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実行フォルダ名
python -B train.py --test_route 11 --resume --run-root "$RUN" --episodes 32
python -B train.py --test_route 11 --mode plot --run-root "$RUN"
```

新規訓練ではEpisode数×Step数を探索日程にも使います。上の1600更新ではPhase 2・3・4の開始は更新321・801・1281です。探索率はRoute10と同じ0.45→0.26→0.15→0.08、Temperatureは1.35→1.10→0.90→0.80です。

新規の第1段出力にはActual観測が必要なため、キャッシュ利用時と新規符号化時で所要時間が変わります。初回の観測作成や細かい量子化条件では10秒を超えるStepがあります。定期Validationは訓練Stepとは別に全72点を測るため、その時間も上乗せされます。

再開時のEpisode数は通算で、保存した探索日程を引き継ぎます。最初から3200更新で4段階を進める場合は新規開始時に `--episodes 32` を指定します。`--schedule-steps` を訓練予定より長くすると、その日程の前半だけで終了することがあります。起動時に日程とPhase境界を表示します。既定の訓練幅は1.75、2.25、3.0です。Actual予算は `--budget` で指定する通算上限です。

端末には毎StepのEpisode・Step・更新数・秒数・Actual件数・推定残り時間を表示します。CSVの `first_seconds`、`candidate_actual_seconds`、`candidate_features_seconds`、`optimizer_seconds` で処理時間を確認できます。

日付別フォルダ `/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/` の直下に時刻付きのtxt・CSV・PNGへのリンクを作ります。実行フォルダ内の `training.jsonl` でも生ログを確認できます。

日付別の実行フォルダに `MyNetwork_train.txt`、`training.csv`、`episodes.csv`、縦並びのPNG、`initial.pth`、`latest.pth`、Episode別のCheckpointが保存されます。

## 評価・推論

```bash
EVAL=$(mktemp -d)
python -B train.py --test_route 11 --mode evaluate --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --group internal --series longdress sarah \
  --output "$EVAL/rd" --reuse-run "$RUN"

python -B train.py --test_route 11 --mode infer --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --group internal --series longdress --width 3 \
  --output "$EVAL/codec" --reuse-run "$RUN"
```

正式比較では `--group fixed` と `--group development` を別々に評価します。各9点のAkimaとPCHIPを保存します。`--validate-every` にEpisode間隔を指定すると、両分割の全4指標を満たす更新のみを実験内の `best.pth` に保存します。推論コマンドは登録済み点群を対象にします。

旧Route11の未編集点群から始める実験は `--from-unedited` で起動できます。従来の設定があるrunの再開・評価も従来の経路を使います。標準Route10の操作は [Route10 README](../route10/README.md) に記載しています。

学習損失は方策勾配を含むため正負に変動します。実測RD損失、各損失項、Validationを併せて確認します。短期試験で長期収束やBD-rate −4%超えを保証できる段階にはありません。新しい最良モデルの保存は固定・開発の全4指標で判定します。
