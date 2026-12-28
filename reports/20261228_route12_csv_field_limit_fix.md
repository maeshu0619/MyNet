# Route12：Episode終了時のCSV field limitエラー修正

対象Run：`/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b`

## 原因

構文エラーではなく、Python `csv`の既定フィールド長上限131,072文字による実行時エラー。
Step 4の`cf_details`は135,853文字あり、Episode 1終了（100更新）時のPNG生成で`training.csv`を再読込した際に失敗した。
例外処理側も同じ描画を再実行したため、同じ例外が二重に表示された。

最新Checkpointの履歴は100更新まで保存され、Optimizer（second）と10,000予定更新の日程も残っていた。重み更新自体が失敗したものではない。

## 修正

- `experiments/route12/safe_monitor.py:read`だけに、長いフィールドを読める上限設定を追加。
- 環境の整数範囲に合わせて上限を設定し、読込終了・例外時とも以前のプロセス全体設定へ戻す。
- `newline=''`でCSV内の改行・引用符を正確に保持する。
- CSVの内容や候補詳細を削除・短縮しない。
- Network、損失、探索、学習率、Codec、Checkpoint形式は変更しない。

## 確認

- 変更前の実CSVで同じエラーを再現。
- 200,000文字超の引用符・カンマ・改行・日本語を含むフィールドの完全読込テストを追加。
- 正常読込時・読込例外時のfield limit復元をテスト。
- 既存の描画・選択・RNGテストを含む`experiments.route12.shared_tests`が合格。
- 実際の100行CSVから15枚のPNGを再生成し、Pillowで全画像を検証。
- 既存の日付別`total_loss.png`シンボリックリンクも正常な画像を参照。
- 保護対象Checkpoint・CSV・設定・既存エラー記録のSHA-256はすべて不変。
- 長期訓練・追加Actual符号化は実行していない。

保護コピー・診断・テスト・画像検証の保存先：
`/data/maejima/log/independent_experiments/route12_csv_limit_20261228/`

## 再開

100更新は保存されているため、同じRunを指定して101更新目から再開する。
既存設定はhybridであり、`--cpu-diagnostic`を追加しない。

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --half-rd-policy --resume \
  --run-root /data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b \
  --episodes 100 --validate-every 10
```

過去の`interruption.json`は障害発生時の記録としてそのまま保持した。PNG再生成の成功は独立した`render_verification.json`に記録した。
