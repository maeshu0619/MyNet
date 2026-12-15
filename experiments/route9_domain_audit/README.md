# Route9のデータセット・系列別RD監査

8iは固定・開発各4フレームの実測を系列ごとに集計する。MVUBとUVGは、既存のRoute9訓練分割にある2系列ずつを比較に使用する。Actor64＋採点器64と8iだけで学習・校正した既存の共同採択ヘッドを凍結し、全9点で物理bitsとMPEG D1/D2を比較する。外部データをヘッドの訓練や校正に使わない。これらのフレームは、標準Route9については独立Testではない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_domain_audit_XXXXXX)
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_domain_audit.summarize --run "$RUN" --only-8i
OPENBLAS_NUM_THREADS=2 "$PY" -B -u -m experiments.route9_domain_audit.measure --run "$RUN" --budget 150
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_domain_audit.summarize --run "$RUN"
"$PY" -B -m unittest experiments.route9_domain_audit.test_summary
```

外部の共同ヘッドは従来の幅2.25・3.0、強度1.0、8候補、全モデル合意を使用する。`selection_frozen.json` に選択の署名を保存した後、選択候補を符号化する。別途、各フレームの事前指定した1幅で、同じ総bitsの既測定候補から両軸のPSNRが改善する候補があるか確認する。この事後診断値は推論やCheckpoint選択に使わない。`summary.csv` には厳格に有効な正式BD-rateと全点診断値を別列で保存する。
