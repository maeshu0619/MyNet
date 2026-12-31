# Route12 Validationの旧Baselineレコード互換性修正

対象：`110500_route12_ruvdui0b`、1,000更新後、fixed loot・Voxel幅2。

原因は構文ではなく、旧未編集Baselineレコードに`n0/n1`およびNativeの`low`等がないこと。訓練時の標準encodeレコードでは揃っていたため、Validationの未編集Baseline採択で初めて問題が顕在化した。

`experiments/route12/planning_input.py:Corpus.state_from`でStateへ渡す前に正規化する。

- Native参照が欠ける場合、選択済みPlanの整数集合を標準`env.encode`へ渡して完全なレコードを得る。既存の厳密入力キャッシュを利用し、学習や候補の選び直しはしない。
- 元レコードと総bits、主・補助streamのSHAが一致しない場合は例外にして、差を隠さない。
- 点数だけが欠ける場合はPlanの実座標からN0/N1/N2を導出し、side headerの保存点数・幅・物理bitsと照合する。
- 既存キャッシュ辞書を直接変更せず、RootとAnchorが同じ場合の共有関係も維持する。
- Codec、Decoder、Network、損失、探索日程は変更しない。

点数欠落の再現・復元・不正点数/streamの拒否・旧BaselineからのState構築を含む9テストが合格。実キャッシュのPLY/streamで照合済み。

さらに保存済み1,000更新Checkpointから、エラーと同じloot/幅2/hybrid経路を`--mode infer`で実際に実行し、終了コード0と出力`result.json`を確認した。旧Baselineと標準レコードの主・補助stream SHA一致検査も通過した。訓練は再開しておらず、既存Checkpoint・訓練CSV・設定のSHAは不変。

記録：`/data/maejima/log/independent_experiments/route12_count_metadata_fix/`。最初の点数のみ補完した診断では`low`欠落も確認され、そのログも残し、最終修正後の成功ログは`failed_case_retry.log`、数値は`verification.json`に保存した。

再開すると1,000更新終了時のValidationを再実行し、完了後に1,001更新目へ進む。

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --half-rd-policy --resume \
  --run-root /data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b \
  --episodes 100 --validate-every 10
```

今回確認したのは停止した条件の正常実行とレコード互換性であり、今後の全評価条件に別の障害がないことを保証するものではない。
