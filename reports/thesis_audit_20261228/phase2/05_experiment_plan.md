# 最小の追加検証計画（今回は新規実験なし）

## 現データだけで先に完了する作業

E0（C1/C2/No5/6/24）：route8_table44_source.json、selection_history30/54/78、現PDF59–60を照合して旧Route8というラベルを確定。旧78ページ/図4.4は著者から取得。新規GPU不要。

E1（No11–19/22）：保存済み各point result.json/summaryとStep/Episode CSVから9点表・Akima/PCHIP・操作統計・時間を整理。現在の正式4値はruntime_validation.csvにsnapshot。異なる評価集合を合算しない。GPU不要。

E2（C8/No23）：ricardo_baseline_evidence.jsonを使用。幅2.5は4560bits=(497+73)*8、D1 54.9505/D2 56.1580、幅3は4576bits=(499+73)*8、D1 53.4639/D2 54.3849。frame0108の無編集曲線が対象。提案側rowは4448/4312bitsで別。2.5点が3点を支配することと、曲線関数のstrict妥当性を分ける。元9点を削除せずstrict無効・診断値・有効件数を併記。最新halfの同条件hybrid全9点を確認するまで、現象解消としない。

## 保存Checkpointを使う将来評価

E3（P02/P04、No18/24）：half更新0と正式4値が得られた保存Checkpointを同じ固定/開発フレームで比較。現4000値と旧Route10の差だけでは「学習が壊した」と断定できない。更新0の同じ正式全4指標が不足するため。

```bash
python -B train.py --test_route 12 --half-rd-policy --mode evaluate \
 --run-root RUN --checkpoint RUN/initial.pth --group development --output NEW_INITIAL_DEV
python -B train.py --test_route 12 --half-rd-policy --mode evaluate \
 --run-root RUN --checkpoint RUN/episode_0040.pth --group development --output NEW_UPDATED_DEV
```

上記は将来の構文案で、本調査では実行していない。入力は記録済みhybridと同条件。利用可能な既存結果を先に照合し、重複Actualを避ける。成功は固定/開発全4指標非劣化+少なくとも一指標改善、系列別悪化を隠さない。失敗なら旧最良維持。時間はCold/Warmで異なり、現ログではValidation初回1508.48秒/新規24件、4000回795.24秒/新規3件。同条件の将来所要時間をこの比率で保証しない。

E4（No18/21）：同一frame/q/codecで無編集/基本のみ/追加込み、重み固定/学習後を揃える。既存Route31や別フレームの値を引き算して相乗効果を証明しない。構成無効化はPlan/特徴の条件を明示し、初期の同等性確認後に実施。追加のみは分布外対照であり必要性証明と混同しない。

E5（No27）：複数学習seedは改善を主張する場合に必要。期限が合わなければ一seedの限界を明記して主張を限定する。新規長期訓練を本調査では始めない。

## VVN同条件比較

E6（C9/C14/No25/28–33）：以下の実ファイルを確認した。
- `/data/maejima/data/ground/8i/longdress/longdress_vox10_1300.ply`
- `/data/maejima/data/ground/8i/soldier/soldier_vox10_0690.ply`
- `/data/maejima/data/ground/MVUB/sarah/frame0023.ply`

ただし存在だけでは独立性・同条件比較の成立ではない。42/Root/Selector/Codec等の祖先学習履歴は未確定、VVN側のCodec重みSHA/完全条件/公開重みも確認できていない。今回はGPU評価せず、GT hash/peak/量子化/AE/SR/pc_error/法線/補間/共通範囲の比較manifestを先に作る。registered splitへ登録しただけで独立Testと名付けない。

現CLIは直接PLY未対応なので、存在しない`--input`を今通る評価コマンドとして提示しない。04のadapter後に専用manifestへ登録して上記evaluate/infer相当を実行する計画。VVN実装・重みの一次公開元は今回検索では確認できず、未公開/不存在と断定しない。同条件を揃えられない間は参考値比較に限定し、太字で優越を主張しない。

## 品質・時間の測定契約

cached_metric.py:44–46はOriginal GT fileA、最終復号fileB、GT normals inputNorm、resolution=entry.peak、singlePass0、hausdorff1、color0、dropdups2、neighborsProc1、averageNormals1、threads指定。法線は既存Reference側のprovidedまたは推定方式のreceiptを使い、条件が違うものを同一D2とみなさない。bppはOriginal点数、総bitsは主+side。キャッシュは復号byteとGT/法線/metric条件のhash付き。

既存Step時間にはNative、Actual、測定、候補特徴、Optimizer等があるが、SOPA/SR/Encoder/Decoder別の純推論時間が全て分離済みとは限らない。不足は同じフレーム/重み/行動/backendでcold/warm各数回、GPU同期範囲を明示して平均/中央値/p95を測る計画。学習BackwardとMPEGは純推論前処理から分離する。
