# Route12：旧Route10の等価継承・疎なPlan合成と短期共同学習

結論：旧第1段の編集能力を失った以前のRoute12から進み、旧第1段・第2段を実際のForwardで継承し、loot・davidの全9点、計18条件で旧Route10と同じ編集・Codec入力・stream・復号品質を再現した。元入力と疎なPlanから第2段の構造特徴を計算し、最終出力を一つのPlan適用で生成する独立経路を追加した。

ただし、今回の学習後モデルは両系列での非劣化を満たさず、不採用である。中間のNative観測と旧初段内部の一部全点配列も残る。全系列・固定/開発Validationでの採用条件を達成した完成版とは報告しない。旧標準モデルを維持する。

## 1. 比較基準と保護

旧Route10の比較Checkpointは`route10_000016.pth`、SHA-256は`d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232`。保存済み正式評価は固定D1 −3.431875959%、D2 −4.069208839%、開発D1 −3.536262357%、D2 −4.406931750%。全Checkpointを再探索した意味での絶対最高とは主張しない。

実験保存先：[/data/maejima/log/independent_experiments/route12_integrated_20261223.OIcffw](/data/maejima/log/independent_experiments/route12_integrated_20261223.OIcffw)。`route12_before.tar`、`reference_sources.tar`、旧Checkpointの複製、`git_before.patch`、`protected.sha256`を保存した。今回のソース変更は`experiments/route12/`に限定し、本レポートを追加した。開始時から存在したRoute11・train.pyのGit差分は今回の変更ではない。

同じRTX A6000、hybrid Native契約`b1416219b79295d48b932a7d7ba16d1a83c4f7fb96e8a93bbb8dec1355e0a9c1`を使用した。ユーザーの訓練プロセスは停止していない。開発中に非効率な旧実装を実行していた今回専用の診断プロセスだけを中断し、そのログを残した。

## 2. 継承したNetworkと処理

旧Route10の第1段は単一の小さな固定Networkではない。Prune観測Network、Root、分散Prune、Fine、Top、局所候補Actor、Selectorと周辺アルゴリズムの組合せである。これらを旧Route11の継承ローダーから同じ形状・重みで読み込む。第2段Actor・Scorerも基準Checkpointをそのままロードする。部分ロードや不足Tensorのランダム補完は行わない。

| モジュール | 全パラメータ数 | 役割 |
|---|---:|---|
| 第1段Root | 9,505 | Stop/StartGT/StartPrune/Count |
| 分散Prune | 650 | 分散削除候補の判断 |
| Fine | 1,474 | 細幅の編集候補 |
| Top | 1,322 | 第1段候補の選択 |
| 局所Actor | 2,717 | 基本編集の候補提案 |
| Selector | 1,202 | 第1段候補の採択 |
| Prune観測Network | 625,792 | 学習済み構造特徴と基本Voxel編集 |
| 第2段Actor | 630 | Family/Scale/Source/Destination/Amount/Placement |
| 第2段Scorer | 626 | 2軸の予測利得 |

表は学習対象だけでなく全パラメータ数である。Prune観測Networkの特徴Encoderは旧`models/route6/model.py:configure_finetuning`の凍結設定を維持し、編集判断ヘッドを学習する。すべての625,792パラメータを更新したとは主張しない。編集判断に関係する9モジュールでは実際の勾配・更新を確認した。

実装は`integrated_policy.py:Models`、`first_planner.py:first_forward`、`planning_input.py:Corpus.observation`。旧`Environment.transition`で第1段の出力点群を順次置換する代わりに、同じ判断結果から疎なPlanを構築する。基本編集の内部依存順序、Root Countの補正、細幅Top/Selector分岐は維持した。

## 3. 実際の構成と残る中間処理

```text
未編集整数X0と不変な構造インデックス
 → 旧第1段の学習済み判断 → 基本Plan
 → 原入力＋基本Planから占有・候補特徴を投影
 → 旧第2段Actor → 多重解像度Plan候補
 → Codec/SRプレビュー＋Scorer → 選択
 → Plan合成 → 元X0へ最終Planを一回適用 → 出力
```

内部の候補判断は複数回ある。最終Planの適用が一回であることと、内部の候補生成や仮編集が一回であることは異なる。

削減できた処理は、第2段のために編集後X0全体からGroups・階層構造を再構築する処理である。元入力のインデックスを再利用し、疎な追加・削除で更新する。学習済みの判断結果や古いNN特徴を再利用するキャッシュではない。

残る処理も明示する。

- 旧PruneモデルのForward内部は全点の出力座標を生成する。その実行時の行動記録からPlanを組み立て、旧実現処理との一致を検査した。内部の全座標生成まで除去できたわけではない。
- 旧第1段のSparseStateに必要なRootのプレビュー配列を残している。
- SOPA/SRの非局所依存を保つため、Native観測と完成候補の全座標プレビューを残している。
- 大量削除時の最近傍計算は、残存する元点だけの参照KDTreeを構築する場合がある。追加点は別KDTreeで扱うが、全域インデックスを常に不要にできたわけではない。

従って「二段階を包んだだけ」からは構造計算・Plan出力を変更しているものの、中間全点処理の完全排除は未完了である。単一の候補生成Forwardへ完全に融合した設計ではない。

## 4. Planの合成と合法性

`plan.py:Plan`は追加集合A・削除集合Rを正準化した整数集合として保持する。二つの合法な逐次Planについて、元入力に対する合成は次式とした。

\[
R=(R_1\setminus A_2)\cup(R_2\setminus A_1),\qquad
A=(A_1\setminus R_2)\cup(A_2\setminus R_1).
\]

これにより第1段追加→第2段削除、第1段削除→第2段復元が相殺される。各段の存在/非存在条件と重複を検査し、最後に\(Y=(X\setminus R)\cup A\)を適用する。`compile_atomic`は一つの座標インデックスと占有maskを使い、旧原子編集の順番・不採用条件を再現する。最初の実装は原子編集ごとに元点インデックスを作り直して遅くなったため、測定途中で修正した。

N0/N1は合成後の集合から得る。親占有は削除・追加の階層別参照数を更新し、占有数がゼロになった親だけを消す。Codecの順序は別に保持し、単なる占有数一致ではなくordered X2・streamも検査した。

## 5. 第2段の特徴を維持する方法

旧19次元ベクトルの順序・尺度は変更しない。`projected.py:Space`は旧`route10.proposal.Space`を継承する。`projected_pool.py`は旧poolの探索条件を維持し、点集合へのアクセスを疎なOverlayへ変更した。今回Amountの上限だけを拡大する変更は行っていない。

| 次元 | 旧特徴 | 等価計算 |
|---|---|---|
| 0 | Scale/6 | 旧値を維持 |
| 1 | Restoreフラグ | 同じ候補Family |
| 2 | log(1+被覆量) | 元Root参照の最近傍距離をOverlayで正確に計算 |
| 3 | 移送距離/16 | 同じSource/Destination |
| 4 | Amount/4 | 旧1・2・4を維持 |
| 5–7 | Sourceの正規化座標 | 削除後の極値と追加点から境界を更新 |
| 8–10 | Destinationの正規化座標 | 同上 |
| 11 | log(Voxel幅) | 同じ条件 |
| 12 | log(1+bits)/12 | 実Native観測。局所占有数から近似しない |
| 13 | Keep | 同じ候補判定 |
| 14 | Plan内深さ/4 | 同じ生成順序 |
| 15 | Placement/3 | 同じ配置 |
| 16 | log(1+N0)/14 | 元N0−削除数＋追加数 |
| 17 | 実削除X0数/8 | 疎なセル内集合 |
| 18 | 成功Sourceへの近接 | 同一Anchorに紐づく訓練経験だけ使用 |

Scorerの4次元SR幾何特徴も旧順序を維持し、19次元と連結する。X1/X2集合・親子関係・セル内点は`Hierarchy.update`と`OverlayGroups`で計算する。SOPA確率やSR出力を単純な局所差分で置換していない。

これには実測上の理由がある。`sr_count`診断では同じX2/N1を保つ一つのX0削除について、削除位置を変えても復号点群が同じになり、SRから除かれる点が入力の削除位置から約110.58/14.25格子離れる事例を確認した。SRの大域top-kが原因であり、局所的な穴特徴だけで正確な復号差分を保証できない。条件を厳密に揃えた4候補では、保存された同一SR logitsからの点選択がActual復号と4/4一致したが、この最適化はまだ本経路へ導入していない。

## 6. 更新0の等価性

`planner_nine_compact/summary.json`で18/18条件一致。保存済み最終Planの読み込みではなく、実際の第1段・第2段Forwardと候補生成を実行した。実測結果は同じ整数入力・Native契約のキャッシュを再利用しており、18条件すべてを毎回新規符号化したという意味ではない。

比較対象は第1段の候補・選択、第2段の合法候補、19次元特徴、SR特徴、Actor/Scorer出力、選択、整数集合、N0/N1、X1～X7、ordered X2、主stream/side、総bits、復号PLY、D1/D2。第1段leaf moduleの入出力Tensorハッシュも比較した。ただしPrune観測モデルの全中間latentを独立に二重実行して比較したわけではなく、同じForward・重みと実行時原子編集の再現性を検査した。

| 訓練系列 | 旧Route10＝更新0 Akima D1 | D2 | PCHIP D1 | D2 |
|---|---:|---:|---:|---:|
| loot | −3.489198% | −3.440811% | −3.557525% | −3.443929% |
| david | −4.546397% | −4.611039% | −4.506789% | −4.549280% |

Voxel幅は1、1.25、1.5、1.75、2、2.25、2.5、3、4。品質参照はOriginal GT、符号量は付加情報込み。共通品質範囲と曲線交差は各summaryに保存した。lootの曲線には交差警告がある。系列別の上表を固定/開発の平均値と比較しない。

## 7. 共同学習の目的と勾配

まず演算等価性を優先し、学習処理は旧Route11の実測目的を継承した。無編集Xを基準とする各軸の対数同品質レート差は

\[
\ell_m=\log\frac{B(Y)}{B(X)}-
\log\frac{B_{GT,m}(q_m(Y))}{B_{GT,m}(q_m(X))}.
\]

二軸の平均と悪い軸を組み合わせ、\(u=\frac12\operatorname{mean}_m\ell_m+\frac12\max_m\ell_m\)とする。単一条件の値であり、BD-rateではない。補間範囲外等の扱いは既存`rd_cost`を継承しstatusを記録した。Original GTに対する最終復号品質を使用し、Anchorだけを品質の正解にしていない。

第1段は0.75×基本PlanのActual＋0.25×最終PlanのActualによる方策勾配、状態ごとのEMA、初期RootへのKLを使用する。第2段は実際の条件付き標本確率に対する方策勾配、Keep/候補の両方を測定した条件付き期待RD、補助HuberとペアReplayを使用する。古い候補は同じAnchorハッシュ内だけで比較する。離散編集やCodecを直接微分しているわけではない。

`first_credit=anchored`、Root KL重み0.1、Replay0.04、AdamW、weight_decay=0、clip=1。4更新対照では観測ヘッドを毎Step更新した。保存済み旧Actualは訓練状態の行動に依存しない初期EMAとして使うだけで、旧Planを推論へ渡していない。

| LR比（初段/後段） | 初段LR | 後段LR | 更新数 | 結果 |
|---|---:|---:|---:|---|
| 0.01 | 5e−7 | 5e−5 | 4 | 両段階の重み更新を確認、非劣化は未達 |
| 0.1 | 5e−6 | 5e−5 | 4 | loot改善、david悪化。非劣化は未達 |

比0.01のL2更新量はRoot 7.66e−5、Prune 9.36e−6、Fine 2.25e−5、Top 9.47e−6、局所Actor 2.97e−5、Selector 2.43e−5、観測Networkの学習部分6.77e−5、第2段Actor 0.002831、第2段Scorer 0.003217。各モジュールでゼロでない勾配があった。

初段のclip前最大ノルム188.529は観測ヘッドの寄与が支配的で、4/4更新で初段clipが発生した。単にLRを下げたから安定性が解決したとは判断しない。多くの原子行動のlog probabilityの和と、モジュール間の勾配尺度が次の課題である。行動数で安易に割る変更は確率勾配の意味が変わり得るため、今回無検証では加えていない。

## 8. 学習後の全9点Actual評価

| 方式 | 系列 | Akima D1 | D2 | PCHIP D1 | D2 |
|---|---|---:|---:|---:|---:|
| 更新0 | loot | −3.489198% | −3.440811% | −3.557525% | −3.443929% |
| LR比0.01・4更新 | loot | −3.483091% | −3.434268% | −3.551564% | −3.438626% |
| LR比0.1・4更新 | loot | −3.514892% | −3.449325% | −3.586545% | −3.455170% |
| 更新0 | david | −4.546397% | −4.611039% | −4.506789% | −4.549280% |
| LR比0.01・4更新 | david | −4.557945% | −4.609513% | −4.513991% | −4.547758% |
| LR比0.1・4更新 | david | −4.488907% | −4.564218% | −4.453766% | −4.505498% |

学習によってPlanは変わり、lootの改善も得たが、両系列・両軸の維持改善には失敗した。候補生成能力の継続的向上、上位2枠の保持率改善、未知系列での選択改善を今回の小標本から断定しない。新規の優良複合編集を一般的に発見できることも未実証である。試験Checkpointを保存し、旧最良モデルは置き換えない。

訓練分割で非劣化が成立していないため、今回固定/開発Validationを繰り返して設計調整することはしていない。他7系列の正式9点評価、正式4指標の再現・採用判定も未実施。独立Testは使用していない。既存の正式基準を保存済み結果として確認したことと、今回Forwardで正式全72条件を再評価したことは区別する。

## 9. 時間とActual再利用

同じ4条件・seed・初期重み・初段更新頻度・利用可能なキャッシュを与えた短期測定：

| 経路 | 平均秒/Step | 中央値 | p95 | 新規Actual |
|---|---:|---:|---:|---:|
| Route11 | 11.529 | 9.607 | 21.654 | 6 |
| Route12 Plan＋Native再利用 | 10.368 | 8.688 | 19.639 | 0 |
| 同＋参照KDTree改善 | 10.287 | 8.427 | 19.645 | 0 |

約10.8%の差だが4件だけで、純粋なNetwork融合による高速化率ではない。旧Route11は別runのNative-onlyキャッシュを再利用し損ねており、今回のRoute12はこれを厳密なキーで再利用する。このActual回数差を隠さない。両者の4更新後のモデルTensorは一致した。

同一Native入力を再利用するキーには入力整数集合、N0/N1、Voxel幅、Native契約、元データSHAを含めた。品質評価は別のGT/法線契約で確認する。重み更新後の行動やNN特徴を古いキャッシュから返していない。

旧Route10の同じ4状態では、初回は平均約5.53秒（プレビュー初期化を含む）、二巡目は平均約0.048秒だった。これは固定初段の編集済み結果も再利用してForwardを省略する条件であり、初段の学習用Forwardを実行するRoute12との純粋な設計比較には使えない。「固定解除だけなら同じ時間」という予想は、この実行内容差がある場合には成立しない。

占有階層の差分更新だけの診断ではloot約0.0077秒対全再構築0.0237秒、david約0.0041秒対0.0096秒。元インデックス構築を除く局所処理時間であり、Step全体の速度比ではない。

新規Actualは合計132件。各budgetの内訳は`final_receipt.json`に保存した。比較・再開試験を含めた短期実行を複数回行ったが、長期訓練は実施していない。SRの総呼出数と全処理の完全な内訳ベンチマークは未集計であり、Native requestsとSR回数を同一視しない。

## 10. 保存再開・テスト・ログ

4更新＋保存再開4更新と独立した連続8更新を比較した。モデル、両Optimizer、専用標本RNG、Torch/NumPy/Python RNG、Archive、行動と実測値が一致した。CSVはStep 1～8が各一回で欠損・重複なし。再開で探索日程を延長しないよう、連続対照でも同じ`--schedule-steps 4`を使用した。

`plan_tests`6件＋旧Route10回帰10件、計16件合格。Plan相殺、違法依存、ランダム合成、階層更新、Overlay最近傍、セル内集合、原子行動実現の一致を検査した。旧Route10/11ソースと基準Checkpointの37保護対象は前後のSHA-256が全件一致した。Nativeの契約・ソース/重みハッシュも各worker起動ログに保存している。

`route12_warm_fast`、`continuous8`に`training.csv`、`episodes.csv`、txt/JSONL、`total_loss.png`、`epi_loss.png`、`step_loss.png`、initial/latest/episode Checkpointを保存した。日付別`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`にも参照を作る。図は再生成可能で、signed PG損失を人為的に正値・単調減少へ変更していない。

再開比較の詳細は`resume_updates_final.json`、旧新等価性は`planner_nine_compact`、学習後評価は`eval_ratio001`・`eval_ratio01`、速度は各warm runと`route10_timing`に保存した。

## 11. 次の優先順位と採否

1. 更新0の等価モデルを基準として維持する。今回の学習後モデルを標準へ昇格させない。
2. 初段観測ヘッドと他の編集ヘッドの勾配尺度を分離して調べる。モジュール別clip・独立した信頼領域を同Actual予算で比較し、Root等の有効な勾配が観測ヘッドに圧倒される問題を検証する。行動確率と実効操作の対応を維持する。
3. 基本Planと後続Mergeの貢献を、同じ訓練状態で固定重み対照と比較する。今回の小標本で効果が不明な新しい大規模操作を追加するより、既存能力の保持と二軸の協調を優先する。
4. 初段のRootプレビュー用SparseStateを疎なOverlay入力に置換する。SOPA/SRは非局所なので、受容野や大域top-kを無視して近似差分化しない。厳密な同一Native入力の共有を先に進める。
5. 訓練系列と別の校正系列で非劣化を確認してから、固定/開発および全9系列の評価へ進む。未知系列での向上を確認するまでは−5%への到達性を断定しない。

**採否：等価継承・Plan合成の試験経路は保存するが、性能改善モデルとしては不採用。** 旧性能を失った以前のRoute12とは異なり、今回は旧性能へ戻れる更新0がある。一方、共同学習による安定した性能向上と、全中間配列の排除は残る技術的障害である。

## 12. 変更ファイルと起動方法

主要変更は`plan.py`、`planning_input.py`、`first_planner.py`、`projected.py`、`projected_pool.py`、`integrated_policy.py`、`integrated_training.py`、`integrated_run.py`。診断に`integrated_reference.py`、`sr_count_probe.py`、`bench_route10.py`、`plan_tests.py`を追加した。`run.py`へ明示的な`--integrated-plan`分岐を追加した。旧第2段単独版は無指定経路として保護している。

実行例と既定値は[Route12 README](../experiments/route12/README.md)に記載した。新規開始・4＋4再開・評価・図再生成・loot幅3の推論exportを実行した。推論出力には`occupancy.bin`、`geometry.side.bin`、`decoded.ply`、`result.json`を保存した。統合版を起動するには必ず`python train.py --test_route 12 --integrated-plan`を使用する。フラグなしの旧試験版と混同しないこと。
