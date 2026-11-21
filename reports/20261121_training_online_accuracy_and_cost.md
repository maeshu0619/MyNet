# 最新訓練の圧縮損失・Surrogate精度・計算コストの再調査

2026-11-21。対象：SparsePCGCの `--test_route True`。開始HEADは `ac02bc82fe1f02fa5b00696f85ccc76e33e8f20b`。前回からの未コミット変更を保持し、今回開始時の全PythonとGit差分を独立実験先へ保存した。

## 結論と確認範囲

**最新の実行中訓練は、ディスク上の最新設計とは異なる旧True経路だった。Surrogateは学習されているが、大きな悪化行動の過小予測が残る。計算コストは実符号化・復号・品質測定と、採用しない補助Studentの出力保持の両方が原因だった。**

今回、True専用で予測学習・ログ・冗長計算・GPU admissionの既定を修正した。6条件の短期訓練と、別の統制3 Step比較を実行した。ただし、圧縮性能の長期改善、Surrogateの完全一致、BD-rate −5%は確認していない。

実験先 `E`：

```text
/data/maejima/log/independent_experiments/20261121_online_diagnosis_8bqtcnfb
```

既存checkpoint・ログは上書きせず、codecソースも変更していない。ユーザーの訓練PID 2778658へ停止・再開・モデル更新操作は行っていない。ただし、独立検証を一時的に並行起動したGPU競合によって、既存のauto CPU fallbackを誘発した。これは本作業の影響であり、影響なしとは報告しない。該当する自分の並行試験を中断し、その後のGPU試験を直列化した。

## 1. 最新ログが実際に示していたもの

調査対象：`/data/maejima/log/20261121/MyNetwork_train/SparsePCGC/015611.txt`。2,215 Stepまで読み取った時点のbyte snapshotをSHAで識別し、`E/log_audit/` へ集計した。訓練はその後も進行しており、以下はこのsnapshotの数値である。

このrunは01:56開始。ログには5出力の成分Q、v=1のみ、RD目的の記録なし、旧Amount/Where探索、旧shadow Studentが記録される。前回の `rate_aux`、Amount予算共有Actor、6サイズcurriculumはこの起動済みrunへ反映されていない。Pythonファイルを書き換えても、読み込み済みmoduleは自動的に入れ替わらない。

| 指標 | 最初の100 Step | 直近300 Step |
|---|---:|---:|
| 平均Actual C [%] | +12.183862 | +4.615360 |
| 負のCを得たStep | 24 | 182 |
| C≤−5%のStep | 2 | 13 |
| 最良C [%] | −8.747515 | −6.656725 |
| 編集Geometry | 0.034258506 | 0.016726460 |
| Add / Prune / Adjust [%] | 0.6991 / 1.1328 / 0.6662 | 0.2965 / 0.7973 / 0.2386 |
| no-op | 0 | 0 |

良い行動を一切発見できていない状態ではない。一方、探索の大きな悪化例が平均を押し上げている。旧runは条件あたり約350更新で、broad期間1200更新の途中。`exploration=1`、Native std約4、Amount temperature約1.85、uniform混合約0.236が残っていた。探索中平均だけを「収束値」と解釈できない。

ただし探索なしの固定Validationも、最後の記録では6条件平均約−1.389%であり、−5%へ学習できた証拠にはならない。

| AE / SR | 直近600 Step内の条件別平均C [%] | 最良C [%] | 最後のgreedy Validation C [%] |
|---|---:|---:|---:|
| 1 / 0 | +3.646238 | −2.484927 | −0.708466 |
| 0 / 1 | +5.006744 | −8.675539 | −1.590025 |
| 1 / 1 | +2.498161 | −2.972668 | −1.115139 |
| 0 / 2 | +9.085985 | −5.806985 | −2.611576 |
| 1 / 2 | +2.789463 | −2.065026 | −0.855871 |
| 0 / 3 | +3.223955 | −3.553009 | −1.453721 |

AE/SRごとの達成可能性は同じではない。現在の微小操作範囲で全条件−5%が可能かは未証明であり、目標値へ合わせる操作や報酬は追加していない。

### 符号量削減と旧目的が競合している実測

旧Trueの方策costは `3*C + 150*G + 復号D1相対MSE増加率[%]` を含む。直近300 Stepの負C 182件のうち、**126件（69.2%）はこの総costが正**で、復号D1が同条件Baseline以下だったのは**1件**だけだった。`E/teacher_tradeoff.json` に集計した。

したがって「負Cの行動を発見しなかった」だけが原因ではなく、復号MSEの相対増加に対する罰則が符号量削減と強く競合していた。なお方策勾配はbaselineとの差で更新するため、正costの126件を全て棄却したという意味ではない。

現在のrecoveredコードでは既にこの同条件罰則を主目的から外し、C＋編集G＋訓練GTの同品質RD補助へ分離している。だが、起動済みの015611 runは旧目的のままである。この違いを無視して現在のソースの収束性能を判定できない。

## 2. SurrogateとActualの乖離

### 更新停止ではない

`ConditionalValueLearning` は毎Step記録され、約2198回のregression updateと非ゼロの実更新を確認した。約−2%の固定値を返すだけの未更新モデルではない。

ログの `StepLoss raw[L_com]` は、圧縮優先lossの重み込み値をrawと表示する経路があった。さらにweighted欄で係数を再度掛けていた。例えばActual −3.956189%に対しraw欄は−11.862、Surrogate欄は−3.5264だった。重み込み値と生の予測率を比較してはいけない。この表示上の問題と、本当の予測誤差を分けた。

同じ単位のActual／予測率を揃えると、直近300 StepはMAE **1.860347ポイント**、bias **−1.303410ポイント**、相関 **0.925832**。相関は高いが、大きな正の悪化を過小予測する。条件別rolling MAEは約0.7〜5ポイント。成分のSmooth L1回帰だけでは総符号量誤差へ直接教師が入らず、大きなtailの影響も弱い。

### 独立回帰比較

既存の `20_surrogate.pth` を読み取り、保存Replayの実Actual教師だけを使用した。重複教師をframe/condition/stepで除き、frameのSHAで訓練／検証を分離。新規に同じ初期重みのモデルを作り、同じ48標本batch順、Adam 3e−4、2 seedで比較した。Actual encodeや評価データの利用は0。これは訓練Replay内のframe分離検証であり、独立test／BD-rateではない。

総rateのMSEをそのまま共有trunkへ加える案は、rate MAEを下げても品質予測やwrapper成分が悪化した。そのままは採用しない。

採用した最小拡張は以下。

- 元の成分回帰とstate value回帰を維持。
- 総rateの追加教師は、共有hiddenをdetachしてstream出力Headだけへ伝える。
- 同じ条件のMYSP wrapperは固定長なので、wrapper差分は0とする。Actual教師がこの物理条件を外れれば例外にする。
- AE=0のSLNE差分0のmaskも維持。
- 追加総rate MSEの係数は0.02。Actual方策のloss倍率を増やす変更ではない。

| 1800回の固定Replay更新：2 seed平均 | 元の成分回帰 | 追加総rate教師＋固定wrapper |
|---|---:|---:|
| 総rate MAE [ポイント] | 2.789433 | 2.444917 |
| 総rate RMSE [ポイント] | 9.397832 | 8.272199 |
| 総rate相関 | 0.922565 | 0.940305 |

MAEは約12.4%低下。ただしSLNE単独の誤差や品質予測には小さな悪化が残る。D2なしの旧Replayでの比較であり、新しい6出力モデルのD2精度やオンラインActual性能の改善まで実証したものではない。600回の比較では改善は約4%で、更新回数にも依存した。

追加総rate回帰の定義：

\[
L_Q=L_{parts}+L_V+0.02\,\operatorname{MSE}
\left(\sum_{j=1}^{3}\widetilde Q_j,\;100(B_M/B_0-1)\right),
\quad \widetilde Q=W_{rate}\operatorname{stopgrad}(h)+b_{rate}.
\]

ここでhは元の共有trunk、各partの教師は同じBaseline総bitsで正規化する。新しい別trunkは追加していない。Qによる行動の強制選択や、hard編集への偽のpathwise勾配も追加していない。CVは既定無効のまま。

`--conditional_value_rate_fit components` で元の回帰へ戻せる。checkpointのこの設定を推論時に復元し、古いcheckpointではcomponentsを明示する。

## 3. GPUと時間の原因・修正

### 実測した内訳

調査開始時のA6000にはユーザーのmain process約14,878 MiB、teacher約2,720 MiBがあり、他利用者のGPU訓練processは表示されなかった。したがって、最初から「他人のGPU利用だけが原因」とは説明しない。

既存memory CSVでは、Step後のPyTorch allocatedは約330 MiBでも、reservedは約10〜11 GiB、peak allocatedは約12.6 GiB。nvidia-smiの大きな値を、そのまま学習パラメータの大きさやメモリリークとは扱わない。毎Step empty_cacheして再確保コストを増やす変更はしていない。

独立した同条件3 Stepを計測すると、warm GT時でもMINEの実符号化・復号・D2測定に約15〜17秒が必要だった。旧runのD1のみのActual約2〜3秒と、新しいD1/D2 roundtripのコストは同じではない。

MPEGツールだけの同一復号点群比較：

| 点群条件 | 1 thread | 2 threads | 4 threads | 記録されるD1/D2 |
|---|---:|---:|---:|---|
| v1 AE1 SR0 | 14.786秒 | 12.190秒 | 11.285秒 | 完全一致 |
| v1.25 AE0 SR1 | 12.568秒 | 10.623秒 | 9.735秒 | 完全一致 |

Trueのteacherに限り既定4 threadsへ変更した。codecモデル、entropy coding、bitstream、metricの定義は変更していない。一致はnative toolが出力する精度の測定値であり、内部浮動小数点和のbit完全一致を主張しない。

### 採用した計算削減

1. **使われないshadow Studentを既定で止める。** 新TrueのActorはStudentの別Planを実行しない。shadow入力も既定でdetachされ、専用optimizerによる別の蒸留だった。保持されるStudent出力が約1.3 GiB、Actor前のlive Tensorが約3.0 GiBになることをhookで確認した。新しいrecovered Trueではこの補助処理を既定無効にする。`--single_plan_shadow_distillation True` で比較でき、upstream学習を明示した場合も維持する。Student本体とFalseの蒸留は削除しない。
2. **Adjust方向は候補のsourceを先にgatherする。** 方向ごとの中心化・RMS・tanhは点ごとに独立なので、全点26方向の中間Tensorを何枚も作る必要がない。同じ方向計算を候補に関係する点だけへ適用する。
3. **対入力Q特徴の不要graphを保持しない。** 学習側はdetachした回帰特徴とActual log-probを使うため、hard編集後の点群要約のgraphを持ち続けない。
4. **同じQ forwardの重複を一つ削除。** Trueのforwardとforward_rawが同じ総rateを返すため、同じ出力を再利用する。
5. **compactでも時間内訳を残す。** 既に計測済みの値を `ConditionalStepTiming` に記録する。生のSurrogate予測率・Actual・誤差もStep JSONへ明示した。

Head chunkを131072→32768へ下げる試験、shadow local activation checkpointも比較したが、GPU peakの十分な改善がなかったため既定には採用しない。checkpoint試作は最終コードから除いた。

shadowを止めると、それまで補助Studentが消費していた乱数もなくなる。**同じseedでもTrueの探索履歴は変わる**。主Actorの分布や報酬へ特定の操作を強制した変更ではないが、これを「同一seedの数値完全維持」とは報告しない。

### 数値維持の統制試験

shadowと回帰方式を元の条件に揃えた3 Stepでは、変更前snapshot対最適化後で、MINE bits・実行操作数・編集Geometry・復号D1/D2が全3 Step一致した。主model／optimizerにはCUDA演算による微小差が残る。

Falseは変更前／変更後を各3 Step訓練し、Codec入力のSHA・fingerprint・bits、対象StepLoss／Geometry／Bits／Opsログが一致した。全Tensorの最大絶対差は **2.74139e−5**。勾配・更新のbit完全一致とは扱わない。

## 4. GPU admissionと実行中runへの影響

元コードのautoは、空きが4096 MiBを一瞬下回るだけでCPUへ恒久的に切り替える。切替後にGPUが空いても自動復帰しない。

今回の並行検証時、ユーザーrunに次が記録された。

```text
SparsePCGCAutoCPUFallback: reason=encode, free_mb=3843.9,
required_mb=4096, requested_device=auto, selected_device=cpu
```

その後のActual時間約72.75秒を確認した。自分の試験の競合がこの切替を誘発したため、並行試験は中断し、成功した直列試験と混ぜない。中断試験 `profile_before_warm/`、`profile_chunk32/` は速度比較から除外する。

今後のTrueでは `sparsepcgc_auto_cpu_fallback=False` を既定とし、元の空き容量閾値を維持してGPU回復を待つ。Falseの既定は変更しない。明示的なCPU fallback指定は利用できる。無制限の資源や1秒Stepを保証する変更ではなく、既存待機timeoutも残る。

**読み込み済みの現在のプロセスはこの変更ではGPUへ戻らない。** 既存processへhot patchや強制再起動は行っていない。再起動・resumeの際は元checkpointの旧True構成と、新しいrecovered構成の互換性を確認する必要がある。

また開始時にroot filesystemの空きが約20 MiBしかなかった。これは実際の環境上の問題である。今回の新しい実験成果物・cacheは空き約5 TiBの `/data` へ置き、既存ファイルを削除して空きを作る操作はしていない。

## 5. 学習性能について残る問題

- 起動済みの旧Trueは約22 Episodeで、条件別broad探索の途中。圧縮平均の改善はあるが、greedy Validationは−5%へ到達していない。
- 元の3条件で同じdrawへ揃えた最適化はActual値を維持したが、それ自体が圧縮学習の性能向上を示すものではない。
- 新しいQ回帰は独立Replay試験で総rate誤差を低下させたが、成分別精度の完全改善・オンライン学習・BD-rate改善は未確認。
- 全条件で同じ−5%が物理的に可能か、現時点で証明していない。
- 今回は新たなBD-rate完走を行っていない。前回の短期BD結果を、今回の新モデルの成績として再利用しない。
- キャッシュcold時はGTにも実符号化・復号が必要。warmのMINE 1 Plan評価とcoldのGT＋MINEを分けて時間を扱う。

## 6. 実行・比較設定と変更ファイル

新しいTrue：

```bash
python train.py --test_route True
```

回帰のみ元の方式へ：

```bash
python train.py --test_route True --conditional_value_rate_fit components
```

補助Studentも保持する比較：

```bash
python train.py --test_route True --single_plan_shadow_distillation True
```

| ファイル | 今回の責務 |
|---|---|
| `models/modules/conditional_plan_value.py` | 総rate教師をstream Headへ接続、固定wrapper、共有trunk維持 |
| `models/network.py`, `models/utils/loss/loss.py` | Trueモデルへ回帰方式を設定 |
| `models/modules/voxel_edit_controller.py` | 対入力特徴detach、候補sourceに限定したAdjust方向計算 |
| `models/utils/loss/surrogate.py` | 重複予測削除、True入力schemaの診断修正 |
| `models/utils/loss/actual_encoder.py`, `conditional_rd_metrics.py` | True品質測定のthread設定 |
| `models/utils/config/args.py` | Trueの回帰・shadow・GPU admission既定と比較指定 |
| `models/utils/training/log_step.py`, `compression_conditions.py`, `train.py` | raw/weightedの区別、Actual対予測、compact時の時間内訳 |
| `utils/bdrate/checkpoint_policy.py` | 回帰構成の復元、旧checkpointの設定保持 |
| `experiments/` の新規・既存検証コード | immutableログ集計、Replay回帰、native metric比較、独立訓練profile |
| `tests/test_conditional_rate_fit.py` | headだけへの補助勾配、固定wrapper、候補gather、旧checkpoint契約 |

保護対象のコードと各実測の詳細はEのGit snapshot、比較JSON、各runのcommand・timings・memory CSVを参照。

## 7. 最終短期訓練と実更新

### 同じPlanへ揃えた速度比較

`profile_before_warm_cuda` と `profile_memory_optimized` は、両方ともGT cacheを同じ元データからコピーし、同じ初期重み・データ順・seed、shadow有効・元回帰方式に揃えた3 Step比較。操作数・bits・編集G・D1/D2が一致した。

| Step | 変更前 [s] | 最適化試験 [s] |
|---|---:|---:|
| 1：worker初期化等を含む | 29.2706 | 26.0927 |
| 2 | 23.2803 | 20.7737 |
| 3 | 22.3321 | 19.7533 |

Step 2〜3平均は22.8062→20.2635秒、当該試験で約11.1%短縮。共有環境での3 Stepであり、全フレームでの保証ではない。checkpoint試作もこの試験時点には含まれていたが、ピーク改善が十分でなかったため最終コードでは除いている。native metric単体の速度・値一致は前述の独立試験で別途確認した。

### 採用設定の6条件

採用既定（head_total、shadow無効、metric 4 threads）で6 Stepを実行した。モデル・optimizerは新規初期化で、起動済みの約2200更新済みモデルをresumeした実験ではない。GTのcacheが揃わず、このrunではGTとMINEの両方を測定した。そのため35秒前後をwarmの1 Plan時間と混ぜない。

| AE / SR、v=1 | C [%] | 編集G | Add / Prune / Adjust |
|---|---:|---:|---:|
| 1 / 0 | +5.774545 | 0.012639533 | 4736 / 3443 / 350 |
| 0 / 1 | +18.477293 | 0.058033273 | 5424 / 23272 / 72 |
| 1 / 1 | +3.571906 | 0.002727107 | 1155 / 481 / 0 |
| 0 / 2 | +46.796657 | 0.020446813 | 447 / 9090 / 2283 |
| 1 / 2 | +16.740265 | 0.023694307 | 576 / 0 / 8212 |
| 0 / 3 | +27.737632 | 0.043582771 | 546 / 14912 / 8627 |

この初期6標本は全て圧縮悪化。正常な訓練・Actual教師・更新が成立した確認であり、性能改善の成績ではない。少なくともこの結果だけから「圧縮損失の問題を解決した」と結論しない。

最初の3入力におけるピークallocatedは、変更前最大 **9321.776 MiB**、新しい採用設定最大 **7852.208 MiB**（約15.8%減）。入力frameは同じだが、shadowを外したため探索drawとPlanは異なる。6入力全体では最大 **8067.584 MiB**。Codecの別process分を含まない。shadow出力の約1.3 GiB保持が消えたことはmodule hookで直接確認した。

次に採用設定のGT cacheをコピーして同じ初期6標本のうち3標本を再実行した `final_warm3` では、bits・操作数が前回の同じ3標本と一致し、Step時間は **25.3025 / 19.7269 / 19.1849秒**。後半2標本平均は19.4559秒。実Actual／復号／品質測定はなお約13秒で、1秒Stepには達していない。

### パラメータの実更新

6 Stepの保存モデルから、Step 1終了→2終了、…、5終了→6終了の5遷移を測定した。以下は**勾配ではなくΔθのL2／RMS**。全roleで5/5の非ゼロ更新を確認したが、方向がActual性能を改善したという証明ではない。

| Module | 平均Δθ L2 | 平均Δθ RMS |
|---|---:|---:|
| Add Where | 0.00491302 | 3.72766e−5 |
| Prune Where | 0.00344310 | 3.88043e−5 |
| Adjust Where | 0.00375590 | 3.85388e−5 |
| Coarse Amount | 0.000218776 | 3.19525e−6 |
| Add Amount | 1.76381e−5 | 2.33623e−6 |
| Prune Amount | 4.35216e−5 | 5.76458e−6 |
| Adjust Amount | 3.35453e−5 | 4.44318e−6 |
| Joint Actor | 0.00384451 | 3.89648e−5 |
| Feature Adapter | 0.00116965 | 2.41589e−5 |
| Q／Surrogate | 0.0536034 | 0.000227407 |

完全な値・相対更新率は `E/parameter_updates.csv`。Fine Amountは初期normが非常に小さく、相対更新率だけが大きく見えるため、絶対量と併記して解釈する。今回、clip上限や勾配倍率の一律引上げはしていない。

## 8. 再現・保護・残る検証

- 関連テスト **122件合格**。候補gatherの値／勾配、旧Qのforward一致、総rate補助がstream Head以外へ直接流れないこと、AE／wrapperの物理条件、旧checkpointの構成、Replay、False dispatch、既存OOM／host admissionなどを確認。
- 変更・追加Python25ファイルのAST解析と `git diff --check` が成功。測定時のSHAは `E/delivered_source_manifest.json` に保存。その後の最終変更はSurrogateログの特徴名／group区間の明示だけであり、最終SHAは `E/delivered_source_manifest_final.json` に分けて保存した。
- 読み取った既存 `20_surrogate.pth` はSHA不変。既存のcheckpoint、過去ログ、codecソースへ書込みはしていない。
- 実行中runのCPU切替により、以降の速度条件は変わった。CPU／CUDAの全frameのbit完全一致も未検証であり、切替後の時間をコード最適化の対照値に使わない。
- 回帰比較：`experiments/compare_conditional_rate_regression.py`。`--updates 600` または1800、`--modes` で本文の各方式を指定できる。全出力先は新規のみ。
- native metric比較：`experiments/compare_mpeg_metric_threads.py`。保存済みGT／復号点群とcommand JSONを使い、追加encodeは行わない。
- 訓練profile：`experiments/profile_conditional_speed.py`。`--source-root E/before` で変更前コードを別processへ読み込み、`--seed-cache` で元cacheを上書きせずコピーする。GPU比較は直列で実施する。

[集計JSON](/data/maejima/log/independent_experiments/20261121_online_diagnosis_8bqtcnfb/summary.json)、[実パラメータ更新CSV](/data/maejima/log/independent_experiments/20261121_online_diagnosis_8bqtcnfb/parameter_updates.csv)、[False比較](/data/maejima/log/independent_experiments/20261121_online_diagnosis_8bqtcnfb/false_comparison.json)を参照。

残る最重要の検証は、**修正済みTrueを実際に起動した長期学習**における条件別greedy Validationの改善である。新しい回帰を訓練全体で校正し、C・編集G・最終D1/D2・RD補助を分離して評価する必要がある。現在の6 Stepだけで収束やBD-rate改善を断定しない。
