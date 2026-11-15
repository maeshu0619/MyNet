# 訓練時約−5%とD1 BD-rate +3.94%の差の実測分析

2026-11-15。対象モデルは `20261104/174041/candidate_loss_joint.pth`。
対象評価は `/data/maejima/log/20261115/MyNetwork_test_BDrate/SparsePCGC/074021_1a71ecaa/`。

**訓練と同じAE=0 / SR=2では、推論も平均−4.970181%の符号量削減を達成している。
一方、6設定全体では削減が一様でなく、復号後PSNRも低下するため、BD-rateは+3.939761%になる。
PSNR差を1 dB以内なら同値と扱う規則は採用しない。BD-rate約−5%の目標は未達。**

## 1. 訓練ログとの対応

訓練ログ: `/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041.txt`。
CSV: 同directoryの `174041_checkpoint_metrics_epi.csv`。

| 終盤Episode 338の項目 | 値 |
|---|---:|
| fresh Actual平均 | −5.127672% |
| fixed validation Actual | −5.084859% |
| `compression_loss_L_com` | −15.370074 |
| validation Geometry（圧縮前） | 0.008483117 |
| Add / Prune / Adjust率 | 0.229628 / 0.381234 / 0.148657% |
| checkpoint eligible | False |

ログのSparsePCGC Teacher条件はdense lossy、AE=0、SR=2、m=8、voxel_size=1、
pos_quantscale=1、skip_decode=True。`Compression Teacher`、`SparsePCGC Teacher`行で確認した。
fixed validationの5件はlongdress 1151～1155。今回のBD評価は4系列の別フレームである。

ログには `autonomous_reference_not_provided`、`fixed_rd_checkpoint_ineligible`、
`geom_ok=False`、`safety_ok=False`が残る。CSV終盤の`fixed_validation_geom_reference`は0。
`best_loss_joint.pth`は存在せず、今回使ったのは候補checkpointであり、BD-rate最良checkpointではない。
ただし、これを「現在の約−5%再現不能」の証拠とはしない。同一RD設定の実測は以下の通り近い。

## 2. 各RD設定の実測：4フレーム平均

符号量差は `100*(MINE_bits/Baseline_bits-1)`。
PSNR差は元GTを基準とした **最終復号MINE − 最終復号Baseline**。

| AE | SR | 同設定での符号量差 | D1 PSNR差 |
|---:|---:|---:|---:|
| 1 | 0 | +2.522611% | −0.231825 dB |
| 0 | 1 | +3.139159% | −0.182600 dB |
| 1 | 1 | −2.096194% | −0.299700 dB |
| **0** | **2** | **−4.970181%** | **−0.472975 dB** |
| 1 | 2 | −0.596312% | −0.011650 dB |
| 0 | 3 | −0.031905% | +0.002475 dB |

したがって「推論でも−5%程度の行動は選択できているか」には、**訓練と同じ設定なら、ほぼYes**。
しかし「全RD範囲で同等品質の−5%を達成しているか」はNo。

最終D1 BD-rateはlongdress +4.716540%、loot +3.992518%、
redandblack +3.457517%、soldier +3.592468%、平均+3.939761%。
これは1設定だけの符号量差を単純平均した値でも、訓練lossの再表示でもない。

## 3. 約0.2%の操作でもPSNRを同値にできない理由

今回の推論での平均操作率はAdd約0.164%、Prune約0.247%、Adjust約0.114%。
ユーザーの予想通り微小操作であり、大量編集になったことが主因ではない。
ただし終盤訓練のPruneは約0.38%で、3操作とも厳密に0.2%というわけではない。

既存MINE PLYを実MPEG pc_errorへ渡し、圧縮前の品質を追加測定した。

| フレーム | GT→圧縮前MINE D1 PSNR | 同D1 MSE | SR=2のBaseline→MINE復号後MSE |
|---|---:|---:|---:|
| longdress1201 | 89.4172 dB | 0.00359046 | 0.292323 → 0.332126 |
| loot1150 | 89.3334 dB | 0.00366042 | 0.329166 → 0.362694 |
| redandblack1600 | 89.3889 dB | 0.00361392 | 0.358282 → 0.400746 |
| soldier0686 | 89.3774 dB | 0.00362357 | 0.338646 → 0.373861 |

GT自身とのD1は誤差0でPSNRは∞となるため、「GTとMINEのPSNR差が1未満」とは比較できない。
有限値で比較する対象は、同じ元GTに対するBaseline復号とMINE復号のPSNRである。

同じpeakでのPSNR差とMSE比の関係は

\[
\frac{D_{\rm MINE}}{D_{\rm Baseline}}
=10^{-\Delta Q/10}.
\]

0.5 dB低下はMSE約12.2%増加に相当する。SR=2の実測もMSE約10～14%増加である。
復号後MSEの増分は、圧縮前編集MSEの約9.16～11.75倍だった。
これらは異なる点群に対するMSEの差の比較であり、誤差の加法性や厳密な因果倍率を主張するものではない。
**圧縮前の微小誤差だけでは、学習型codecの復号後品質を保証できない**ことを示す。

ソース上も、訓練Geometryは `train.py:1165` の
`loss.get_geometry_loss(gen_pts=gen_xyz, gt_pts=input_xyz)`で、復号点群を比較していない。
一方、BD評価は `utils/bdrate/learned_worker.py:154`で実streamをdecodeし、
同158行でdecoded low-resolutionからupscaleした点群を、元GTと比較する。
Codecの`test/coder.py:373`のupscaleにはAE/SRの学習型upsamplerと送信点数を使う。
小さい入力変更が復号配置・選択順位へ与える影響を、raw Chamferだけで評価する設計ではない。

## 4. BD-rateの数値分解

BD-rateの定義は共通PSNR区間I上で

\[
\Delta=\frac1{|I|}\int_I[\log_{10}R_M(Q)-\log_{10}R_B(Q)]\,dQ,
\quad BD=(10^\Delta-1)100.
\]

`utils/bdrate/curves.py:90`の実装に対応する。
標準的なRD曲線比較であり、PSNRを±1 dBで同値化する手続きではない。
[FAU-LMSのBD実装と原文献一覧](https://github.com/FAU-LMS/bjontegaard)も参照。

測定MINE符号量をBaseline PSNRの位置へ仮に置いた中間曲線を作り、
同じI上で対数差を分解した。これは**仮想の数値分解であり、達成可能なCodecを測定したものではない**。

| フレーム | 実BD | PSNR低下を仮に0としたrate-only BD | quality shift成分 |
|---|---:|---:|---:|
| longdress | +4.716540% | −0.982218% | +5.755287% |
| loot | +3.992518% | −0.451511% | +4.464185% |
| redandblack | +3.457517% | −1.291361% | +4.811005% |
| soldier | +3.592468% | −0.797885% | +4.425664% |

対数差は厳密に加算でき、百分率は乗算で合成する。百分率列を単純加算しない。
rate-onlyの4件平均は−0.880744%。**PSNR低下だけを取り除いても、現在の符号量パターンでは−5%にならない。**

## 5. AE情報・overheadの確認

longdressのAE=1/SR=1では、基本occupancy streamが39,976→38,048 bitsと減る一方、
AE bytes等を含むside streamは20,576→21,192 bitsと増え、総削減は−2.166733%になった。
SOPA側だけの改善を、AEを含む総符号量の改善と同一視できない。

AE=0/SR=2では基本stream 39,976→38,048 bits、sideは双方584 bitsで、
基本streamだけなら約−4.82%、総streamでは−4.75%。
この固定metadataの希釈効果は約0.07 percentage pointsであり、BD差約9 pointsの主原因ではない。
元の評価器はside streamを課金している。都合よく課金を外す修正は行わない。

## 6. 独立した設定整合実験

訓練時のNative観測SR=2を全RDへ使う代わりに、AE=0のSR=1/3へ観測を合わせた。
Network重みと操作数は固定。native_bit_depth=10に対しm=10−SRを使い、設定整合検査を守った。
新MINEを実圧縮・復号し、元GTとのD1を再測定した。対象はlongdress1201のみ。

| RD設定 | 従来C | 整合後C | 従来ΔPSNR | 整合後ΔPSNR |
|---|---:|---:|---:|---:|
| AE=0/SR=1 | +3.139416% | −4.583308% | −0.1811 dB | −0.2874 dB |
| AE=0/SR=3 | −0.168824% | −2.419809% | +0.0004 dB | −0.9605 dB |

**観測RDの整合は符号量改善に有効だったが、復号品質を含めると十分ではない。**
6つの実測点のうちSR=1だけを差し替えた事後的曲線はBD +3.673443%、
SR=1/3の両方なら+3.856941%。どちらも−5%へ届かない。
これは1フレームの事後的診断であり、独立した汎化確認済みの新推論方式ではない。
悪化を避ける根拠が不足しているため、通常評価の推論経路へは導入していない。
AE=1の実確率を取得したと偽ってSRの観測で代用することもしていない。

追加の有限oracle診断では、各RDで測定済みMINEまたはno-opを選ぶ64組合せ、
longdressのみ新試行も含む144組合せを比較した。全組合せで積分区間を元の実BD区間へ固定した。
最良はlongdress −0.011395%、loot −0.004111%、redandblack −0.426756%、soldier −0.063531%。
主にno-opを選ぶ結果だった。これは**調べた有限plan集合だけ**についてのoracleであり、
全Voxel候補空間の限界・不可能性の証明ではない。no-opへ強制する修正は採用しない。

## 7. 今回のコード変更

- `utils/bdrate/rd_diagnostics.py`: 同設定のbits差、PSNR差、MSE比、stream内訳、共通区間での仮想分解。
- `utils/bdrate/report.py`: 今後のExcelへ`Rate changes`と`RD gap analysis`を追加。BD本体は変更していない。
- `experiments/analyze_bdrate_training_gap.py`: 既存RDログと訓練CSVの再解析、圧縮前品質の実測、独立Excel出力。
- `experiments/bdrate_context_conditioning_probe.py`: 既存モデルを固定したSR条件整合の独立実験。
- `tests/test_bdrate_diagnostics.py`: 0.5 dB差を残す検証、−5%がBDに一致する条件、分解の検証等。

Nativeの`diagnostics`というbare importと衝突しないよう、追加moduleは`rd_diagnostics.py`とした。
実験pilot v1はSR/m整合検査、v2はこのimport衝突で停止した。修正後v3の2試行のみを結果に数えた。
元の訓練コード、Network、args、codec source、checkpoint、既存結果は変更していない。

分析Excel:
`/data/maejima/log/independent_experiments/20261115_bdrate_training_gap_final/results.xlsx`

数値JSONは同directoryの`gap_details.json`。
有限oracleは`finite_measured_plan_oracle.json`。
Native整合の実stream・復号・pc_errorは`20261115_bdrate_context_probe_v3/`に保存した。

## 8. 約−5% BD-rateを目指す次の修正

最優先は**Actual教師を単一RDの符号量＋圧縮前Geometryから、複数RDの符号量＋復号後品質へ拡張すること**。
現在の `compute_joint_voxel_policy_loss` は圧縮値・Geometry値を受け取れるが、
`train.py`から渡すGeometryは圧縮前で、主たる圧縮設定もAE=0/SR=2である。
raw幾何係数だけを大きくしても、この目的の不一致は解消すると保証できない。

具体案:

1. Baselineの6 RD曲線と最終復号D1/D2をGTごとにcacheし、学習時にRD設定を均等にsampleする。
2. 方策へAE/SR/voxel設定を条件入力する。SOPAだけでなくAE bytesを含む総bitsをActual教師にする。
3. MINEも実decodeし、元GTに対するD1/D2からActual方策の報酬を作る。raw形状誤差は別の安全制約とする。
4. 独立validationの真のBD-rateと復号品質でcheckpointを選び、既存の`candidate`と区別する。

局所的な訓練costの候補は、基準曲線の傾き`s_j`を使う

\[
J_j(a)=\ln\frac{R_j(a)}{R_{B,j}}-s_j[Q_j(a)-Q_{B,j}],
\qquad s_j=\left.\frac{\partial\ln R_B}{\partial Q}\right|_{Q_{B,j}}.
\]

これは同品質での対数rate差の一次近似であり、BD-rateそのものと偽らない。
Actual rewardは非微分なので、既存の共同方策log-likelihoodを用いるscore-function学習へ接続できる。
最終判定には近似でなく、独立データで測った真のBD-rateを使う必要がある。
これらは**次の学習設計案であり、このターンで再学習・性能達成を検証した実装ではない**。

今回確認できたのは原因と上記の有限な独立実験までである。
圧縮損失−5%をBD-rate−5%へ数値変換して表示することや、1 dB以内を同値に丸める変更は行っていない。
