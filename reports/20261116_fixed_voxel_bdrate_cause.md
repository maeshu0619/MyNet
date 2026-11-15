# 固定AE/SRでBD-rateが+0.1085537819%となった原因

2026-11-16。対象は
`/data/maejima/log/20261116/MyNetwork_test_BDrate/SparsePCGC/000928_abfbc8e3/`。
訓練・評価コード、設定、checkpoint、既存ログは変更せず、保存済み測定と独立Nativeトレースを解析した。
追加したのは`experiments/`の2つの解析script、新しい実験出力、本報告書のみ。

## 結論

**AE=0/SR=2の固定は正しく反映されている。voxel_size=1での符号量削減は約−5%を保っているが、
他の5 RD点では微小編集の効果が量子化・SR downscaleでほぼ失われ、符号量差が0%に近づいている。
voxel_size=1の復号後PSNR低下もあるため、同品質でのRD曲線平均では約0%になった。**

モデルや推論結果が入れ替わったことを示す証拠はない。
4フレームともMINE PLYは2026-11-15の評価出力とSHA256が一致する。
今回のlongdressのBD-rate +0.257436%も、前回の固定AE/SR単一フレーム確認と一致する。

## 1. 評価条件と完了状態

- モデル: `20261104/174041/candidate_loss_joint.pth`。
- checkpoint SHA256: `b9566f4bf8e60f13c77f3690d08b5357c440378d72629dc838081d203c17671d`。
- 全6点でAE=0、SR=2。voxel_sizeは1 / 1.25 / 1.5 / 2 / 3 / 4。
- MINEはvoxel_size=1の学習時入力系で1回生成し、同じMINEを全RD点へ共通使用。
- MINE推論4件、Actual encode/decode 48件、元GTとのPSNR測定48件、すべて成功。
- source・checkpoint不変検査は全てTrue。D2は未測定。今回の集計はD1のみ。

## 2. RD点別の実測平均

符号量差は`100*(MINE_bits/Baseline_bits-1)`。
PSNR差は同じ元GTに対する`MINE復号 − Baseline復号`。

| voxel_size | 符号量変化 | D1 PSNR差 | Native符号器入力の占有Voxel集合差（平均） |
|---:|---:|---:|---:|
| 1.00 | **−4.970181%** | **−0.472975 dB** | 1,477.75 |
| 1.25 | +0.045040% | −0.009700 dB | 53.50 |
| 1.50 | −0.139073% | −0.038350 dB | 95.25 |
| 2.00 | +0.014237% | −0.000150 dB | 0.75 |
| 3.00 | +0.023234% | −0.003975 dB | 0.50 |
| 4.00 | 0.000000% | +0.001225 dB | **0.00** |

集合差は追加・消失した占有座標の対称差の個数であり、点数純増減ではない。
また、全stageのclassifier候補数や符号bit数と同一視しない。

個別BD-rate:

| フレーム | D1 BD-rate |
|---|---:|
| longdress1201 | +0.257436% |
| loot1150 | +0.172078% |
| redandblack1600 | −0.025692% |
| soldier0686 | +0.030392% |
| 4件平均 | **+0.108554%** |

## 3. Native処理で何が消えたか

ソースで確認した処理は次の通り。

1. `SparsePCGC/data_utils/data_loader.py:17`:
   `load_sparse_tensor`が`quantize_precision(...precision=voxel_size, quant_mode='round')`を呼び、unique化する。
2. `SparsePCGC/data_utils/quantize.py:19`:
   実際の量子化は`np.round(points / precision)`。
3. `SparsePCGC/test/coder.py:29`:
   `BasicCoder.load_data`がposQuantscale=1の入力を作る。今回、負座標のorigin shiftはなかった。
4. 同`coder.py:354`付近の`LossyCoderDense.downscale`:
   SR=2回のpoolingと座標floor-divide 2を行う。
5. `utils/bdrate/learned_worker.py:136`:
   downscaleした`x_low`を`basic.encode`へ渡す。

今回の非負整数入力・AE=0/SR=2では、符号器入力の占有座標集合は

\[
U_v(X)=\operatorname{unique}(\operatorname{round}(X/v)),\qquad
C_v(X)=\operatorname{unique}\left(\left\lfloor U_v(X)/4\right\rfloor\right)
\]

に対応する。これは式だけで推測せず、**Nativeの実際のload_dataとdownscaleを全24ペアで実行**し、
得られた座標集合と上式の一致を検証した。
さらにstage点数リストが、既存の実streamの`geometry.side.bin`に送信済みの値と一致することも確認した。
Nativeの再学習・再encode・推論更新は行っていない。

longdressの例:

| voxel_size | Codec量子化直後の集合差 | SR=2後の符号器入力集合差 |
|---:|---:|---:|
| 1.00 | 5,149 | 1,358 |
| 1.25 | 2,686 | 51 |
| 1.50 | 1,658 | 91 |
| 2.00 | 122 | 1 |
| 3.00 | 234 | 2 |
| 4.00 | 8 | **0** |

voxel_size=4では、符号化する低解像度占有集合は全4フレームでGTとMINEが完全一致した。
voxel_size=3では4件中3件、2では4件中1件が完全一致し、残りも最大2voxelの差に留まった。
単に「微小編集は量子化で消えるはず」と仮定した結果ではない。

今回の方策は、voxel_size=1かつSR=2、すなわち元座標系で概ね4voxelの親セル構造に対して学習した。
voxel_sizeを増やすとCodec側の同じSR=2でも対象セルの物理スケールは変わる。
同じWhere/Amountの編集が、より粗いセルの内部で相殺・重複吸収される。
そのため **AE/SRを固定しても、voxel_sizeが異なれば符号化対象の配置は訓練時と異なる**。

## 4. 符号器入力が同じでも復号点数とPSNRが少し違う理由

SparsePCGCはstage点数リストを送信し、decoderのupsamplerへ渡す。
占有集合が同じ場合でも、この点数が異なれば再構成点数や選択位置が変わり得る。
uint64固定長で送る点数の値が変わっても、side streamの長さは同じである。

例: longdressのvoxel_size=4では、符号器入力は双方3,658 voxelで集合も同一。
stage点数はBaseline `[58696,14782]`、MINE `[58690,14782]`。
総bitsは双方6,008で、PSNRは55.3842→55.3845 dBだった。

stream SHA256が異なることだけを占有集合変化の証拠にはしていない。
本解析ではNative入力の座標集合と送信済みstage点数を直接確認した。

## 5. voxel_size=1の−5%だけではBD-rateが−5%にならない

高品質端の1点だけに符号量削減が集中し、他の5点はほぼ0%なので、曲線全体へ一様な約−5%削減は生じていない。
さらに高品質端ではD1 PSNRが0.42～0.55 dB低下している。

longdressでは、同じvoxel_size=1の40560→38632 bitsは−4.753452%だが、
PSNRは70.3101→69.7557 dBへ下がった。
Baseline曲線を69.7557 dBでAkima補間して同品質で比較すると、MINEのrate差は**+0.586316%**となる。
これはBaselineを新たにencodeした点ではなく、BDと同じ補間による比較である。
他3件も同品質の高品質端では約−0.53 / −0.59 / −0.32%であり、約−5%ではない。

同じ共通PSNR区間での既存の数値分解では、PSNR低下を仮に0にしたrate-only曲線のBD平均は−0.275154%。
quality shift成分の平均は+0.384757%。各フレームで対数差が加算され、百分率は乗算で合成される。
これは達成可能な別Codecの実測ではなく、今回のRD曲線の代数的な原因分解である。

## 6. 補間・集計の確認

- Akimaの4件平均: +0.108553782%。
- 同じ48測定をPCHIPで積分した4件平均: 約+0.107988%。
- 共通PSNR区間のみを積分し、外挿や1 dBの同値化を行っていない。
- 4系列はすべて6つの有限なRD点を持ち、正しいGT点数でbppを求めている。
- Dataset平均は各フレームのBD-rateの算術平均で再現できた。
- 全4件に曲線交差があり、改善・悪化が平均されるというwarningが記録されている。

したがって、今回の約0%を約−5%との差として説明する主因は補間方式ではない。
ただし4フレーム・6点の小さな値であり、0.1%程度の差の安定性を論文で主張するには、
より多くのフレーム・密なRD点・再現性確認が必要である。

## 7. 次に優先する設計

既定評価でMINEを1回生成して全voxel_sizeへ共通使用することは、固定前処理器のRD性能を測る手順として整合する。
一方、今回のモデルはvoxel_size=1の圧縮と圧縮前の幾何誤差を中心に学習したため、
別の量子化条件で編集効果と復号品質が保たれるという保証はない。

改善へ向けた優先事項:

1. **voxel_sizeを含むRD条件を方策へ与え、各条件で符号器に残るWhere/Amountを学習する。**
   Codec量子化grid上で提案する方法も独立実験の候補。ただし操作率の分母、物理的な移動量、量子化段階を明記する。
2. **元GTと最終復号点群のD1/D2をActual方策の報酬へ入れる。**
   圧縮前Chamferだけでは、今回の高品質端の復号誤差増加を抑えられなかった。
3. 独立した複数RD・複数フレームのBD-rateでcheckpointを選ぶ。

本ターンは原因調査であり、この新設計を本訓練へ組み込んだり、BD-rate約−5%を達成したと報告したりしていない。
積分区間を都合よく狭めたり、低改善点を除外したりして結果を合わせる変更も行っていない。

## 成果物・再現

- Native worker: `experiments/voxel_codec_boundary_worker.py`。
- 集計script: `experiments/summarize_voxel_rd_audit.py`。
- Nativeトレース: `/data/maejima/log/independent_experiments/20261116_fixed_voxel_audit_f1kid4tp/native_trace.json`。
- 分析Excel/JSON/図: 同directoryの`analysis/results.xlsx`、`analysis/analysis.json`、`analysis/voxel_size_effect.png`。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/maejima/miniconda3/envs/myOA/bin/python -B experiments/summarize_voxel_rd_audit.py \
  --run /data/maejima/log/20261116/MyNetwork_test_BDrate/SparsePCGC/000928_abfbc8e3 \
  --trace /data/maejima/log/independent_experiments/20261116_fixed_voxel_audit_f1kid4tp/native_trace.json \
  --previous-run /data/maejima/log/20261115/MyNetwork_test_BDrate/SparsePCGC/074021_1a71ecaa \
  --output 新しい出力先
```

既存出力先は上書きしない。
