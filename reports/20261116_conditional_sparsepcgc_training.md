# SparsePCGC自律方策の通常ルート化と6条件共有Network

2026-11-16。開始commit: `95a56f88e11b658a2d6ea6e6d3e2a0fd2abb89e4`。
作業開始時の未コミット変更は`args.py`のデータセット選択をUVGから8iへ切り替える差分だった。これは保持した。

本変更は**実行経路・学習信号・評価経路の実装と短時間検証**である。
共有モデルの長時間訓練、汎化、BD-rate −5%の達成は確認していない。

## 1. 実行ルート

| コマンド | 現在の動作 |
|---|---|
| `python train.py` | 以前の`--test_route True`と同じ単一条件の自律Amount/Where方策 |
| `python train.py --test_route False` | 同上 |
| `python train.py --test_route True` | 同じ自律方策を使う、6条件共有Networkの実験 |
| `python train.py --legacy_route True` | 以前のden6 priorルートを明示的に再現 |

`autonomous_route`は方策の選択、`multi_condition_training`は圧縮条件適応の有無を表す。
両者を旧`test_route`へ混在させない。`test_route_*`という既存オプション名は互換性のため維持している。

根拠: [args.py](/home/maejima/MasterEx/myNet/models/utils/config/args.py:8125)、
[sparsepcgc_autonomous_policy.py](/home/maejima/MasterEx/myNet/models/utils/training/sparsepcgc_autonomous_policy.py:12)。
G-PCC / OctAttentionへこのSparsePCGC専用実験を適用しない。

## 2. 通常ルートの数値不変検証

新しい出力先へ実際に`train.py`を3 Step実行し、20261104/174041の最初の3 Stepと比較した。
全体損失、Geometry、Actual圧縮率、GT/MINE bits、Add/Prune/Adjust操作数のログ行が一致した。

| Step | 20261104/174041 Actual | 新しい通常ルート Actual | GT / MINE bits |
|---:|---:|---:|---:|
| 1 | +83.928947% | +83.928947% | 38280 / 70408 |
| 2 | +30.858324% | +30.858324% | 38680 / 50616 |
| 3 | +9.404835% | +9.404835% | 39384 / 43088 |

照合根拠は`final_main_route_parity.json`。一致の範囲はログの記録精度での3 Stepであり、
全Tensorのbitwise一致や382 Episode全体の再現を主張するものではない。

途中の再検証では、3 Step目に8 bitの差が発生した。
新損失のゼロ項まで通常ルートの計算グラフへ加えていた箇所を分離し、再実行して上記一致を確認した。
通常ルートでは新しい品質損失の加算・新モジュールの生成を行わない。

## 3. 新しいNetworkの構成

```mermaid
flowchart TD
    X[Original GT・元座標] --> C[条件 v, AE, SR を決定]
    C --> V[既存canonical voxel化と構造40ch]
    C --> T[固定SparsePCGCでGTを実encode/decode]
    T --> O[SOPA整数CDF・各符号化階層・SLNE潜在特徴・実bits]
    V --> F[CompressionConditionAdapter]
    O --> F
    F --> A[既存の56ch編集controller入力]
    A --> P[Amount / Where / Actor / Candidate Q]
    P --> E[Add・Prune・Adjust共同plan]
    E --> M[編集後点群・元座標]
    M --> K[同じ条件でActual encode/decode]
    X --> D[元GT対最終復号のD1誤差]
    K --> D
    K --> R[Actual符号量差]
    R --> L[既存主損失・条件付きSurrogate・Actual方策]
    D --> L
    L --> U[既存clip・optimizer更新]
```

新規モジュール:
[compression_condition_adapter.py](/home/maejima/MasterEx/myNet/models/modules/compression_condition_adapter.py:15)。
既存の構造40chへ学習可能な残差を加える。`Conv1d(44,48,1) → SiLU → Conv1d(48,40,1) → Tanh`、
4,120パラメータ。既存56chのcontrollerや操作headを拡幅しない。
通常ルートではこのモジュールは`None`であり、追加の乱数初期化・パラメータはない。

入力44ch:

| 内容 | ch | 実装上の意味 |
|---|---:|---|
| 圧縮条件 | 3 | `log2(v), AE, SR` |
| 局所SOPA観測 | 4 | 最初の符号化階層の占有確率、観測の有無、GT占有、整数CDF NLL/16 |
| 局所SLNE特徴 | 32 | GTを符号化した際の量子化済みlatent。Native座標をSR前単位へ戻し、近傍を対応付ける |
| AE有効フラグ | 1 | AE=0のlatentゼロとAE=1を区別 |
| 符号量・階層統計 | 4 | 主bits/入力点数、SLNE実bits/入力点数、SLNE likelihood NLL/入力点数、SOPA全階層の平均整数CDF NLL |

SLNEのlikelihood NLLは推定符号長であり、実byte数とは別の特徴として扱う。
各符号化stageの座標・確率・占有、NLL統計も新しいNative観測ファイルへ保存する。
既存の構造特徴は維持する。原因診断のdirect-target方式を変更したわけではない。

### Global Scalingと二重ダウンサンプリング

条件適応器の参照座標は`X/v`。実編集・GT品質比較は元座標系を保つ。
Native観測はGTを別途観測した固定特徴であり、`x_low`を編集点群としてActual codecへ渡さない。
編集後の元座標点群をNativeへ渡し、そこでAE/SRを1回だけ実行する。

今回は要求された通り**訓練のvは1固定**。スケーリング・条件設定APIと評価のv指定は変更可能だが、
複数v混合訓練の性能を実証したわけではない。負座標のNative原点シフト特徴は未実装のため、
新実験では負座標を黙って誤対応させずエラーとする。

## 4. 条件スケジューリングと整合性

使用条件は`(AE,SR) = (1,0),(0,1),(1,1),(0,2),(1,2),(0,3)`、v=1。
`m = native_bit_depth − AE − SR`を毎Step更新する。

固定100フレームのEpisodeでは、単純な`global_step % 6`は同一フレームへ3条件しか割り当てない。
そこでEpisode内位置をp、Episode番号をeとし、条件番号を`(p+e)%6`とする。
同じフレームが6 Episodeで全6条件を経験し、600 Step全体では各条件100回になることをテストした。

根拠: [compression_conditions.py](/home/maejima/MasterEx/myNet/models/utils/training/compression_conditions.py:39)、
[train.py](/home/maejima/MasterEx/myNet/train.py:675)。

整合するもの:

- Actual requestのAE/SR/v/m、単一要素のdense設定リスト。
- GT bitsキャッシュ、Native contextファイルのfingerprint。
- Surrogateの教師キャッシュと参照特徴キャッシュ。
- 自己模倣・局所探索の同一frame/codecキー。
- NativeのSLNE有無と座標単位。

Actual workerは1つを維持し、同じ固定Codec重みを再利用する。
条件ごとにモデルを再ロードしたり、6個のCodecモデルを同時常駐させたりしない。
Codec本体のソースは変更していない。

## 5. Actualと最終復号品質による学習

新ルートではBD評価用の実encode/decodeと同じ処理を呼び、物理streamを数える。

\[
C=100\left(\frac{B_\mathrm{mine}}{B_\mathrm{baseline}}-1\right),\quad
B=B_\mathrm{SOPA}+B_\mathrm{SLNE}+B_\mathrm{wrapper}.
\]

`B_SOPA`はNative basic stream、`B_SLNE`はAEが生成した実payload、wrapperはuint64のstage点数・
座標・設定などの復号用情報。SLNE payloadは`geometry.side.bin`内に格納するが、長さは分離して記録する。
通常ルートの従来logical-rate定義は変更しない。

復号後の教師:

\[
D(X,\widehat X)=\max\left\{
\frac1{|X|}\sum_{x\in X}\min_{y\in\widehat X}\|x-y\|^2,
\frac1{|\widehat X|}\sum_{y\in\widehat X}\min_{x\in X}\|x-y\|^2\right\}.
\]

\[
P_\mathrm{dec}=100\max\left(\frac{D(X,\widehat X_\mathrm{mine})}
{D(X,\widehat X_\mathrm{baseline})}-1,0\right).
\]

圧縮前の既存Geometry項Gを維持し、Actual共同方策とPlan Criticが扱うcostは

\[
J=w_\mathrm{com}C+\lambda_\mathrm{geom}\max(G-\tau,0)
+w_\mathrm{dec}P_\mathrm{dec}
\]

とした。現在の既定は`w_com=3`、`cp_lambda_geom=150`、`conditional_decoded_quality_weight=1`。
この重みがBD-rateに最適だという検証はしていない。
追加した品質教師はD1相当MSEであり、**D2を訓練報酬に追加したわけではない**。

実測符号量と復号誤差は微分不能。共同方策のlog-probabilityへ、同一frame/条件の履歴baselineとの差を掛ける。
追加品質項の勾配推定は`w_dec*(P_dec−baseline)*log π`。
既存のbackward-only倍率を相殺する規則、Where/Amountのcredit、clipを維持する。
Geometry、復号品質、Actual方策の各勾配が同じ物理的微分であると主張しない。

自己模倣のplan比較とPlan Critic教師にも復号品質costを含める。
表示損失には実測品質costの値を加え、方策勾配はscore-function経路で供給する。
測定誤差の補正・1 dB以内の同値化・人工的な損失減衰は行わない。

根拠: [conditional_codec.py](/home/maejima/MasterEx/myNet/models/utils/loss/conditional_codec.py:11)、
[compression_conditions.py](/home/maejima/MasterEx/myNet/models/utils/training/compression_conditions.py:56)、
[joint_voxel_policy.py](/home/maejima/MasterEx/myNet/models/utils/training/joint_voxel_policy.py:158)。

### Surrogate

既存のsoft特徴へ`log2(v), AE, SR`を追加し、既定47→50次元とした。
教師は同じStep・条件で測定した物理Actual圧縮率。
単一条件の事前学習済み重みを異なる入力次元へ黙って読まず、`conditional_v1`の独立registryを使う。
共有Surrogateをオンライン更新する。復号品質の学習信号は、この圧縮SurrogateからではなくActual方策とPlan Criticへ接続した。
既存設定のSurrogate教師clip（±100%）は維持した。これはSurrogate回帰用のtarget処理であり、
Actual表示値・実bits・Actual方策教師をその範囲へ補正したわけではない。
検証6 StepではSurrogate更新counterが1→2→3→8→9→10と進み、並行更新を確認した。

## 6. 短時間の学習・勾配検証

独立run `conditional_verified`で6 Step、各条件1回を実行した。
入力はlongdress1051～1056、従来と同じ広い初期探索である。
全6条件の固定Validationは別フレームlongdress1151を使い、全6件成功した。
checkpointの保存と`strict=True`でのmodel state復元も実行した。

6 Stepでの最大値。Actual列は`actual_compression_policy`（方策項＋既存のPlan価値回帰）由来、
復号品質列は追加score-function項だけ。clip後列は全損失・既存勾配処理後のoptimizer入力であり、
列間には他損失・backward倍率・役割別clipがある。

| モジュール | Actual源L2最大 | 復号品質源L2最大 | clip後L2最大 | 実更新L2最大 |
|---|---:|---:|---:|---:|
| 条件適応器 | 0.018417 | 0.004817 | 0.240395 | 0.050356 |
| Add Where | 219.544 | 57.422 | 0.787757 | 0.004103 |
| Prune Where | 1236.476 | 323.395 | 0.956704 | 0.006270 |
| Adjust Where | 125.079 | 8.340 | 0.482418 | 0.004905 |
| Add Amount | 939.556 | 268.980 | 0.762756 | 0.00004762 |
| Prune Amount | 158.985 | 45.515 | 0.129068 | 0.00004738 |
| Adjust Amount | 780.556 | 223.461 | 0.633676 | 0.00004760 |
| Candidate Actor | 448.756 | 117.354 | 1.615354 | 0.001399 |
| Candidate Critic | 0.00000194 | 0 | 0.00001940 | 0.000384 |

RMS・Stepごとの更新率も`gradients.jsonl`に保存。
初期パラメータノルム0のheadでは相対更新率を未定義（null）とし、巨大な比率を報告しない。
AmountはWhereをcreditするStepではActual源が0になり、Amount試行のStepで非ゼロになる。
すべてのheadへ毎Step同じ勾配を流す設計ではない。

Candidate Criticは依然Plan教師からの間接学習を含み、独立Actual候補寄与の教師ではない。
極小のL2だけを理由に倍率を増やす変更はしていない。

主訓練processの`torch.cuda.max_memory_allocated`最大は**9,608.43 MiB**。
別processで動くCodecのメモリを含む合計peakではない。OOMは発生しなかった。
勾配源を追加backwardで観測した診断runなので、そのStep時間は通常訓練の速度保証として使わない。

## 7. BD-rate評価の変更と実行方法

新しい条件付きcheckpointには`--conditioned-network`を使う。
`test_BDrate.py`冒頭でも`conditioned_network=True`とモデル日時・保存名を指定できる。
既定の20261104/174041は旧モデルなので、ファイル既定はFalseのまま保持した。
旧checkpointを新しい適応器付きNetworkへ黙って読み込むことは、既存の重み完全性検査が拒否する。

1つのGTに対して、各RD条件で独立に`test.py`を呼び、6つのMINEを保存する。
各点のNetwork側AE/SR/v/mとCodec側設定を一致させる。
Baseline/MINEともに`bpp=実stream bits/Original GT点数`。
D1/D2は元GTと最終復号点群の比較。BD-rateは既存Akima、共通PSNR区間、log10(bpp)積分を維持する。
ExcelにはSOPA・SLNE・wrapper bits、実符号量変化率も追加した。

6条件×1GTでは推論6回、Actual encode/decode12回、PSNR測定12回が完了条件となる。
単一MINEを6点へ使い回して推論1回で成功扱いしない。

根拠: [test_BDrate.py](/home/maejima/MasterEx/myNet/test_BDrate.py:74)、
[runner.py](/home/maejima/MasterEx/myNet/utils/bdrate/runner.py:181)、
[progress.py](/home/maejima/MasterEx/myNet/utils/bdrate/progress.py:41)。

今回の統合評価は6 Stepの実験checkpointとlongdress1201を使用する。
これは訓練1051～1056・Validation1151のいずれとも異なる。
D2用法線はGTだけから既存`estimate_normals_open3d(k=16)`で推定し、version・手法・GT hashを保存した。
公式提供法線との一致や別の法線推定条件での論文性能は未検証。

## 8. 残る検証と限界

- 6 Stepは学習経路の検証であり、BD-rate −5%を達成する長期学習の証拠ではない。
- 通常ルートについても今回再実行したのは3 Stepであり、全学習曲線の一致を保証しない。
- 同じEpisode数では条件ごとの試行回数が概ね1/6になる。必要な訓練長・共有学習の競合は別途検証が必要。
- D1復号品質の重み1は検証済み最適値ではない。D2品質は評価できるが、今回の訓練報酬には含めていない。
- 改善候補の多系列・多seed検証、密なRD点、十分な学習後の汎化は未確認。
- SOPA/SLNEはGTの固定観測であり、編集後のcounterfactual bitsを予言するoracle特徴ではない。
- Global Scaling APIはあるが、今回の訓練はv=1。非整数vの混合訓練や原点シフト、多Codecの条件付き学習は完成したと主張しない。
- 比較用referenceがない自律checkpointを自動的に既存bestへ昇格させない保護を維持した。通常は`candidate_loss_joint`等を明示評価する。

## 9. 成果物

独立成果物root:
`/data/maejima/log/independent_experiments/20261116_multicondition_swhq99tm/`。

- `before/`、`source_sha256_before.json`、`existing.diff`: 変更前コードと既存差分。
- `baseline/`: 変更前の自律経路3 Step。
- `main_verified/`、`final_main_route_parity.json`: 通常ルートの最終3 Step照合。
- `conditional_verified/`: 6 Stepの勾配・更新・条件別結果、6条件固定Validation、実験checkpoint。
- `conditional_bd_verified/`: 別GTに対する6条件の個別推論・実stream・復号・pc_error・Excel。
- `holdout_normals.ply.provenance.json`: GT法線の推定条件。

初期の`conditional`/`conditional_v2`はworkerの名前空間衝突とASCII GT readerで停止した。
Nativeの`models`名前空間を避けるwrapper importとOpen3DのGT読込みへ修正した。
途中のBD試行は通常ルート再検証のため自分のprocessだけを中断した。これらを成功結果へ含めない。
既存訓練・既存checkpoint・既存ログは上書きしていない。

## 10. 実測BD評価の完了結果

`conditional_bd_verified`は**推論6回、Actual encode/decode12回、MPEG D1/D2測定12回、12/12成功**。
実行時間596.31秒。モデルは本作業の6 Step checkpoint、表示日時20261116/093536。
20261104/174041の学習済みcheckpointを新モデルとして使用した結果ではない。

| AE / SR | Baseline bits | MINE bits | 同設定の符号量変化 | Baseline D1 | MINE D1 | Baseline D2 | MINE D2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 / 0 | 207728 | 254800 | +22.6604% | 76.9014 | 75.8916 | 81.1401 | 79.6337 |
| 0 / 1 | 133528 | 173016 | +29.5728% | 74.7658 | 74.2740 | 78.2090 | 77.6825 |
| 1 / 1 | 60552 | 67488 | +11.4546% | 72.2801 | 71.4676 | 75.3157 | 74.2147 |
| 0 / 2 | 40560 | 47456 | +17.0020% | 70.3101 | 69.6667 | 72.6774 | 71.9276 |
| 1 / 2 | 19544 | 19968 | +2.1695% | 66.3279 | 66.1963 | 67.6967 | 67.5434 |
| 0 / 3 | 14216 | 14704 | +3.4328% | 63.9200 | 63.9841 | 64.8879 | 64.9667 |

PSNRの単位はdB。Original GTは805,746点で、全12件のbpp分母をこの値へ統一した。
D1 BD-rateは**+26.72383296%**、D2 BD-rateは**+26.52126671%**。
これはlongdress1201の1フレームであり、多フレームの汎化性能ではない。
共通区間はD1が63.9841～75.8916 dB、D2が64.9667～79.6337 dB。

**この短時間モデルの性能は未達であり、実装したことを性能改善の証明にしない。**
広い初期探索の6 Stepから得た方策をgreedy評価した段階で、成熟した20261104モデルとの公平な学習性能比較ではない。
新しい条件入力・教師・最終復号評価を接続した後、十分な学習と独立Validationでの選定が必要である。
この評価結果を見て重みや条件を都合よく調整する作業は行っていない。

追加の独立検算`audit_conditional_rd_results.py`で以下を確認した。

- 全12件のD1を、保存済み最終復号点群と元GTからcKDTreeで再計算し、MPEG表示精度内で一致。
- 全12件の物理stream長とSOPA/SLNE/wrapper内訳が一致。
- 全6条件の実side header、Networkの有効引数、m、Native contextのscaleが一致。
- AE=1の実SLNE latent32ch、実SLNE payload、各SOPA stage確率の存在を確認。
- `run_status.json`が推論6回を要求し、実際にも6回完了したことを確認。
- 評価中のsource、評価コード、実験checkpointの不変検査は全てTrue。

算術検算の丸め誤差許容は、pc_errorが文字列出力する桁数の確認用である。
PSNRを同品質扱いする閾値や、BD-rateの区間変更には使用していない。

関連135テスト合格。G-PCCの方策テストも含む。
旧den6設定を確認する既存テストには、移行後の明示的な`--legacy_route True`を指定した。
SparsePCGC等の既存Codecソース・重み・バイナリ95件と、20261104/174041 checkpointのhash不変も確認した。

成果物:

- [BD評価Excel](/data/maejima/log/independent_experiments/20261116_multicondition_swhq99tm/conditional_bd_verified/results.xlsx)
- [勾配・条件別学習・Validation統合Excel](/data/maejima/log/independent_experiments/20261116_multicondition_swhq99tm/verification_summary/verification.xlsx)
- [独立算術検算](/data/maejima/log/independent_experiments/20261116_multicondition_swhq99tm/rd_accounting_audit.json)

## 11. ファイル別の役割

| ファイル | 役割 |
|---|---|
| `models/utils/config/args.py` | 通常／6条件／旧den6の分離、新品質係数、別Surrogate registry |
| `models/network.py` | 条件適応器の生成と構造特徴への接続 |
| `models/modules/compression_condition_adapter.py`（新規） | Global Scaling参照、条件・SOPA・SLNE特徴の融合 |
| `models/utils/training/compression_conditions.py`（新規） | 6条件scheduler、品質教師、条件別ログ、6条件Validation |
| `train.py` | Step冒頭の条件設定、品質cost・Actual方策への接続 |
| `models/utils/training/joint_voxel_policy.py` | 復号品質の方策勾配、共同価値教師、自己模倣cost |
| `models/utils/training/train_runtime.py` | 固定Validationの6条件実行と復号品質を含む選定cost |
| `models/utils/training/sparsepcgc_autonomous_policy.py` | 通常ルートの自律方策判定、条件別品質のcheckpoint検査 |
| `models/utils/loss/conditional_codec.py`（新規） | 実stream・復号・元GTとの品質教師を既存BD wrapper経由で取得 |
| `models/utils/loss/actual_encoder.py` | 動的条件request、条件fingerprint、実験計測の受渡し |
| `models/utils/loss/compression.py` | 単一worker維持、条件別GT品質値の保持 |
| `models/utils/loss/autonomous_codec_context.py` | AE対応、Native SOPA/SLNEの固定観測 |
| `models/utils/loss/sparsepcgc_teacher_worker.py` | Nativeを編集せず条件付きroundtripと観測を実行 |
| `models/utils/loss/loss.py` / `surrogate.py` | 条件3ch追加、条件別の教師・参照cache |
| `models/utils/loss/geometry.py` / `host_memory_admission.py` | 元のTrueルートの判定を通常ルート化後も維持 |
| `test_BDrate.py` / `utils/bdrate/runner.py` | 条件ごとの独立推論と評価 |
| `utils/bdrate/learned_worker.py` / `codecs.py` | 同じroundtrip関数の再利用、主／補助／wrapper bitsの分離 |
| `utils/bdrate/native_context.py` / `progress.py` | 条件付きGT観測、必要推論回数の検査 |
| `tests/test_compression_conditions.py` | フレーム別条件被覆、ルート・引数整合 |
| `tests/test_geometry_joint_policy.py` | 旧den6互換テストの明示ルート化 |
| `experiments/verify_conditional_training.py` | 分離した短時間学習、勾配・実更新・復元・固定Validation |
| `experiments/prepare_conditional_eval_normals.py` | 既存GT法線推定の独立実行・provenance |
| `experiments/summarize_conditional_verification.py` | 実測結果だけの統合Excel |
| `experiments/audit_conditional_rd_results.py` | Actual内訳・D1・Native条件の独立検算 |
