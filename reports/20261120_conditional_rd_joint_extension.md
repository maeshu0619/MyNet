# 条件別RD目的・階層共同Actor・Q補正の実装とActual比較

2026-11-20。変更前commit：`4d0ad0730b59289c396de31245c92c022cccf784`。

## 1. 結論と現在の有効設定

**実装と独立Actual実験を行ったが、BD-rate約−5%という目標は未達である。全要件解決・収束性能改善とは判断しない。**

新しい共同Actorを6 Step学習したモデルの、未学習longdress1201での実符号化・復号評価は、D1 BD-rate **−0.0430897951%**、D2 **−0.2551644274%** だった。両曲線には交差がある。1 frame・短期モデルの値であり、全品質・全系列での改善や、長期学習の効果を証明する結果ではない。

同じ初期checkpoint・seed・データ順・6 Stepの従来方式も評価し、D1 **+3.7528057736%**、D2 **+3.3062168776%** だった。今回の比較ではBD-rateの悪化が縮小した。ただし新旧で編集量が大きく異なり、新モジュールの初期化効果と6回の更新効果を分離していない。「長期学習によって−5%へ収束する」とは結論できない。

品質制約付き目的、RD傾き目的、階層共同Actor、補正項付きQ control variateは明示的に切替可能にした。**性能・計算時間の改善が十分に確認できなかったため、新機能を既定で強制的に有効化していない。**

| 設定 | 既定 | 意味 |
|---|---|---|
| `--test_route True` | 指定時のみ | 既存の6条件共有学習を実行 |
| `--conditional_rd_mode legacy` | legacy | 前回までの目的を保持 |
| `--conditional_rd_mode constrained` | 明示指定 | 実測D1/D2制約付きrate目的 |
| `--conditional_rd_mode rd` | 明示指定 | 訓練GT baselineのRD傾きと品質制約を利用 |
| `--conditional_joint_actor True` | False | 個別候補と2³/4³/8³領域を共有予算で共同選択 |
| `--conditional_cv_alpha` | 0 | 正の値で条件付きQ補正を実験的に使用。既定は無効 |

したがって、**`python train.py --test_route True` だけでは、今回追加した全ての研究用機能は有効にならない。** 従来の6条件学習を保持する。後述のコマンドで新経路を明示する。

## 2. 保護対象と実験隔離

作業開始時のGit状態はclean。変更前Pythonソース521ファイルを別ディレクトリへ保存した。現在のソースを巻き戻すことなく、実験runnerからスナップショットをimportして変更前の比較を行った。

成果物のルートを以下では `E` と記す。

```text
/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl
```

`E/head.txt`、`E/git_before.txt`、`E/source_before.json`、`E/before/` に開始状態がある。最終BD評価中はproduction sourceを固定し、`E/final_source_manifest.json` の171ファイルを保護対象にした。

- `compress/` 以下のSparsePCGC・G-PCC・OctAttentionソースは変更していない。
- 既存checkpoint・既存ログ・前回のレポートは上書きしていない。
- 既存のユーザー訓練processは停止していない。停止したのは今回起動した不採用の試作実験だけである。
- 新規実験のcheckpoint・ログ・cache・Excelは `E` 以下へ隔離した。
- 使用した既存checkpoint `20261116/.../120612_SparsePCGC/267.pth` はmodel-only warm start。元ファイルのSHA256不変を確認した。

新機能の使用条件はSparsePCGCの `multi_condition_training=True` に限定する。False・通常ルートには新しい目的・Actor・D2教師を適用しない。

## 3. 変更ファイルと責務

| ファイル | 主な処理 |
|---|---|
| [conditional_rd_objective.py](/home/maejima/MasterEx/myNet/models/utils/training/conditional_rd_objective.py:20) | 新規。訓練baselineのRD傾き、品質制約、dual更新、共通cost、方策loss、予測cost、Q補正の式、RD図 |
| [conditional_joint_actor.py](/home/maejima/MasterEx/myNet/models/modules/conditional_joint_actor.py:20) | 新規。個別操作と階層領域の共同選択、共有予算・占有更新、Where・Amount・操作種類 |
| [conditional_rd_metrics.py](/home/maejima/MasterEx/myNet/models/utils/loss/conditional_rd_metrics.py:14) | 新規。元GTから法線を作り、実復号点群にMPEG D1/D2を適用。GT/法線を再利用 |
| `models/modules/conditional_plan_value.py` | 既存152次元入力を保持。任意のD2 headと行動非依存RD baselineを追加。成分別相関、同一入力内の順位診断 |
| `models/modules/voxel_edit_controller.py` | 既存候補logit・Amountを再利用し、共同Actorで元GTから最終Planを生成。完全な編集trace、独立な予測専用標本 |
| `models/network.py` | True専用の任意モジュール生成。通常ルートの初期乱数を消費しない |
| `models/utils/loss/loss.py` | D2/RD baselineを持つ共有回帰器の接続 |
| `models/utils/loss/conditional_codec.py` | 既存codecの復号結果に実測D2を追加するwrapper。codec本体は変更しない |
| `models/utils/loss/actual_encoder.py` | True RD時のD2設定・cache識別をworkerへ渡す。評価時の不要な訓練用D2測定を避ける |
| `models/utils/training/joint_voxel_policy.py` | 従来のloss本体をそのまま保持し、新RD時だけ別関数へdispatch。joint actorの役割別clip |
| `models/utils/training/conditional_progress.py` | 新costによる発見判定・参照評価、単位と整合したsampling優先度・LR改善閾値 |
| `models/utils/training/compression_conditions.py` | raw Actual CとRD目的を分けて保存。D1/D2の品質gate、独立したRD図 |
| `models/utils/training/train_runtime.py` | 新headをcapture対象に含める。Validationも共通RD costを使用 |
| `models/utils/training/optim_amp.py` | 共同Actorを既存のdecision optimizer groupへ登録 |
| `models/utils/training/sparsepcgc_autonomous_policy.py` | RD時のValidation測定にD2を記録 |
| `models/utils/config/args.py` | True専用の切替、設定検証、6出力回帰器のregistry namespace |
| `train.py` | 測定済みRD costを表示・逆伝播経路へ接続。元Actual Cは変更しない |
| `experiments/` の新規コードとrunner | 独立Actual比較、600 Step境界の制御試験、未知行動Q評価、source/勾配/更新比較、集計 |
| `tests/test_conditional_rd_learning.py` | 制約・傾き・Q補正・合法操作・推論・保存復元・legacy dispatchの検証 |

`test.py` と `test_BDrate.py` は変更していない。既存の6条件個別推論・実stream評価・Excel保存を利用した。

## 4. 構成と処理フロー

```mermaid
flowchart TD
    GT[元GT + 1つの圧縮条件] --> F[既存の幾何・構造特徴]
    GT --> Native[同条件GTのNative観測・baseline]
    F --> Singles[既存の合法個別候補と学習logit・Amount]
    Native --> Regions[2/4/8 voxel幅の疎な領域特徴]
    Singles --> Actor[共同Actor]
    Regions --> Actor
    Actor --> State[選択済み編集・残予算・占有変化を更新]
    State --> Actor
    State --> Plan[完成した1 PlanをAdd/Prune/Adjustへ合成]
    Plan --> Codec[同条件でActual encode/decode]
    Codec --> Measure[bits内訳・元GTに対するD1/D2・形状品質]
    Measure --> Cost[共通RD/品質制約cost]
    Measure --> Replay[条件別Replay]
    Replay --> Q[共有152次元Q/Surrogate + RD状態baseline]
    Cost --> PG[Actual方策勾配]
    Q --> CV[有効性確認時のみ補正付きcontrol variate]
    CV --> PG
    PG --> Capture[capture / main backward / restore / clip / step]
    Capture --> Actor
```

原則は1 Step = 1条件 = 1完成PlanのActual評価。cold GT baseline、Native観測、定期Validationは別途必要である。Q補正を有効にした場合の追加2 Planは予測専用であり、Actual encodeは行わない。

推論時はgreedyで1 Planを生成する。訓練用Replay・過去最良Plan・Actual候補探索は使用しない。既存のeval時runtime復元拒否も保持した。今回のBD評価は、指定された未知GTと条件から6回個別推論した。

## 5. 階層共同Actor

### 5.1 個別操作とPatchの配分

既存の候補logit・Amountは再利用するが、旧Planの編集結果へ後付けする方式ではない。共同Actorの最終集合は元GTから構成し直す。旧Planで予算を消費・領域を保護してからPatchを追加しない。

各decisionで、3種の個別操作、3種の階層領域、stopを共同のCategoricalで選ぶ。既定の上限は8 decisionであり、1 decisionに複数個別操作または複数voxel変更を含められる。個別操作量は0/1/4/16/64/256/残予算全体から学習して選ぶ。各操作の既存3%上限と、既存Amount headが提案した操作別予算を共有する。

旧builderの一部の選択・診断計算はまだ残る。旧選択結果は実行Planへ採用せず、`legacy_selection_diagnostics_are_proposal_only` で区別する。全ての冗長計算を除去したとは主張しない。

### 5.2 領域と占有変更

- 最大128 anchorから2³/4³/8³の領域を作る。領域候補は最大384。
- 領域の参照範囲と編集点数を分離する。常に全512セルをdense出力するdecoderではない。
- 生の領域特徴16次元と、共有するGT Native40次元を使う。
- Region Encoder：56 → 48 → 48、SiLU。
- Where：領域logit、残予算・現在の占有変化を反映する補正、領域内site logit。
- 局所Amount：占有点の0 / 1/8 / 1/4 / 1/2 / 3/4 / 全体。
- 領域内の操作：no-op、6方向の単位移動、共同Prune、共同Add。
- 選択済み編集を反映した占有集合から、選択領域の特徴を再計算する。
- 親・祖先の占有集約、GTのNative確率、SLNE要約を参照する。ただし編集後SOPA/SLNEを全候補ごとに実行するものではない。

既存の `compile_patch` / `apply_compiled` を利用し、最終占有を合法なAdd / Prune / Adjustへ分解する。Adjustは各軸最大1 voxel。重複、移動先衝突、bbox、操作別予算を検査し、成立しない領域はatomicに棄却する。

Heuristicなrate順の貪欲選択は行わない。移動のmatchingは合法な実行形式への分解であり、符号量の最良候補選択ではない。

共同Actorには、旧prefix IDによる参照探索を適用しない。未実行の旧Planに新PlanのActual結果を誤対応させることを避け、完全なjoint編集traceを保存する。

## 6. 目的関数と訓練baselineの利用

元GT総bitsをB0、編集後総bitsをB、編集後の既存幾何lossをG、同条件codecのbaseline/MINE復号MSEをD0,k / Dkとする。kはD1・D2。

```text
C = 100 * (B / B0 - 1)              # 従来Actual、変更なし
r = log10(B / B0)
gk = Dk / D0,k - 1 - epsilon
```

従来目的は `3*C + 150*G + max(100*(D1/D0,1-1),0)`。新しい2モードは次である。

\[
J_{\rm constrained}=r+\lambda_G'\max(G-\tau_G,0)
 +\sum_{k=1}^{2}\lambda_{c,k}[g_k]_+.
\]

\[
L_{\rm RD}=r-\frac12\sum_{k=1}^{2}s_{c,k}(q_k-q_{0,k}),\qquad
J_{\rm RD}=L_{\rm RD}+\lambda_G'\max(G-\tau_G,0)
 +\sum_{k=1}^{2}\lambda_{c,k}[g_k]_+.
\]

D1/D2の平均は訓練用の多目的proxyとして明示したもの。最終BD-rateはD1・D2を別々に計算し、混合しない。

log-rate単位への換算は次である。

\[
S=100\,w_{com}\ln10,\qquad \lambda_G'=\lambda_G/S.
\]

既定w_com=3、lambda_G=150ならS≈690.7755。B≈B0で従来のGeometry/rateの局所比率を維持するための単位換算であり、勾配ノルムを揃える倍率ではない。Entropyも同じ単位に換算した。新旧勾配L2をそのまま比較して「学習信号が改善した」とは扱わない。

dual係数は条件別に初期値1、既定更新率0.01、非負に管理する。当該Stepのcostとbaselineは更新前の値で作り、その後に訓練観測で更新する。これは有限更新の近似法であり、各Stepの品質制約を保証するものではない。

### 6.1 RD傾き

訓練GTの同じvoxel sizeについて条件別baselineを蓄積し、近傍のPSNR/log-rateから局所傾きを計算する。正で有限の傾きだけを使う。未知GTの評価では、訓練GTから得た傾きの中央値を参照できるが、評価GTの値をfitへ追加しない。

傾き未成立時は、`quality_warmup_no_slope` と記録して品質制約付きwarmupを行う。6 Stepで全frameのRD傾きが学べたとは主張しない。

### 6.2 共通costの利用範囲

方策更新・条件別管理・参照Plan評価・Validationは共通costを使う。参照の古いdual係数による評価値は、保存した成分から更新する。共同Actorは旧prefix参照を利用しない。LR改善閾値とsampling優先度も新costの単位に対応させた。

`compression_conditions.jsonl` にはraw C、RD loss、制約違反、dual、傾き、傾きの由来を別々に保存する。RD図は`checkpoints/rd_plots/`に独立保存する。旧`StepLoss`のcom等の欄は従来形式の診断表示を含むため、それだけから新しいJを再構成しない。

## 7. 実復号品質の教師

新RDモードでは、最終復号点群と元GTをMPEG `pc_error_d` 0.13.4で比較する。D1/D2は同じpeak・重複処理・法線規則を用いる。法線は元GTだけからOpen3D KNN16で作り、canonical float32で保存する。GT/法線cacheはAE/SR間で再利用する。

これは推定された実法線であり、ダミーのD2値ではない。ただし公式CTC配布法線と一致する保証はない。Open3D版・元GT識別・推定方法をprovenanceへ保存する。法線や測定が成立しない場合はエラーとし、0や代理値へ置換しない。

この教師は重い。今回の765k点のMPEG測定はおおむね20～24秒/回だった。cold GTとMINEの両方が必要なStepでは更に時間がかかる。これが新RD経路を既定で有効化しなかった重要な理由の1つである。

## 8. Q・Surrogateと方策勾配

### 8.1 予測器

既存152次元入力は保持した。既存5出力に、152 → 64 → 1のD2 headを追加できる。総rateはSOPA / SLNE / wrapperの3出力の和。

6出力教師は `(Δmain, Δside, Δwrapper, 150G, ΔD1[%], ΔD2[%])`。streamの分母は全て同じB0。AE=0のSLNEは0にmaskする。さらにReplayの第7値に、その時点の測定Jを保存し、GT16 + Native40 + baseline/条件7だけを入力するRD状態baselineを学習する。

ReplayはCPU上の条件別recent/reservoir、batch48、専用Adamを継続する。回帰器とSurrogateは同一インスタンスで、main optimizerとの二重更新は行わない。RD状態baselineの入力に編集内容が入らないことを、非ゼロの重みを使うテストでも確認した。

旧5出力のregistryと、新D2/RD状態を含むregistryは分離する。新形式の保存復元は検証した。ただし目的モードを変えたresumeは今回の検証対象外であり、同一modeで再開する。異なる目的の比較には独立したrunとregistry rootを使う。

### 8.2 勾配

Actual codecは微分しない。主信号は完成PlanのActual costによるscore-function勾配である。

\[
L_\pi=(J-V_{\rm preActual}(s,c))\log\pi(a|s,c).
\]

hard/detachedな152次元特徴から、座標へ微分できると装う経路は追加していない。現在のActual値を個別候補の実測寄与として均等配布もしない。

decision head用には、採用したActual・Entropy・Q補正の和をcaptureし、main backward後に1回restoreする。補正を別のlossへ追加してから消してしまう経路は避けた。従来のbackward-only scale10は除算/乗算が1回ずつ対応する。

### 8.3 補正付きQ control variate

既にサンプルしたglobal Amount・Native preferenceを条件とし、共同Actor内の行動を独立に2回追加生成する。両方ともQ評価だけを行う。

Actual PGに追加する項は、概念的に次である。

\[
\alpha\left[-\hat J(a)\nabla\log\pi_{joint}(a)
 +\frac1M\sum_j\hat J(a_j)\nabla\log\pi_{joint}(a_j)\right].
\]

Q値は当該Actual教師による回帰更新前に固定し、detachする。追加標本はReplay行動ではない。小さい離散分布の全組合せで、補正を含めた期待勾配がActual目的に一致することを検証した。

この検証はclip前・正しい条件付き分布についてのもの。元の全Network、既存STE、clip・Adam後の更新全体に不偏保証を与えるものではない。global Amountの分散低減まで完成したとも主張しない。

alpha=0.2の6 Step実圧縮試験で接続は動作したが、Actual勾配の分散低減・性能向上の証拠は不十分であり、追加生成の時間も増えた。このためalphaの既定値は0のままにした。

## 9. 実装前の有限Actual実験と目的の比較

訓練GT longdress1051、6条件、単点・2³/4³/8³共同移動・no-opを比較した。総操作数の上限1531（約0.2%）を全方法で共通にした。24編集 + 6 baselineの計30回について、実stream・復号点群・D1/D2・Chamfer・最大距離を測定した。

| 参照幅 | 平均Cの傾向 | 品質・改善余地の判定 |
|---|---|---|
| 単点 | rateが増える例が多い | 有効な微小操作の最適値を示すものではない |
| 2 / 4 / 8 | 広い移動ではrate悪化が小さい例がある | 符号量を削減した候補は得られなかった |
| no-op | C=0 | 3目的すべてで6条件の勝者になった |

この有限候補集合では3目的の優劣を決める根拠が得られなかった。品質維持のためにはno-opを採るべき候補だったが、Networkの最適行動が必ずno-opという結論ではない。共同Prune/Addを含む新Actorの全可到達空間の上限実験でもない。

raw結果は `E/rd_pilot_v2/actual.jsonl`、目的比較は `E/objective_comparison/summary.json`。元GTに対する全D1/D2・Chamfer・最大距離を残している。RD係数・構成はholdout BD結果へ合わせて変更していない。

## 10. 同じwarm start・6 Actual Stepでの比較

共通部分は同じ267.pth、seed0、longdress1051～1056、同じ6条件。新規headは追加初期化で、optimizer・Replay・条件進度は新しい。完全なcheckpoint resumeや長期収束比較ではない。

| 方式 | 平均Actual C [%] | 平均編集Geometry | 平均Add / Prune / Adjust率 |
|---|---:|---:|---:|
| 変更前6 Step | −0.364694719 | 0.007350741 | 0.00098452 / 0.00335039 / 0.00130123 |
| 品質制約のみの先行試験 | −0.365378582 | 0.007351787 | 0.00098368 / 0.00335228 / 0.00130102 |
| 最終共同Actor・CV無効 | −0.011520041 | 0.000299271 | 0.00008136 / 0.00013717 / 0.00003361 |
| 最終共同Actor・CV0.2 | −0.020784447 | 0.000299271 | 0.00008136 / 0.00013717 / 0.00003361 |

率は%表示ではなく点数比。共同Actorは編集を大幅に減らしており、圧縮改善の大きさも減っている。後2行の差だけをCVの有効性とは扱わない。ほぼ同じ操作数でも配置・codecの数値再現性等を分離する必要がある。

最終共同Actorの訓練6 Stepでは、D1/D2非悪化は3/6、no-opは1/6だった。先行の品質制約のみ試験では0/6。短期に改善する制約違反例はあるが、新設計が品質維持を獲得したという結論ではない。

### 固定Validation

訓練と異なるlongdress1151、探索なし、全6条件。平均Cは−1.175323534%、Geometryは0.000575999。全frame・条件のD1/D2非悪化gateは不合格。

| AE/SR | Actual C [%] |
|---|---:|
| 1/0 | −0.496322 |
| 0/1 | −1.323924 |
| 1/1 | −1.019551 |
| 0/2 | −2.195644 |
| 1/2 | −0.802139 |
| 0/3 | −1.214361 |

標準実装の複数系列Validation設定は保持したが、この独立試験は1 frameに制限している。複数系列に汎化した性能を示すものではない。

## 11. Qの未知行動予測

訓練GT 2 frameについて、2 seedで異なる行動を選び、各frameで6条件を測定した。計24個の別行動を、最終Qの追加学習をせずに評価した。

- 総rateの平均MAE：**5.692229 percentage points**。
- 同一frame・条件の順位：12 pair中12 pair正解。
- 条件別rate MAE：約2.984～9.283 pp。
- 比較は各frame・条件につき2行動だけであり、広い候補空間への順位性能を保証しない。
- 旧行動教師はD2未測定なので、D2誤差を捏造していない。D2は新経路のオンライン測定だけで評価する。

順位と絶対校正は別問題である。少数pairで順位が合っても、誤差が大きいQで強制的に行動を選ぶ根拠にはならない。成分別MAE等は `E/q_unseen_action_audit/summary.json` と集計JSONを参照。

既存152次元要約へ、選択領域の学習済み埋め込みや詳細な配置を追加する変更は今回は採用していない。局所情報不足と学習経験不足の切り分けが残る。

## 12. 勾配・clip・実更新

最終sourceで別途6 Stepを実行し、joint headを分けて計測した。以下は平均値。C由来は新しいlog-rate単位であり、旧3*C[%]の数値と直接比較しない。

| モジュール | C由来L2 / RMS | 置換後・clip前L2 | clip後L2 | 実更新L2 | clip率 |
|---|---:|---:|---:|---:|---:|
| Actor | 0.001250 / 0.0000694 | 0.011914 | 0.011914 | 0.000823 | 0% |
| Prune Where | 0.000336 / 0.00000379 | 0.001720 | 0.001720 | 0.001612 | 0% |
| Coarse Amount | 0.001213 / 0.0000177 | 0.017551 | 0.017551 | 0.000176 | 0% |
| Add Amount | 0.082251 / 0.010894 | 1.961356 | 0.752017 | 0.0000537 | 66.7% |
| Joint Region Encoder | 0.0000658 / 0.000000923 | 0.001795 | 0.001795 | 0.003493 | 0% |
| Joint Where | 0.00000805 / 0.000000482 | 0.000309 | 0.000309 | 0.000851 | 0% |
| Joint Amount | 0.000596 / 0.0000230 | 0.005355 | 0.005355 | 0.000977 | 0% |
| Joint Type | 0.000317 / 0.00000646 | 0.005393 | 0.005393 | 0.001963 | 0% |
| Feature Adapter | 6.57e−11 / 1.36e−12 | 7.34e−10 | 7.34e−10 | 5.39e−6 | 0% |

非ゼロ勾配と更新は確認した。一方、Feature Adapterの信号は小さく、Patch側が生の構造・Native特徴を主に使うこと、操作量・cost単位が変わることも関係する。ノルム減少を性能改善の証拠にしない。旧Patch headはjoint時には使わず、そのゼロ勾配は意図した未使用である。

raw勾配は既存のbackward-only scaleを考慮して集計した。全モジュールの各損失L2/RMS、置換後、clip前後、相対更新率は集計CSVへ保存した。幾何sourceには品質・baseline項も含むため、独立な微分可能CDだけの勾配と混同しない。

### 条件間の方向

同じ事前学習済み重みを毎Stepへ戻し、2 frame ×2 seed ×6条件をActual評価した。旧目的における共有headの監査であり、新共同Actorの全条件競合が解消した証拠ではない。

| 共有部 | 有効な同frame/seed条件pairの負cosine | 2 frame平均後の負pair |
|---|---:|---:|
| Actor共有部 | 8/60 | 1/30 |
| Prune Where | 16/30 | 9/15 |
| Add Where | 12/30 | 3/15 |
| Adjust Where | 16/30 | 8/15 |
| Coarse Amount | 0/30 | 0/15 |
| Feature Adapter | 20/60 | 1/30 |

credit familyによるゼロ勾配は有効pairから除外した。frame平均で競合が減る項目もある。単一Stepのcosineや大きさだけで全層の投影・FiLMを追加せず、小型条件適応層の追加は見送った。既存の条件適応は保持する。

## 13. False・通常ルートの確認

従来lossの本体を `_legacy_joint_voxel_policy_loss` として、そのまま保存した。変更前関数と、関数名を除くソース本文が一致することを確認した。Falseとlegacy Trueでは、その関数へ元の引数をそのまま渡す。

固定特徴・GT cacheを同じものから複製した変更前後の3 Step比較では、次が一致した。

- Codec入力のraw/canonical SHA、設定fingerprint、実bits。
- StepLoss / StepGeometry / StepBits / StepOps の全対象ログ行。

実Tensorには差があり、全bit一致とは言わない。最大絶対差はmodel約8.60e−5、勾配約6.52e−6、optimizer state約5.99e−7だった。変更前コード自身の独立再実行にも、model約9.66e−5、勾配約1.01e−5等の差があった。

独立cold cacheの試行ではActual値や後続更新が一致しない例も得たため、不採用として隠していない。固定特徴・teacher準備等の再現条件が影響しており、すべてをcodecだけの原因と断定しない。短期・固定cacheでの動作保存は確認したが、長期曲線やCUDAのbit単位再現性を保証しない。

比較は `E/false_controlled_comparison.json`。入力・bits記録は `main_trace_before/codec_inputs.jsonl` と `main_trace_after/codec_inputs.jsonl` にある。MINEのcodec呼び出しをダミー教師へ置換した比較ではない。

## 14. BD-rate・RD点

GTは学習・固定Validationと異なるlongdress1201、元点数805746。各条件で個別にNetwork推論を行った。D1/D2は元GT対最終復号点群、bpp分母は全て元GT点数。

| AE/SR | Baseline bits | MINE bits | C [%] | D1差 [dB] | D2差 [dB] |
|---|---:|---:|---:|---:|---:|
| 1/0 | 207728 | 206520 | −0.581530 | −0.0445 | −0.0116 |
| 0/1 | 133528 | 131616 | −1.431909 | −0.0657 | −0.0517 |
| 1/1 | 60552 | 59880 | −1.109790 | −0.0271 | −0.0297 |
| 0/2 | 40560 | 39584 | −2.406312 | −0.1221 | −0.1536 |
| 1/2 | 19544 | 19408 | −0.695866 | −0.0255 | −0.0246 |
| 0/3 | 14216 | 14032 | −1.294316 | −0.1677 | −0.1971 |

新共同Actor：推論6回、実符号化・復号12回、PSNR12回が成功。D1 **−0.0430897951%**、D2 **−0.2551644274%**。Akimaで共通PSNR区間のlog10 bpp差を積分し、外挿しない。両指標で曲線交差の警告がある。6点測定であり、密なRD点による補間誤差検証は未実施。

[新方式Excel](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/bd_final_joint/results.xlsx)、[測定状態](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/bd_final_joint/run_status.json)。同じ初期モデル・seed・データ順・6 Stepの変更前モデルも評価を完了した。

| 6 Stepモデル | D1 BD-rate [%] | D2 BD-rate [%] | 推論 / 実符号化復号 / PSNR |
|---|---:|---:|---|
| 変更前6条件方式 | +3.7528057736 | +3.3062168776 | 6 / 12 / 12 |
| 品質制約＋階層共同Actor | −0.0430897951 | −0.2551644274 | 6 / 12 / 12 |

変更前評価の実行状態もsuccessで、未測定点の補完はない。[変更前Excel](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/bd_control6/results.xlsx)、[変更前測定状態](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/bd_control6/run_status.json)。BD-rateは各方式と同一Baselineとの比較であり、方式間の数値差そのものを新たなBD-rateとは呼ばない。

新方式でも上表の全RD点でD1/D2 PSNRは低下しており、「品質非悪化を満たした成功」とは扱わない。変更前より編集量・品質悪化を抑えた結果である可能性があり、新しい行動空間の初期化の影響も含む。2 seed以上・複数系列・同じ編集予算を実際に消費した比較、および更新前モデルとの比較が必要である。

これは長期に収束したモデルの結果ではない。法線はGT推定KNN16を共通使用し、公式CTC法線との差、単一系列・単一frameの限界がある。評価結果で損失係数や既定値を変更していない。

## 15. 計算コストと未達事項

| 試験 | 所要時間 | main process最大CUDA allocated |
|---|---:|---:|
| 変更前6 Step | 約94.3秒 | 9568 MiB |
| 品質制約のみ先行6 Step | 約268.5秒 | 9573 MiB |
| 共同Actor6 Step + Validation6測定 | 約581.6秒 | 10695 MiB |
| CV0.2・6 Step | 約357.1秒 | 10400 MiB |
| 最終head別勾配probe・6 Step | 約213.4秒 | 10695 MiB |

これらはcold/warm cache、勾配probe、同時実験、Validationの有無が異なり、純粋な速度比較ではない。最大CUDA値は別processのcodec workerを含まない。速度向上を実証したとは報告しない。特にD2測定と、CVの追加Plan生成は重い。

GT/法線、Native観測、152次元回帰特徴のReplayは共有・再利用する。学習で変わる特徴を無条件cacheしていない。階層Actorは512セル全体のdense neural出力を避けたが、既存候補処理やPython占有集合の操作は残り、追加最適化が必要である。

### 600 Step以降

`conditional_schedule_audit.py` では、記録済みActualを用いた1201回の制御フロー試験を行った。600以降のadaptive選択、確率下限1/12、importance補正、1200/4800条件別更新数での探索境界を確認した。

**これは1201回の新規Actual訓練ではない。** main optimizer更新を模擬した制御試験であり、600+ Stepのon-policy訓練・収束・性能は未検証である。

## 16. 実行・再現

従来の6条件ルートを維持するコマンド：

```bash
python train.py --test_route True
```

新しい品質制約・階層共同Actorを研究用に有効化するコマンド：

```bash
python train.py --test_route True \
  --conditional_rd_mode constrained \
  --conditional_joint_actor True \
  --conditional_cv_alpha 0
```

RD傾き候補は `--conditional_rd_mode rd`。Q補正の限定試験は `--conditional_cv_alpha 0.2` 等で実施できるが、現時点の有効性は未確認。global Amountは固定した条件付き補正である。最初から強く有効化することは推奨しない。

旧5出力checkpointから新しいD2/共同Actorへの完全resume互換はない。独立実験では共通重みだけを移行した。新規runか、同じmode・モジュール設定のcheckpointで再開する。既存モデルを上書きしない。

独立runner：`experiments/verify_conditional_joint_learning.py`。`--source-root E/before`で対照、`--rd-mode`・`--joint-actor`・`--cv-alpha`で新方式を指定できる。出力先は新規ディレクトリのみ。

再集計：`experiments/summarize_conditional_rd_extension.py --root E --out 新規集計先`。全勾配のCSV、条件別Actual、Q診断、source hash、元checkpoint不変性を集計する。

## 17. 解決状況と次に必要な検証

| 項目 | 今回確認できたこと | 未解決・未検証 |
|---|---|---|
| 目的関数 | 3方式を同じActual候補で比較。D1/D2を測り共通costへ接続 | 有効候補の少ないpilotでは目的の優劣が決まらない。BD−5%未達 |
| 階層共同操作 | 2³/4³/8³、個別とPatchの予算共有、更新された占有、合法分解 | 短期の編集量減少が中心。大きなrate改善を学べた証拠はない |
| Q/Surrogate | 152次元・Replayを保持、D2とRD baseline、未知行動評価 | 絶対誤差が大きい。D2未知行動の十分な教師数、汎化は不足 |
| Q方策接続 | 補正付き条件付きcontrol variateとActual接続、期待勾配の単体検証 | 実際の分散低減・性能改善は未確認、既定無効 |
| 勾配 | 新headのL2/RMS・clip・実更新、通常ルートの比較 | Feature Adapterの寄与は小さい。新共同Actorの十分な条件間監査は未完 |
| 条件管理 | 新単位との整合、600境界の制御フロー | 600+ Actual Stepと長期収束は未実行 |
| 推論 | 未知GT・6条件・履歴を使わない推論が完走 | 複数系列の長期モデルBD評価は未完 |
| 通常ルート | 元loss本文保持、固定cacheで入力・bits・ログ一致 | 独立cold試行・CUDAに再現差。全Tensorのbit一致保証はない |
| 計算効率 | 不変情報の再利用、疎な領域処理 | D2・追加Plan・旧候補処理が重い。大幅短縮は未達 |

次の優先は、(1) 品質非悪化でrateを下げる可到達行動を、共同Prune/Addも含めて訓練GT上で増やす、(2) Native階層・SLNE変化を識別できる局所入力の必要性を検証する、(3) 検証済みQの分散低減と十分な条件別経験を比較する、である。勾配倍率や目標値に合わせた強制選択で補わない。

最初の実行失敗、過剰に時間がかかった旧試作、source固定前に中止したBD試行は保存している。成功した最終runと混ぜない。性能未達を、テスト合格や非ゼロ勾配だけで解決済みと扱わない。

## 18. 最終成果物と確認

- [全実験の最終集計JSON](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/summary_final/summary.json)：新旧BD-rate、条件別Actual、操作数、勾配、Q診断、制御フロー、ソース・元checkpointの不変性。
- [モジュール別勾配・clip・更新量CSV](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/summary_final/gradient_comparison.csv)。L2とRMS、Actual・幾何・復号品質・entropy・Q補正を分離。
- [146件のテスト結果](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/tests_complete.log)。RD計算・教師欠落時の拒否・補正項の期待勾配・旧5成分の一致・Replay/optimizer復元・合法編集・eval・legacy dispatchを含む。
- [通常ルートの比較](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/false_controlled_comparison.json)。数値の完全一致が確認できた範囲とTensor差を分けて記録。

レート制限後の再開では、完了済み評価の確認と新規集計・本レポートの追記を行った。最終BD評価に使用したproduction sourceへ追加変更は加えていない。

2026-11-21の最終確認では、関連29テストを再実行して合格。`git diff --check` と変更Python24ファイルのAST解析も成功した。変更前と従来方策lossの本文一致、評価時に固定した171ファイルの不変、元checkpointの不変を再確認した。[再開後の確認記録](/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl/resume_verification.json)。

勾配CSVの`decoded_quality`は、`geometry`に含まれる品質制約勾配の内訳として別計測したもの。両者を独立した項として再加算すると二重計上になる。実際の方策lossでは1回だけ使用する。
