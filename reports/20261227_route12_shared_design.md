# Route12 shared-policy試験版：論文用システム設計資料

本資料は`--shared-policy`で起動する独立試験経路の実装を説明する。正式採用済みの改善手法、−5%を達成した方式、全受入条件を満たす完成版とは位置付けない。検証状況は別の検証レポートを参照する。従来の`--integrated-plan`およびRoute10/11の処理は継続して使用できる。

## 11.1 提案手法の概要と記号

目的は固定されたSparsePCGCの前処理として整数Voxelを編集し、物理レートと復号幾何品質の両方を改善することである。

|記号|定義|
|---|---|
|P|入力のOriginal点群。品質評価の参照GT|
|c|Voxel幅を含む符号化条件|
|X=Q_c(P)|量子化・重複除去後の未編集整数Voxel集合|
|a、b|基本編集と後続多重解像度編集の行動|
|T_a、T_b|それぞれの疎な削除/追加Plan|
|C|最大2件の後続完成候補集合。Keepは別途基準候補として保持|
|Y|合成PlanをXへ一回適用した最終編集点群|
|P_hat(Y;c)|固定CodecでYを符号化・復号した点群|
|theta_1、theta_2、phi|基本方策、後続提案Actor、Scorerのパラメータ|
|B(Y;c)|主streamと必要な付加情報の物理総bits|
|q_m(Y;c)|Original Pに対する復号PSNR。mはD1またはD2|
|R_m(q)|未編集9点曲線から補間した同品質の符号量|

旧Route10から引き継ぐ技術は階層Voxel編集、Count、局所/分散編集、Merge/Restore、Native符号量、直接SRである。新試験版の変更は、後段2候補処理の共有、最終RDを中心とした学習、更新制御と監視であり、新しいCodecや編集Familyの発明ではない。研究上の新規性は論文全体の先行研究比較で別途論証する必要がある。

## 11.2 全体フロー

```text
P → Q_c → Xと不変の空間インデックス
  → 継承した観測/Root/基本編集判断 → T_a
  → XとT_aによる占有・局所構造のOverlay
  → 後続Actorで最大2件の候補を生成
  → Native/SRプレビュー特徴 → Scorer → Keepを含む採択
  → T_aと採択されたT_bを合成 → XからYを一回出力
  → SparsePCGC → 復号点群
```

学習専用の後続処理はOriginal PとのMPEG測定、実測教師・Advantage作成、Backward、Optimizerである。推論ではGT品質による候補再選択を行わない。評価コマンドは選択確定後にGT品質を測定する。

内部では複数の条件付き判断、Root全点プレビュー、Prune観測モデル内部の全座標生成、完成候補のCodecプレビューが残る。最終Planの適用一回と、内部処理一回を混同しない。実装：`first_planner.first_forward`、`projected.Space`、`shared_policy.proposals/select/completed_plan`。

## 11.3 Network構造とパラメータ

全Networkの実際の`repr`と集計は、実験フォルダ`model_receipt/networks.json`に保存した。下表の学習可能数は共同学習を設定した場合であり、freeze対照では減る。各Stepで全パラメータに非ゼロ勾配が付くことを意味しない。

|モジュール|入出力・構造|全体/共同学習対象|
|---|---|---:|
|観測Network|未編集座標と固定Native context→原子編集。継承Encoderと編集ヘッド|625,792 / 29,135|
|Root|標準化context68＋action11→79→48 SiLU→48 SiLU→1。extra12、構造41を48次元へ加算|9,505 / 9,505|
|分散Prune|24→24 Tanh→2、候補価値|650 / 650|
|Fine|43→32 SiLU→2、細幅候補価値|1,474 / 1,474|
|Top|52→24 SiLU→2、基本候補比較|1,322 / 1,322|
|局所Actor|context8→24 SiLU。Family7、Amount(32→20 SiLU→1)、Where(44→24 SiLU→1)、配置44→12|2,717 / 2,717|
|Selector|72→16 SiLU→2、基本編集候補利得|1,202 / 1,202|
|後続Actor|19→24 Tanh→6、各条件付き判断の候補logit|630 / 630|
|Scorer|19＋4→24 Tanh→2、D1/D2予測利得|626 / 626|

観測Encoder等596,657パラメータは凍結される。Rootの一部には互換性のため保持され、Root判断では参照されない枝もある。使用されない重みを更新するための人工損失は加えていない。入力のmean/scaleなどのbufferはパラメータ数に含めない。

初期化は保護されたRoute10第2段CheckpointとFoundation/Selector/observations_42の全依存重みによる厳密ロード。初期重みを劣化させて学習曲線を作る処理はない。`shared_run`のOptimizer設定、`integrated_policy.Models`、`route11.inherited_policy.Models`、`models/route6/model.py:configure_finetuning`を参照。

## 11.4 構造特徴

Rootは保存済みmean/scaleでcontextを標準化し、scale下限0.05、extra下限1e−4、範囲[−6,6]を使用する。action、構造ベクトルは旧実装の尺度を維持する（`models/route9/policy.py:EditingPolicy.forward`）。

分散Pruneの24次元は局所被覆特徴12と、削除セル数log1p/5、削除質量log1p/8、単一点セル率、Native事前確率の平均/標準偏差、空間分散/extent、共有親率、log(幅/近傍中央値)、log1p(bits)/12、補償Add割合、分散配置フラグ2から構成する（`route9_joint/value.py:features`）。

Fine43次元は24次元の基礎特徴、質量/16・最大質量/64・正規化中心3・面近傍/6・26近傍/26・リスク/8、基本Planとの差分4、variant one-hotからなる（`route9_precision/edits.py:encode`）。Top52次元はこれに基づく基本との差分、代理目的差、配置統計差、幅−1.5を連結する（`route9_toprefine/candidates.py:encode`）。Selector72次元は既存候補特徴と、失う/回復するセルの被覆・Native NLL・近傍・兄弟占有・質量など18次元を連結する（`route9_selector/candidates.py:ViewFeatures.local/vectors`）。これら全座標ごとの低次元展開は旧関数をそのまま使用し、意味や並びを変更していない。

後続19次元の明示的な並びは次の通り。

|index|意味と正規化|
|---|---|
|0|Scale / 6|
|1|Restore indicator|
|2|log1p(局所被覆代理量)|
|3|移送距離 / 16|
|4|Amount / 4|
|5–7|Source座標を編集後の境界/extentで正規化|
|8–10|Destinationの同じ正規化|
|11|log(Voxel幅)|
|12|log1p(基本bits) / 12|
|13|Keep indicator|
|14|Plan内深さ / 4|
|15|Placement / 3|
|16|log1p(N0) / 14|
|17|実削除X0数 / 8|
|18|成功Sourceへの近接（使用する場合だけ）|

`projected.Space`は元入力とPlanからセル内点・X1/X2参照数・親子関係・最近傍距離を更新する。大きい削除集合ではsurvivor KDTreeも使い、全域インデックスが常に不要という意味ではない。構造特徴自体にGT品質ラベルは入れない。

SR幾何4次元は、基準未編集ではなく**現在の基本Planの整数点群**を参照する双方向最近傍誤差、距離しきい値超過率、局所法線方向残差の代理値。最大4,096点の決定的サンプルを使い、候補前後の `100 log((after+1)/(before+1))` を入力する。これはOriginal GTに対するMPEG D1/D2そのものではない（`route10/preview.py:geometry`、`route11/runtime.py:measured_features`）。

SOPA確定長は実際のCDFに基づく決定的な符号長計算であり、Scorerによるレートの再予測とは区別する。推論時のプレビューはGT品質を測って選ぶ完全Actual RDOではない。CPU診断では同一CPU CodecのNative結果からプレビュー特徴を作り、hybrid本経路とは計測コストが異なる。

## 11.5 行動候補提案

初段は継承したRootのStop/StartGT/StartPrune/Count、分散Prune、Fine、局所的なgrow/trim/exchange/repair/spread/add等を、その既存の合法化規則の下で利用する。基本候補のshortlistには既存の固定近傍も残る。全ての座標を自由生成するNetworkではない。

後続は条件付きFamily（Merge/Restore）→Scale→Source→Destination→Amount→Placement。旧範囲のAmount 1/2/4、互換性・衝突判定を維持する。Family/Where/Amount等の重みが変わることで提案内容は変化するが、固定の合法空間を外へ拡張する学習ではない。

各条件付き選択の分布は既存Actorに従い

\[p_h(i)=(1-\epsilon)\operatorname{softmax}_i((f_{\theta,h}(x_i)+r(x_i))/T)+\epsilon/|S_h|.\]

rは旧実装のScale/被覆/距離/Keep/成功近接の固定prior。候補2件目では最初のSourceをbanする。Native等価候補は同じIDに統合するが、探索時に標本化した潜在trajectoryのlog probabilityは棄却分も保持する。推論および探索率0ではgreedyを使う。`shared_policy.proposals`は旧`route10.evaluation.candidates`と同じ2枠・順序・タイブレークを使う。

初段の標本化は旧実装の条件付き分布を引き継ぐ。探索率0で決定的経路へ切り替えるが、非ゼロ探索時のFine近傍等には旧コード内の分岐がある。初段まで完全に単一の候補実装へ書き換えたとは主張しない。

例：X={0,1,2}（各値は簡略化したVoxel座標）に対しPruneはD={1}、AddはA={3}。SwapはD={1},A={3}。Mergeは複数の整数X0を別の合法セルへ移送して上位親の占有を減らす。Countは既存補正アルゴリズムでN0/N1に整合するX0集合へ実現し、単にside headerだけを書き換えない。

## 11.6 価値推定と選択

Scorerの出力は2軸の予測利得 \(\hat g_m\)。`route10.preview.Scorer`は確定レート差と幾何代理の固定部分に、学習残差を加える。

\[s_j=\min_m\hat g_{jm},\qquad k^*=\begin{cases}\arg\max_j s_j&\max_j s_j>0\\0&\text{otherwise}.\end{cases}\]

0はKeep（基本Planの維持）。同点の順序と閾値0は旧推論を維持する。訓練時だけ探索混合

\[\mu(k|C)=(1-\epsilon)\mathbf1[k=k^*]+\epsilon/(|C|+1)\]

でKeepを含む同じ集合から選ぶ。標本化分布・選択確率・greedyからの逸脱をログに残す。greedy枝も選べるため、実行された標本が探索枝から来たかは周辺分布だけから一意には復元しない。

この選択はargmaxを含み、Scorerに方策勾配を直接通していない。Scorerは実測した2軸利得の回帰と候補間比較で補助学習する。状態価値CriticやActor-CriticのCriticとは説明しない。

## 11.7 Plan合成と最終編集

\[D=(D_a\setminus A_b)\cup(D_b\setminus A_a),\quad A=(A_a\setminus D_b)\cup(A_b\setminus D_a),\quad Y=(X\setminus D)\cup A.\]

第1段Add→第2段Prune、第1段Prune→第2段Restoreを相殺し、仮想的な存在/非存在を検査する。重複は整数集合として正準化する。X1以上は床除算による占有集合、N0=|Y|、N1=|unique(floor(Y/2))|で計算する。Codecへのordered X2はNative順序も含めて別途確認する。`plan.Plan.then/apply`と`shared_policy.completed_plan`を使用し、複数候補のうち選択されたIDからPlanを特定する。以前の「compiledが一件」という仮定は使わない。

## 11.8 最適化問題

### 研究目的・実測値・更新損失・最終指標の区別

研究目的は \(\min_\theta E[u(Y)]\)。各Stepで測定する値u、勾配推定器の実装損失、全9点のBD-rateは異なる量である。

範囲内での圧縮項と品質項は

\[\ell_{com}=\ln(B(Y)/B(X)),\quad \ell_{geom,m}=-\ln(R_m(q_m(Y))/B(X)),\quad c_m=\ell_{com}+\ell_{geom,m}.\]

品質改善が同品質基準レートを増やせば品質項は負になる。符号量削減も負になる。B(X)は既存実装が参照する未編集条件の物理bitsであり、非単調曲線でR_m(q_m(X))と常に厳密一致するという仮定は置かない。

\[u(c)=\tfrac12\operatorname{mean}_m c_m+\tfrac12\max_m c_m.\]

MPEG品質は常にOriginal Pと復号点群を比較し、主stream/side合計と同じOriginal点数のbppを用いる。補間範囲外はPCHIP参照曲線の端へcensorし、下側には0.10×PSNR不足を加える。不成立時は0.5×MSE比へfallbackしstatusで区別する。厳密な同品質レート差でない行もログから削除しない。

### 方策勾配

基本Planのコストをu_a、選択された最終コストをu_fとする。試験パラメータwに対しs_1=w u_a+(1−w)u_f、後段信号s_2=u_f。既定w=0だが、優越性が実測確認された設定ではない。w=0.75/0.5/0.25/0を比較可能にした。

\[L_{PG1}=(s_1-b_1)\sum_t\ln\pi_1(a_t|h_t),\quad L_{PG2}=(u_f-b_2)\sum_{j,t}\ln\pi_2(b_{jt}|h_{jt}).\]

bは同じ状態の過去信号のEMA（0.9旧＋0.1現）、現標本で更新する前の値を使用する。初見のb=0はActual比較候補ではなく行動非依存の制御変量。負のuが大きいほど報酬r=−uは大きい。後段2候補の標本と棄却/重複も潜在行動列へ含める。過去経験をオフポリシーPGへ無補正で流用しない。

観測モデルは共同Add/Prune/Adjust確率を返す一方で実際に抽出されるのはPruneである。条件付き依存を壊す危険があるため、今回その項を勝手に削除していない。周辺化による分散低減は未完了課題。Scorerのgreedy分岐によるパラメータ依存境界を直接微分できるわけでもなく、全Networkの厳密な一つの滑らかな最終目的勾配とは主張しない。

### Scorer補助損失

実測済みの候補ごとに \(g_{jm}=-100(c_{jm}-c_{am})\) を教師とする。

\[L_{value}=\operatorname{SmoothL1}(\hat g,g),\quad L_{pair}=\operatorname{mean}_{g_i^{min}>g_j^{min}}\min(2,g_i^{min}-g_j^{min})\operatorname{softplus}(s_j-s_i).\]

Keepの真値・予測値は0。悪化候補も教師に含める。測定していない候補へ値を補完しない。今回のpairは同じStep・同じAnchorの実測集合に限定し、旧Anchorの順位を新状態へ流用しない。経験ArchiveはAnchorハッシュ・絶対Actual値付きで保存するが、過去経験を学習へ再利用する機構はこの試験版ではまだ実装していない。

\[L_{update}=L_{PG1}+L_{PG2}+0.15L_{value}+0.04L_{pair}+0.1D_{KL}(\pi_{Root,0}\Vert\pi_{Root}).\]

`--replay`という互換的な引数名がpair重みを指定するが、本試験版で「過去Replayを学習している」とは説明しない。Entropyは監視値であり、この式へEntropyボーナスは加えない。Root以外の全方策KL制約も未実装。後段Actorの条件付きKLは同じ保存特徴で更新前後を測る監視値である。

AdamWは段別、weight_decay=0。初段LR 5e−7、後段5e−5、観測倍率0.1が既定。`--clip-mode module`では初段の一つの大きい勾配が他の初段ヘッドを一括で縮めない。対照のstage方式も残す。Backward・pre/post勾配norm/RMS/最大/平均絶対値・L2/相対更新を記録する。非微分Codecから直接勾配を伝播せず、実測値をdetachしたPG係数と価値教師に変換する。

## 11.9 訓練・推論アルゴリズム

```text
継承重みを厳密ロードし、初期Checkpointを保存
各Step:
  train分割から入力と幅を決定的に選ぶ
  予定Step数に基づいてepsilon/T/LR倍率を決める
  基本方策でPlan生成（必要な更新頻度で観測行動も標本化）
  Overlayから共有proposalsを2枠生成
  共有Scorerとselectで候補/Keepを選ぶ
  学習対象がある場合、基本と各候補をActual評価
  合成Planを一回適用し、測定入力との一致を確認
  RD・過去EMAとの差・PG・価値/順位・Root KLを計算
  Backward → clip → AdamW
  EMA/Archive/RNGを保存し、CSVと生ログをflush
  Episode終了時: PNGを検証してatomic更新、Episode Checkpoint
  指定間隔: RNG/モードを保護した探索なしValidation → best判定
```

```text
推論:
  同じ量子化・継承基本方策・Overlayを実行
  proposals(epsilon=0)で最大2件、select(epsilon=0)で正の最大min利得を選ぶ
  基本と採択されたPlanを合成して一回出力
  SparsePCGCで符号化・復号
  評価時のみOriginal GTと測定（候補選択には戻さない）
```

訓練日程は20/50/80%境界で0.45/0.26/0.15/0.08、T=1.35/1.10/0.90/0.80。短期でも最終Phaseへ到達するよう分母を予定Step数−1とする。再開は保存した予定長を維持する。探索率低下だけの効果は重み固定対照と分ける必要がある。

モデル/Optimizer/Python・NumPy・Torch・初期化済みCUDA RNG/Archive/履歴/EMA/最良値を保存する。明示的Schedulerオブジェクトはなく、Stepと保存horizonから日程を再構成する。データ選択も保存seedとStepで再構成する。

## 11.10 図と実装対応

図は試験経路の処理を表し、性能改善を証明する図ではない。PNGとSVGを保存した。再生成は `python -B -m experiments.route12.paper_figures`。

|図|PNG / SVG|
|---|---|
|全体|[PNG](figures/route12_shared/01_overview.png) / [SVG](figures/route12_shared/01_overview.svg)|
|内部Network|[PNG](figures/route12_shared/02_network.png) / [SVG](figures/route12_shared/02_network.svg)|
|特徴|[PNG](figures/route12_shared/03_features.png) / [SVG](figures/route12_shared/03_features.svg)|
|提案|[PNG](figures/route12_shared/04_proposal.png) / [SVG](figures/route12_shared/04_proposal.svg)|
|選択|[PNG](figures/route12_shared/05_selection.png) / [SVG](figures/route12_shared/05_selection.svg)|
|合成|[PNG](figures/route12_shared/06_composition.png) / [SVG](figures/route12_shared/06_composition.svg)|
|学習|[PNG](figures/route12_shared/07_learning.png) / [SVG](figures/route12_shared/07_learning.svg)|
|学習/推論|[PNG](figures/route12_shared/08_train_infer.png) / [SVG](figures/route12_shared/08_train_infer.svg)|

## 実装参照

- `experiments/route12/shared_policy.py:proposals/select/Models`：後段共通経路。
- `shared_training.py:update`：現行試験目的・二候補Actual・clip・更新監視。
- `shared_run.py:main/train/evaluate/checkpoint`：起動設定、Validation、Checkpoint。
- `validation_guard.py:preserve`：RNGとモード復元、パラメータ/buffer不変検査。
- `safe_monitor.py:png/render`：Agg、Pillow検証、atomic replace、CSV再生成。
- `first_planner.py`、`planning_input.py`、`projected.py`、`plan.py`：既存の基本判断、特徴、Plan。
- `cpu_diagnostic.py`：独立CPU契約・CPU9点基準曲線。正式hybrid評価と混同しない。

未知系列での有効性、旧性能の非劣化、全受入条件の完了は、別途Actual評価が必要である。本資料をそのまま「完成して実証済みの最終手法」として論文へ転記しないこと。

## 追加対照：終端採択の期待値化と条件付きBaseline

`--credit-estimator expected`では、Keepと最大2候補のActualを全て測定した場合に限り

\[\bar u=\sum_{k=0}^{|C|}\mu(k|C)u_k\]

をPG係数に使う。実際に標本化して出力した点群のRDは引き続き`measured_rd`へ記録し、\(\bar u\)は`expected_selection_rd`へ別記録する。これは予測RDへの置換ではなく、同じ実測集合上で最後の採択乱数を周辺化するRao–Blackwell化である。追加Actualを要求せず、提案列を固定した条件下で選択乱数による勾配分散を低減する。全勾配の経験的分散やBD-rateが必ず改善するとは主張しない。`terminal_cost_variance`は条件付き採択コストの分散を表す。

`--second-baseline anchor`では後段の信号を\(\bar u-u_a\)（sampled方式なら\(u_f-u_a\)）とし、その過去EMAとの差を使用する。基本Plan実現後の状態で、\(u_a\)は後段Actorパラメータから独立であるため、この減算は後段PGの妥当な状態Baselineとなる。初段と後段がパラメータを共有しない現構成を前提とする。初段PGから現在の基本コストを同様に引くことは、初段行動依存Baselineになるため行っていない。

既定は互換性のため`sampled/state`。`expected/anchor`は数学的な改善仮説を検証する独立対照であり、正式な性能改善が確認された既定値ではない。最適化信号の改善とBD-rate改善の実証は分けて扱う。

## MPEG測定・データ分割の補足

`experiments/route9/cached_metric.py:CachedMetric`が、Original GTの`metric_gt.ply`をfileA、最終復号点群をfileB、Original GTに対応した`metric_normals.ply`をinputNormとして呼び出す。singlePass=0、dropdups=2、neighborsProc=1、averageNormals=1、固定resolution/metricバイナリ/法線hashを保持する。bpp分母はOriginal点数であり、編集後N0ではない。

9系列はtrain={loot,redandblack,david}、calibration={andrew,phil}、internal={longdress,soldier,ricardo,sarah}に分かれる。固定/開発Validationのフレームは別名で登録される。今回の短期学習はtrainのloot/davidのみで、独立Testは使用しない。全9系列の評価コマンドを用意したことと、実際に全系列を評価したことは別である。

図の更新方法やモデル名が存在するだけで、有効性が確認された完成手法として掲載しない。原子行動の潜在変数、初段の条件分岐、未検証の汎化性能も論文の制約として記載する必要がある。

## 追加対照：探索の単位を明確化するstage方式

既定の`--exploration-mode conditional`では、各条件付き選択をsoftmaxと一様分布の混合から標本化する。このεは一様探索の割合であり、非greedy行動の総確率ではない。非ゼロεでsoftmax標本化が続くため、単純に「ε=0.08なら92%活用」と説明するのは不正確である。

`--exploration-mode stage`は追加の独立対照である。基本Planと後続候補集合について、それぞれ

\[z_s\sim\operatorname{Bernoulli}(\epsilon),\qquad
 \mu_\theta(z_s,a_s|h_s)=
 \begin{cases}(1-\epsilon)\delta_{g_\theta(h_s)}(a_s)&z_s=0,\\
 \epsilon\pi^{soft}_\theta(a_s|h_s,T)&z_s=1
 \end{cases}\]

を使う。gは旧推論と同じ、現在の重みによるgreedy処理。固定Teacherの出力ではない。探索枝では元の合法生成器を使い、Tを適用して標本化する。後続集合はどちらの枝でも最大2候補である。最終採択も同じ候補集合とKeepに対するgreedy/一様探索である。

探索枝のPGには、その枝で実際に標本化した条件付きlog probabilityを用いる。θに依存しない枝のBernoulli因子は勾配がゼロなので最適化式から省略し、枝自体はログへ記録する。greedy枝は整数編集とargmaxの領域内ではθに対して一定なのでPGを加えない。このため一部Iterationでは初段Optimizerの実行をスキップする。実行回数を`optimizer_step_calls`としてStep番号と別に記録する。Scorerの実測教師による学習はgreedy枝でも行える。

枝を潜在変数として保持するため、探索枝が偶然greedyと同じ編集を生成しても確率項を誤って捨てない。最終的な編集集合の周辺確率そのものを容易に計算できるとは主張しない。θがargmax境界を越える場所での滑らかな微分も保証しない。

この方式は探索率と活用率の意味を明確にするが、学習成果を自動的に改善する保証ではない。重み固定・同じstage日程の対照が必須である。conditional方式の以前の実験結果とstage方式の結果を混在させない。

## 入力・副生成物の保護

`shared_input.py`では、固定Codecの未編集入力descriptorを内容SHAで検証し、各Runの`observation_context/`へコピーする。Native提案のsidecarキャッシュもRun内に作られる。これは入力と凍結Codecにのみ依存するdescriptorであり、学習可能なNNの出力キャッシュではない。NNの重みが変わった場合の観測再計算は引き続き必要である。
