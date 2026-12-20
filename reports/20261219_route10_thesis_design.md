# 修士論文執筆用　Route10の実装・訓練・評価の照合

調査日 2026年12月19日（JST）。コードは Git `cc1af2f445cb636669258c5bc8543bd2d3ff7aed`。最新runの数値は、モデル・履歴・9点評価を対応付けられる **768 Step（Episode 48）** で固定した。起動中のプロセスと保存済み資料を読み取り、再符号化・追加訓練・テスト実行は行っていない。

**論文で最初に決めるべきなのは、どのCheckpointの成績を本文に載せるかである。** 保存済みの固定・開発ValidationでRoute9を両軸改善したのは、6ヘッドの条件付きActorと、直接SRを特徴に使う採点器を持つ**標準Route10の16更新研究モデル**である。現在訓練中の**完成Plan版**は、完成候補を順位付けする1出力Actorと確定レート付き採点器を持ち、Actualを教師とした順位学習・回帰で訓練する。両者は重み形式、候補選択、損失関数が異なる。既存の正式評価値を掲載する場合は標準Route10を本文の手法とし、完成Plan版は別実験として示す。完成Plan版を本文の手法にする場合は、その版の測定結果と評価範囲を記す。

## 1. 使用中のNetworkの特定

| 系統 | 実行経路・構成 | Checkpointと評価の位置付け |
|---|---|---|
| 公開基準 Route9 | Actor64＋採点器64。Route10では凍結した開始Planを供給する | 固定Akima D1/D2 −3.334535%／−3.975408%、開発 −3.467182%／−4.339662% |
| 標準Route10 | `train.py --test_route 10`。`run.main` → `Learner.update`。標準既定は `hybrid`、`legacy`、16 Step/Episode | 保護済み `route10_000016.pth` はこの系統。内部分割で得た `best_research.pth`（8更新版）とも別 |
| 完成Plan版 | `train.py --test_route 10 --plan-policy`。`run.main` → `plan_run.main` → `train`。`PlanNet` を新規初期化 | 最新run `220204_route10_hrjwvwwn` が使用。標準Route10重みを読み込む分岐はない。内部評価を保存するが、自動の最良選定・正式採用は実装外 |

実際の起動コマンドをPID 1902676、保存設定、`episode_0048.pth` 内の設定で照合した。

```bash
python train.py --test_route 10 --plan-policy --objective plan_pair \
  --reference-gain --exact-rate --native-backend cpu --exploration 0.85 \
  --episodes 512 --steps-per-episode 16 --schedule-steps 8192 --validate-every 2
```

最新runは `route10-plan-v1`、`expanded`、seed 247、学習率0.003、訓練幅2.25と3.0、成功近傍優先あり、単独Add/Pruneなし、過去の実測教師のインポートなし。評価間隔は32 Step。現在のソースで完成Plan版を新規起動する場合の既定は100 Step/Episodeだが、今回のログ・図・Checkpointを解釈するときは保存設定の16を使う。標準Route10の16更新研究モデルは8 Step/Episode、幅3.0、seed 247、`hybrid`、初期学習率0.008、初期探索率0.45、4 Stepごとの追加順位標本。旧設定ファイルに `curriculum` キーがなく、`Learner.update` のフォールバックが `legacy` になる。 [起動分岐 train.py](/home/maejima/MasterEx/myNet/train.py:27) · [run.main](/home/maejima/MasterEx/myNet/experiments/route10/run.py:157) · [plan_run.main](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:431) · [最新runの設定](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/config.json) · [16更新研究モデルの設定](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified/config.json)

| 照合した重み | SHA-256 |
|---|---|
| 公開Route9 Actor64エクスポート | `a6a933458874dc59b8e9c14245b34844726e8d8e653c36ceb9f1d90fb5148def` |
| 公開Route9 採点器64エクスポート | `d1e9e9f80f8eb9e1396cf563f441ac85cf72c0c29edd1b6bfcea9458a1e430d8` |
| 保護済み標準Route10・16更新 | `d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232` |
| 最新runの初期重み | `ed466cefd171657d88219bc0d1f18f827692db34b2a7b9e301ceb4a85c55d130` |
| 最新runの768 Step重み | `fa59d41198df263a3e6619c56cadcc9d8b2b5252dc75ecf427fc1ab0e0b7f0d8` |

最新runに保存済みのRoot、分散Prune、Fine、`top_existing`、Native SOPA/SR/AEのSHA-256を保護台帳に照合した。標準Route10 Checkpointには`actor`・`scorer`が分かれて保存される。完成Plan版は`model`内に両者を保存し、`config`・`optimizer`・標本抽出用`rng`・`history`・`archive`を持つ。 [凍結Route9の署名検証](/home/maejima/MasterEx/myNet/experiments/route9_best/release.py:8) · [凍結依存のSHA-256台帳](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/protected/hashes.json) · [保護済みRoute10の評価台帳](/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/manifest.json) · [完成Planの保存実装](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:709)

## 2. 提案手法の全体構成

```text
入力点群 + 評価で指定するVoxel Size q
  → 整数量子化・重複除去
  → 凍結Route9のRoot・最終Plan（登録フレームでは保存済みの整数集合を読む）
  → Anchorの整数X0、Rootの参照X0、Anchorの総bits・原点
  → X2占有・上位親・局所被覆から合法な移送候補を構築
  → 完成Plan版   固定手順で完成Plan集合を構築 → 1出力Actor → 編集候補上位2件
     標準Route10   6ヘッドActorで合法な移送を順に選択・結合 → 最大2候補
  → SOPA確定物理長 ［標準Route10では直接SRによる幾何4特徴も取得］
  → 二軸採点 → Keepまたは編集済みX0を決定
  → SparsePCGC AE=0・SR=2で主stream＋sideを書き出す
  → 既存DecoderでSOPA復号、2段SR、原点・スケールを戻して点群復元
```

**参照データの区別。** Original GTはソース点群で、正式品質測定の参照。Rootは凍結した初段の結果で、移送先の占有支持や局所幾何の参照。Anchorは凍結Route9の最終編集結果で、追加編集の初期状態兼Keep。登録した研究系列では保存済み `baseline.json` を、固定・開発ではRoute9の保存済み `final` と `root` を使う。未キャッシュの登録形状に対する経路では、`Foundation.setup` と署名確認済みの`Selector.choose`から構成する。Foundation内のRoot、Prune、Fine、Topは`eval().requires_grad_(False)`で凍結。42.pthは未キャッシュ入力でPrune観測を作る側の凍結依存。Native SOPAとSRも固定される。新しいOptimizerで更新するのは下表のActorと採点器だけで、凍結モデルの学習可能パラメータ数はこの訓練では0。 [Corpus.base/state](/home/maejima/MasterEx/myNet/experiments/route10/data.py:117) · [Foundation](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:106) · [anchors](/home/maejima/MasterEx/myNet/experiments/route9_rd_explore/run.py:77) · [凍結Selector](/home/maejima/MasterEx/myNet/experiments/route9_selector/evaluate.py:34)

| モジュール | 入力と動作 | 出力 | 更新パラメータ |
|---|---|---|---:|
| 完成Plan Actor | 19特徴 → Linear 24 → Tanh → Linear 1 | 完成Planごとの生の順位logit | 505 |
| 完成Plan採点器（最新） | 19特徴と確定レート差1個 → Linear 24 → Tanh → Linear 2。Keep参照差と確定レート補正を適用 | D1・D2各軸の等品質利得の予測 | 554 |
| 完成Plan採点器（`--exact-rate`省略時） | 19特徴 → Linear 24 → Tanh → Linear 2 | 二軸利得の予測 | 530 |
| 標準Route10 Actor | 19特徴 → 共有 Linear 24 → Tanh → Linear 6。各選択段階に対応する1出力を使用 | Family・Scale・Source・Destination・Amount・Placementの条件付きlogit | 630 |
| 標準Route10採点器 | 19構造特徴＋直接SR幾何4特徴 → Linear 24 → Tanh → Linear 2。確定レートと固定幾何項を別途加える | D1・D2各軸の等品質利得の予測 | 626 |
| 合法候補生成・特徴抽出 | 整数集合、上位親、空間近傍、Root支持、量子化幅 | 合法な部分移送、完成Planまたは段階ごとの選択肢 | 0 |
| 確定レート・Native・直接SR | X0からX2・N0/N1と符号化文脈を再計算 | 物理長、復号座標など。直接SRは標準Route10で候補特徴に使用 | 0 |

最新完成Plan版は合計 **1,059**、標準Route10は **1,256**。Linearのbiasを含め、Checkpointのテンソル形状で確認。完成Plan ActorはSOPAの内部Sparse Tensorを直接取り込まない。最新採点器には集約した確定レート差を1実数として与える。 [PlanNet](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:142) · [標準Actor](/home/maejima/MasterEx/myNet/experiments/route10/proposal.py:23) · [標準Scorer](/home/maejima/MasterEx/myNet/experiments/route10/preview.py:43)

19特徴の内訳を下表に示す。位置はX2インデックスを4倍した整数X0座標を、Anchorの軸別BBoxの最小値と幅（最低1）で正規化する。完成Planの特徴は構成移送のベクトルの算術平均。［14］は完成Planで0、［18］は最新runで0。Keep専用ベクトルには幅・Anchor bits・点数とKeep表示が残る。幅1.75未満の例外は全ゼロのKeepのみ。

| 添字（0始まり） | 内容 |
|---|---|
| 0–4 | 編集階層÷6、restoreの指示値、`log(1+max(0, 被覆費用))`、移送距離÷16、移送数÷4 |
| 5–10 | 移送元と移送先の正規化3次元位置 |
| 11–13 | `log(q)`、`log(1+Anchor総bits)/12`、Keep指示値 |
| 14–18 | 組み立て済みの移送数÷4、Placement番号÷3、`log(1+AnchorのN0)/14`、当該移送の削除X0数÷8、予備項（単独編集の符号、または標準版の探索時の近傍優先） |

最新の19特徴に、GT法線、MPEG品質、明示的なX3子mask、候補の直接SR誤差は入らない。親占有と局所被覆は合法性・候補生成や、この表の階層・被覆費用等を介して利用する。 [Space.vector/layouts](/home/maejima/MasterEx/myNet/experiments/route10/proposal.py:104) · [make_bank](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:55) · [幅によるバンク制限](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:159)

## 3. 行動候補生成とVoxel編集

対象フレームの整数グリッドを \(X_0=\operatorname{unique}(\operatorname{round}(P/q))\)、階層 \(X_\ell=\{\lfloor x/2^\ell\rfloor:x\in X_0\}\) と書く。演算は各座標軸に適用する。これは編集側で使う階層座標。Nativeは原点を差し引いた座標から符号化し、sideの原点と幅で物理座標を復元する。幅は実験から与え、Policyは編集内容を学習する。 [quantize_original](/home/maejima/MasterEx/myNet/utils/bdrate/grid_route.py:38) · [Nativeの原点・ダウンサンプル](/home/maejima/MasterEx/myNet/experiments/route9/native_compact.py:24)

| 操作 | 最新完成Plan版での扱い | 標準・先行経路での扱い |
|---|---|---|
| Keep | 既存Anchorを返す。訓練で直接標本化でき、推論で採択候補の予測が正にならないときにも選ぶ | 標準Route10も同じ参照を持つ |
| merge | 移送元のX2内のX0を全削除し、すでに占有する別のX2内でX1に空きのある位置へ同数を追加。1移送あたりX2占有が1減る | 標準版でも有効 |
| restore | 同じ移送だが、行き先はRootで支持される空きX2。元X2を消して別X2を活性化するSwap相当 | 標準版でも有効 |
| 親削減 | 移送元X2が対象親の唯一の占有X2なら、その親を空にできる。移送先の配置により上位階層全体の純減は変わる | 標準`legacy`の候補はX3～X6。完成Planの`expanded`はX2～X7 |
| 単独Add／Prune | `--standalone-edits`で有効。純Pruneは合法移送の削除側、純Addはrestoreの追加側を1件使う。最新runは無効 | 別の短期診断で使用。標準Route10の独立した行動種類にはない |
| Count・Fine・Stop | Route10追加段に対応する独立候補はない。Keepが終了・追加編集なしの役割 | 凍結RootにはStartGT／StartPrune／Countの経路がある。FineやStopは先行Route9依存側の操作・モデルとして区別する |
| Global Scaling | 未使用。9種類の幅は評価外部条件 | 標準Route10の選択にも含めない |

移送元 \(s\in X_2\) の削除集合を \(R_s=\{x\in X_0:\lfloor x/4\rfloor=s\}\)、行き先を \(d\in\mathbb Z^3\) とすると、追加は \(A_{s,d}=\{x+4(d-s):x\in R_s\}\)。複数移送のPlan \(p\) は \(X_0'=(X_0\setminus\bigcup R_s)\cup\bigcup A_{s,d}\) を一括で作る。AmountはX2移送の**件数** \(1,2,4\)。費用は \(C(p)=\sum_i(|R_i|+|A_i|)\)。最新`expanded`の各移送元は最大8 X0点なので最大4移送は最大64個の追加・削除を合わせた費用で、全点数に対する比率制御はない。主な合法条件を以下に示す。

1. X2～X7の各階層で、その親に占有X2が1つだけの移送元を識別。削除点が全体BBoxの端を構成する候補を除く。軽量36件と乱数候補最大76件を合わせ、異なる空間を残す。
2. 既占有X2の近傍36件またはRoot支持付きの空きX2の近傍32件から調べる。restoreの空きX2はAnchorに占有するX3の子から探す。生成時に別の対象階層の親、L∞距離 \(\min(\max(4,3\cdot2^{\ell-2}),16)\) 以内、BBox内、移送先のX1が未占有という条件を確認する。
3. Root点の被覆費用 \(c\)、追加点のRootへの最近傍二乗距離平均 \(o\)、移送距離から \(\rho=(0.60c+0.65o+0.07\|d-s\|^2)/16\) を計算する。\(c\) は移送元周辺の代替被覆と移送された点による被覆の小さい方を代理に使う。費用上位2件、遠方1件、残りから乱数最大3件を残す。`Placement` は同一受け皿X3内の別X2を選ぶ。追加点のX0オフセットを任意に変える処理とは区別する。
4. Familyと階層それぞれについて、各軸を4分割した空間区画の先頭から最大8開始候補と費用最小1候補を使う。1・2・4移送を、同じFamily・階層の互換候補と組み合わせる。共有X3親があるものや、削除元の親を別移送が受け皿に使う組合せを弾く。指定件数に達しなければ完成候補から外す。これは単一初期状態からの事前組立て。各移送後に観測・再計画する逐次Policyは最新runに含まれない。
5. X0適用時は削除対象の存在、追加座標の事前非占有、操作間重複を検査。Native実測時に原点・幅、保存N0/N1、復号入力のX2集合も照合する。Plan内の順序を無視して移送元X2集合をキーにし、restoreでは追加先X2集合もキーに含める。merge先の違いだけではX2と保存点数が同じなので統合する。完成Plan版のバンクで採用するのはこの等価性キー。全候補をNativeで符号化して等価性を調べる処理はない。標準Route10では適用後のX2集合、N0/N1、原点から状態内で重複を除く。

N0とN1は \(|X_0|,|X_1|\)。移送がX1の空きに着地し、X2を単位として内部相対オフセットを保つため、merge/restoreではともに一定である。**X1の集合は変わり得る。** 最新runにはN0/N1の独立探索、移送後のCount補正、N0/N1比を出力するヘッドはいずれもない。単独編集のオプションでは編集で生じた実N0/N1を使う。 [expanded_pool](/home/maejima/MasterEx/myNet/experiments/route10/expanded.py:15) · [Space.layouts/compatible](/home/maejima/MasterEx/myNet/experiments/route10/proposal.py:141) · [Plan.identity/make_bank](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:24) · [X0適用](/home/maejima/MasterEx/myNet/experiments/route9_patch_rd/patch.py:196) · [Native照合](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:180) · [先行RootのCount適用](/home/maejima/MasterEx/myNet/experiments/route9/fast_environment.py:98)

**座標例。** BBoxを保つ別の端点がある場面で、元X2 \(s=(2,1,1)\) にX0点 \((8,4,4),(9,4,4)\) があり、行き先X2 \(d=(4,1,1)\) には \((18,4,4)\) があるとする。mergeでは元の2点を削除し、\((16,4,4),(17,4,4)\) を追加する。追加先X1 \((8,2,2)\) は既存点のX1 \((9,2,2)\) と異なる。N0、N1を保ちながら元X2が消え、そこがX3 \((1,0,0)\) の唯一の占有X2ならこのX3親も空になる。restoreなら、例として同じ移送をRootに支持された空きX2 \((5,1,1)\) へ行い、\((20,4,4),(21,4,4)\) を追加する。X2の総数は一定で、集合が変わる。例の各操作の実X0費用は4。親が減る場合も、SOPAのContextが変わるためレート改善は測定・予測で確認する。

**候補生成の学習範囲。** 完成Planバンクは、同じ入力・幅・seedなら重みを変えても同じ幾何候補を作る。訓練で変わるのは、バンクに含まれる位置・Amount・配置の組合せを提案する確率と上位2枠。学習後にActorがバンク外の座標を生成する仕組みはない。標準Route10では6段の条件付き選択が変わるので、同じ合法な単位移送表から新しい組合せを構成できる。幾何的に探索できる単位移送の範囲は固定規則に従う。 [標準版の条件付き組立て](/home/maejima/MasterEx/myNet/experiments/route10/proposal.py:183)


## 4. 行動候補の評価と選択

### 完成Plan版の二段選択

候補 \(i\) の特徴を \(z_i\)、Keepの位置を \(i=0\) とする。Actor \(a_\theta(z_i)\) は1候補1実数のlogitを出す。訓練ではこのlogitの確率混合から**1候補を標本化し、そのまま**Actual測定する。推論では探索を無効にし、編集候補だけをActorのlogitで安定ソートして上位2件に絞る。採点器 \(h_\phi\) が予測するのは、以下の式で得るKeep相対のD1・D2別同品質レート利得。\(B_i\) は候補の総物理bits、\(B_A\) はAnchorの総物理bitsとする。

\[
\ell_i=100\ln\frac{B_i}{B_A},\quad \ell_0=0,\qquad
\widehat{\boldsymbol g}_i
 =h_\phi([z_i,\ell_i])-h_\phi([z_0,0])-\ell_i\boldsymbol 1_2 .
\]

訓練時は測定済みのbitsから \(\ell_i\) を作り、推論時は上位2件について確定長から作る。候補 \(i^\star=\arg\max_i\min_m\widehat g_{im}\) の値が**厳密に正**なら採択、それ以外はKeep。予測PSNRや未来の累積報酬を直接出力するヘッドはない。単一候補の実測利得を教師とする採点器であり、Actorに状態価値 \(V(s)\) やTD誤差を供給するActor–Critic方式のCriticには該当しない。標準版の採点器にも同じ区別を適用する。 [PlanNet.forward・choose](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:155) · [Plan評価時の確定長と採択](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:367)

### SOPA確定物理長

候補の整数集合から凍結SOPAの文脈を計算し直す。旧候補の占有確率を再利用して差分を見積もる方法と区別する。各符号化階層の8段について、Native順で占有予測を取り、float32の二値CDFを16-bitに単調化して32-bit算術区間を順に更新する。E1/E2およびE3で生じる出力ビットを数え、終端処理2ビットと段ごとのbyte丸めを含める。SOPA payloadのbyte列を保存せず長さを計数するため、NLLとは異なり整数CDF・終端・格納単位の効果が入る。

\[
B_{\mathrm{exact}}
 = B_{\mathrm{side}}+B_{\mathrm{coarse}}
   +32(L+2)+288L+\sum_{l=1}^{L}\sum_{s=1}^{8}B_{ls}.
\]

\(L\) はSOPA符号化階層数、\(B_{ls}\) は8段の各payloadのbyte丸め後bits、\(B_{\mathrm{coarse}}\) は最粗座標payload、後二つの定数項は外枠・階層内ヘッダ、\(B_{\mathrm{side}}=584\) bits（73 bytes）。ここでの8段は**各SOPA符号化階層内**の段数で、提案側のX2～X7という候補探索階層とは別。固定診断では測定済み全候補、9点評価では採択した結果の確定総bitsとActual物理bitsの不一致をエラーにする。確定長にSOPAの実行負荷はあるが、候補ごとのビットストリーム復号・MPEG品質評価を用いて再選択する手順はない。 [stage_bits・recompute](/home/maejima/MasterEx/myNet/experiments/route9_patch_rd/rate.py:11) · [rate_worker](/home/maejima/MasterEx/myNet/experiments/route10/rate_worker.py:15) · [完成Planの確定長の入口](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:136) · [固定診断の照合](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:247)

### 直接SRと双方向誤差はどの版で使うか

| 処理 | 標準Route10 | 最新完成Plan版 |
|---|---|---|
| 候補の直接SR | Native順のX2、保存N0/N1、原点、幅から、算術streamの復号経由を省いて凍結SRを実行 | 確定長workerは `direct_sr=False`。候補の採点入力に直接SR座標は使わない |
| 幾何特徴 | Anchorの編集済みX0を物理座標にした参照とSR点群から双方向の最近傍二乗距離、参照側で距離が \(q\) を超える割合、局所法線方向の二乗距離を取得 | 移送元の被覆や追加点のRoot近傍など**編集前後の整数集合の代理特徴**を使用 |
| MPEG D1・D2 | Actual評価の教師・指標 | 同じ。対称D1/D2から二軸の利得を作る。双方向MSEを別々に学習・出力する機構はなし |

標準版の幾何特徴は距離を \(q^2\) で正規化し、双方で最大4,096点を決定的にサンプルする。法線は参照X0近傍最大8点のPCA。候補の各成分 \(G_k\) をAnchor復号の成分 \(G_{A,k}\) と比較して \(\Delta G_k=100\ln[(1+G_k)/(1+G_{A,k})]\) を作る。採点は \(-\ell_i-\frac12\max_k\Delta G_k+h_\phi([z_i,\Delta\boldsymbol G])\)（最初の2項は両軸共通）。これは**推論可能な参照形状に対する代理特徴**。Original GTとの対称D1/D2やGT法線は候補採点に入らない。標準版は各段階をgreedyに選んだ第1候補を作り、同じ先頭Sourceを避けて第2候補を試し、実効重複を除く。どちらも標準採択閾値は最悪軸が正という条件。凍結Route9 Selectorの0.04マージンはAnchorを作る側であり、Route10の追加段の閾値ではない。 [標準直接SR geometry/features](/home/maejima/MasterEx/myNet/experiments/route10/preview.py:24) · [標準の推論候補と採択](/home/maejima/MasterEx/myNet/experiments/route10/evaluation.py:19) · [Route9 Selector](/home/maejima/MasterEx/myNet/experiments/route9_selector/evaluate.py:51)

## 5. 学習方法と損失関数

### 共通の実測教師と単一点での利得

Actualを行うときは整数 \(X_0'\) をAE=0・SR=2で実際に符号化・復号し、主streamとsideのファイル長を合計する。Original GTとのMPEG対称D1（点対点）・D2（点対面）のPSNRをそれぞれ \(Q_m\) とする。\(B\) はbit単位の物理総符号量。BPPの分母はOriginal GTの点数で固定する。`compression_pct` は同じ \(q\) の無編集行との \(100(B/B_{\mathrm{GT},q}-1)\)。これは透過的な符号量比較で、品質込みの報酬やBD-rateとは別である。 [Actualの物理bits・品質・BPP](/home/maejima/MasterEx/myNet/experiments/route9/fast_environment.py:72) · [MPEG設定](/home/maejima/MasterEx/myNet/experiments/route9/cached_metric.py:40) · [MPEG対称品質のパース](/home/maejima/MasterEx/myNet/utils/bdrate/metrics.py:22)

\(R^{\mathrm{GT}}_m(Q)\) は前処理なしSparsePCGCの9点曲線を、\(\log_{10}B\) 対PSNR上でPCHIP補間して得る同品質bits。測定済みの品質と完全一致する場合は元の整数bitsを使う。Original GTの点群は品質測定の参照、無編集Native曲線は等品質レートの参照、Anchorは追加編集の改善量の参照。三者を区別すると式は次のようになる。

\[
d_m(X)=100\ln\frac{B(X)}{R^{\mathrm{GT}}_m(Q_m(X))},\qquad
g_{im}=d_m(A)-d_m(P_i),\qquad
r_i=\min_{m\in\{D1,D2\}}g_{im}.
\]

\(A\) はAnchor、\(P_i\) は候補 \(i\) の符号化入力。\(g_{im}>0\) はその指標で同品質のレートが改善したこと、\(r_i>0\) は両軸での改善を示す。Keepは \((g_{i,D1},g_{i,D2})=(0,0)\)。候補またはAnchorの品質がどちらかの測定範囲を外れたとき、最新完成Plan版は `outside` を記録し新規教師に入れない。基準側が非単調でもPSNRの節点が一意で範囲内なら、Route8互換関数が全点PCHIPのraw診断を返す経路がある。このことは正式BD-rateの厳格認定とは別である。 [log_rate](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:24) · [compare](/home/maejima/MasterEx/myNet/experiments/route9_precision/study.py:126) · [PCHIP同品質補間](/home/maejima/MasterEx/myNet/experiments/route6_diagnosis/analyze.py:19) · [非単調時の診断分岐](/home/maejima/MasterEx/myNet/experiments/route8/rd.py:15)

### 完成Plan版の実際の最適化

同一状態 \(s=(\text{フレーム},q)\) で測ったKeepを含む候補を \(\mathcal M_s\) とする。順位損失は \(r_i-r_j>10^{-6}\) のペアだけを使う。その重みは両軸のうち小さい利得の差。測定候補の個数・利得の違う状態をまたいだペアは作らない。

\[
\begin{aligned}
\mathcal P_s&=\{(i,j)\in\mathcal M_s^2:r_i-r_j>10^{-6}\},\\
L_{\mathrm{pair}}(s)
&=\frac{\sum_{(i,j)\in\mathcal P_s}(r_i-r_j)
       \log(1+\exp(a_\theta(z_j)-a_\theta(z_i)))}
       {\sum_{(i,j)\in\mathcal P_s}(r_i-r_j)},\\
L_{\mathrm{pred}}(s)
&=\frac{1}{2|\mathcal M_s|}
  \sum_{i\in\mathcal M_s}\sum_m H_1(\widehat g_{im}-g_{im}),\\
H_1(e)&=\begin{cases}e^2/2,& |e|<1,\\ |e|-1/2,& |e|\ge 1,\end{cases}\\
L_{\mathrm{total}}&=\frac{1}{|\mathcal S|}
   \sum_{s\in\mathcal S}\bigl(L_{\mathrm{pair}}(s)+L_{\mathrm{pred}}(s)\bigr).
\end{aligned}
\]

空の \(\mathcal P_s\) に対する順位項は0。`plan_kl` の対照では順位項を \(D_{\mathrm{KL}}(\operatorname{softmax}(r/0.5)\,\|\,\operatorname{softmax}(a))\) に置き換える。0.5は教師分布の固定温度で、標本抽出温度とは別。`frozen` は重み更新を停止する対照。今回の`plan_pair`は二項とも係数1。方策勾配、保持損失、Entropy正則化は今回の最適化には入らず、Entropyは行動分布の計測値である。Actorと採点器は共用層を持たず、順位項がActor、Smooth L1が採点器に伝播する。Native・MPEGへの勾配経路はなく、2つのMLPの勾配をまとめて全体L2上限2.0でclipしてAdamWを1回更新する。 [measured_losses](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:170) · [損失合成と更新](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:815)

最新runのArchiveは状態別にKeep（利得0）と有効な測定候補の特徴・利得・レート差を保持する。同じ状態・候補IDの教師は初回登録のみ。各Stepでは現在の状態に加え、測定済みの他の最大2状態を順番をずらして再利用し、候補が2件以上ある状態の損失を平均する。過去の測定を順位・回帰の教師にするので、採取時の確率でREINFORCEを再計算する処理は不要。外部の実測経験を照合して取り込むオプションはあるが、このrunでは使っていない。固定診断とValidationのラベルは更新に渡さない。 [load_experience](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:84) · [Archiveの追加と再利用](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:764)

### 旧方策勾配の記述が適用できる箇所

保護済み標準Route10は `hybrid`。段階 \(k\) の合法選択を \(a_k\)、訓練中の混合分布を \(\pi_k\) として \(\log\pi(p)=\sum_k\log\pi_k(a_k)\)。利得 \(r\) を \([-3,3]\) にclipした \(u\) と、同一状態の過去のEMA \(b\) を使う。

\[
L_{\mathrm{PG}}=-(u-b)\log\pi(p),\qquad
b_{\mathrm{next}}=0.85b+0.15u.
\]
\[
L_{\mathrm{hybrid}}=L_{\mathrm{PG}}+0.35L_{\mathrm{rank}}
 +w_{\mathrm{keep}}L_{\mathrm{retain}}-0.02\bar H+L_{\mathrm{SmoothL1}},
\quad
w_{\mathrm{keep}}=0.06\ \text{（Phase 3以降は }0.09\text{）}.
\]

標準版の順位項は状態内Archiveの最良・最悪の実測ペアを比較し、\(\min(2,r_{\max}-r_{\min})\) で重み付けする。Replay上のPlanスコアは段階log probabilityの**平均**で再計算し、保持項は成功最良Planのその負値。主標本だけを方策勾配へ渡し、4 Stepごとの追加標本は同一状態の順位および採点器の教師に用いる。無効利得はActor用報酬−1、採点器回帰・Archiveには入れない。採点器のSmooth L1は有効な候補の二軸利得が教師。Phaseは予定進度の20%、50%、80%で切り替わる。教師RDOを模倣する教師ラベルは両版とも使わない。 [archive_pairwise・curriculum](/home/maejima/MasterEx/myNet/experiments/route10/learning.py:16) · [標準版 sample/update](/home/maejima/MasterEx/myNet/experiments/route10/learning.py:106)

論文で使う表現は、標準Route10の研究モデルなら「実測利得で方策勾配と順位・保持制約を組み合わせ、採点器は二軸回帰」、最新完成Plan版なら「探索・実測で収集した候補を、実測利得によるペア順位学習と二軸回帰で更新」。後者にも確率的探索とActorがあるため、手法名だけで「方策勾配」と判断すると誤る。

## 6. 訓練過程、探索、固定診断

### 実行中の完成Plan版

- **初期化**　Actorと採点器の新規MLPをseed 247で初期化。確定長付き採点器の最終線形層を0に初期化するので、初期の予測利得は \(-\ell_i\) の両軸共通値になる。初期のActor上位2件に総bitsを削減する候補があれば、学習0でも採択し得る。Keepは既存Route9の計算結果で高い初期性能を持つ。 [PlanNet初期化](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:142) · [モデル・Optimizerの構築](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:548)
- **1 Step**　データセットを交互に選び、各データセット内でフレーム×幅をseed付きで巡回する。現在バンクから1つの主行動を標本化する。Keepは既存行、既測定編集はキャッシュ、新規編集は1回のActual。現在＋他の最大2状態で損失を構成し、教師がそろう場合に更新する。今回の768 StepではOptimizerも768更新と保存値から確認した。別途、Episode境界の固定診断・定期Validationは主行動の新規測定件数に含めない。 [データ抽出 task](/home/maejima/MasterEx/myNet/experiments/route10/learning.py:291) · [train](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:764)
- **Episode・保存再開**　当該runは16 StepごとにEpisode。`latest.pth` とStep CSVは毎Step、Episode重み・集計・図・固定診断はEpisode境界。保存した設定を照合し、モデル・Optimizer・標本抽出Generator・履歴・Archiveを再開する。探索日程は履歴長と保存horizonで復元する。実測予算で止まった未完了Stepの状態を最後の完了Checkpointへ上書きしない。 [保存](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:709) · [Episode境界](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:891) · [再開](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:558) · [予算終了時](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:647)

状態で候補がある \((\mathrm{Family},\mathrm{Scale})\) の組を \(G\) 個、その組の候補数を \(n_{g(i)}\) とし、探索成分では各組に等しい総確率を与える。採点器で主行動を置き換える手順はない。

\[
p_t(i\mid s)=(1-\epsilon_t)
  \operatorname{softmax}_i((a_\theta(z_i)+F_t(i))/T_t)
 +\epsilon_t\frac{1}{G\,n_{g(i)}}.
\]

予定全長 \(H=8192\) に対して \(\epsilon_t\) は進度 \(0,0.2,0.5,1\) で \(0.85,0.68,0.3825,0.08\) を線形接続。24 Stepを越えて過去12件で両軸改善がなければ下限0.30。温度 \(T_t=\max(0.8,1.5-0.7t/H)\)。半分以降、同一状態で既知の最良候補がKeep以外なら、その正規化Sourceに近い候補へ \(F_t(i)=0.35\exp(-8\|z_i^{\mathrm{src}}-z_{\mathrm{best}}^{\mathrm{src}}\|_2)\) を加える。それ以前は0。近傍優先は既存バンク内のサンプリングに作用し、探索範囲を生成し直さない。進度80%以降の学習率は0.003の0.4倍。OptimizerはAdamW（\(\beta=(0.9,0.999)\)、eps \(10^{-8}\)、weight decay 0.01）、全体勾配clip 2.0。標準版の離散的なPhase表示を、完成Plan版の連続日程に置き換えて記述する。 [explore_weights/schedule](/home/maejima/MasterEx/myNet/experiments/route10/plan_policy.py:125) · [探索分布・温度・LR](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:785)

### Algorithm 1に使える擬似コード（完成Plan版）

```text
入力   訓練フレームと幅、無編集の9点RD曲線、凍結Route9、予定長H
出力   完成PlanのActor θ と二軸採点器 φ

θとφを初期化し、状態別Archiveを空にする
for t = 0, ..., H-1:
    s ← データセット別巡回から (フレーム, q) を取得
    A, Root ← 凍結Route9に対応する量子化済み整数集合を取得
    P ← Keepと、Root支持を確認した合法な完成Planバンクを取得
    Archive[s] が未登録なら Keepの教師利得(0,0)を登録
    ε, T ← 予定進度と最近の実測履歴から探索条件を計算
    p ← ActorのsoftmaxとFamily×Scaleの探索分布を混合
    i ← pから1候補を標本化
    iがKeepなら A を参照
    それ以外は P[i] を整数集合に適用し、実符号化・復号結果を取得
    MPEG D1/D2と全物理bitsから二軸利得を計算
    有効かつ未登録なら Archive[s] に追加
    sと他の最大2既測定状態で同一状態内順位損失と二軸回帰損失を計算
    教師がそろえば ∇(L_pair + L_pred)をclipしAdamW更新
    Stepログと最新Checkpointを保存
    Episode境界で集計、固定候補診断、設定間隔で9点Validation
```

### 最新ログの解釈

| 訓練窓 | 平均探索率 | 実最適化損失 | 順位／回帰 | 平均訓練報酬 | 平均Actual圧縮差 |
|---|---:|---:|---:|---:|---:|
| Step 1–32 | 0.8484 | 0.6355 | 0.6244／0.0111 | 0.1716 | −4.0791% |
| Step 353–384 | 0.8119 | 0.5925 | 0.5727／0.0198 | 0.2520 | −4.1217% |
| Step 737–768 | 0.7720 | 0.5727 | 0.5578／0.0149 | 0.0888 | −3.9868% |

768 Stepの選択はmerge 354、restore 345、Keep 69。X2～X7と1・2・4移送を実際に試している。主行動で新規Actual 435件、キャッシュ264件、Keep 69件。新規教師435件のうち239件で両軸改善。勾配clipは0/768で、Actor・採点器の全パラメータテンソルが初期値から変化。例として第1層重み差のL2はActor 4.2551、採点器3.8721。温度・学習率・探索幅の予定ではこの時点は前半で、成功近傍優先や学習率低下の動作を今回のログから実測確認できる段階には達していない。 [Step CSV](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/training.csv) · [全体損失図](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/total_loss.png)

| 固定候補診断 | 0 | 32 | 384 | 768 |
|---|---:|---:|---:|---:|
| 選択Planの平均実測利得 | 0.0000 | 0.0000 | 0.0029 | −0.3364 |
| 平均選択Regret | 0.0468 | 0.0468 | 0.0439 | 0.3832 |
| 両軸改善候補の上位2枠内件数（3状態・計6枠） | 1 | 0 | 2 | 2 |
| 採点器MAE | 0.2184 | 0.2276 | 0.2002 | 0.2073 |
| 固定表内の最良改善編集への平均確率 | 0.1098 | 0.1054 | 0.1523 | 0.1497 |
| 内部9点Akima平均 D1／D2（3/4系列） | 未定期評価 | −3.7264／−4.0137% | −3.6428／−3.9353% | −3.7059／−3.9941% |

固定候補診断はlongdress幅2.25、soldier幅3.0、sarah幅2.25の各状態で、同じ編集5件＋Keepを比較。Regretはその表の事後最良の最悪軸利得と採択した候補の利得の差。768 Stepではlongdressで両軸改善候補が両枠に入った一方、sarahでは改善候補が枠外で、採点器もKeepより実測で悪い候補を選んだ（最悪軸利得 −1.0179、Regret 1.0331）。**候補の順位と採点の両方が制約**になっている。探索0の診断で最良候補への確率が変わっているため重み学習の効果は確認できるが、採択利得や9点平均の継続的向上は確認できない。別の短期試験では重み固定・探索日程だけの対照に対し、85%の確定長版が同一2系列の9点平均を0→8→16更新で改善した一方、固定候補診断と別seedで再現性が得られていない。今回のログの下降した訓練損失だけから収束や優越は判断できない。 [固定診断の集計実装](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:214) · [固定診断CSV](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/policy_probe.csv) · [768の採択内訳](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/policy_probe/000768.json) · [定期Validation CSV](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/validation.csv) · [探索日程だけの対照と短期実験](/data/maejima/log/independent_experiments/route10_plan_20261219.3pZ2Pm/REPORT.md)

**最良Checkpoint選定。** 完成Plan版は設定間隔で内部9点を評価し、`validation/Step/summary.json` を保存する。自動昇格はない。標準Route10の `best_research` は内部平均の \((\max(D1,D2),D1+D2)\) を辞書順最小化し、別の `best` は全系列strict-validでAnchor全軸非劣化等を検査する。保護済み16更新版は、内部 `best_research` と別に研究評価対象として固定されたCheckpoint。 [Planの定期評価](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:725) · [標準版の保存規則](/home/maejima/MasterEx/myNet/experiments/route10/run.py:83) · [標準版のadoptable条件](/home/maejima/MasterEx/myNet/experiments/route10/evaluation.py:179)


## 7. 推論と評価条件

### 推論時の手順とDecoderの扱い

1. 登録したフレームと \(q\) のAnchor、Root、Native設定を取得し、訓練と同じ整数合法性・特徴・候補生成を適用する。
2. 完成Plan版ではActor上位2編集とKeepを比較する。候補用に確定総bitsを計算し、二軸採点器で1件またはKeepに決める。標準Route10では条件付きActorで最大2件を組み立て、確定長と直接SR特徴で決定する。
3. 採択済みX0をSparsePCGCに入力して符号化する。計測実験ではこの結果だけをOriginal GTと比較してMPEG品質とBD-rateに使う。KeepのActual行はAnchorの保存値をそのまま使える。推論時の候補選別にMPEG実測やGT法線は使わない。診断用の候補総当たりやTeacher RDOは、各候補を符号化して得た結果で選ぶ別方式。
4. 既存Decoderで主streamからX2を復元し、sideのN0、N1と凍結SRで2段復元する。原点と幅を反映して座標を戻す。Actor、選択ID、編集リストをDecoderへ送る追加streamはない。`geometry.side.bin` は既存Native契約の一部で、総物理bitsに含める。

完成Plan版の実装でこの手順を確認できるCLIは、登録フレームの`--mode evaluate`。`--mode infer`は標準Route10側にあり、そちらも`--series`で登録フレームを1件指定する。完成Plan版の任意PLY入力を受ける単体配布CLIは確認できない。 [Plan evaluateと引数](/home/maejima/MasterEx/myNet/experiments/route10/plan_run.py:367) · [標準Route10のinfer出口](/home/maejima/MasterEx/myNet/experiments/route10/run.py:350) · [既存Decoder](/home/maejima/MasterEx/myNet/experiments/route9/native_compact.py:10) · [side書き出し](/home/maejima/MasterEx/myNet/experiments/route9/native_compact.py:88)

### データセット・分割

| 用途 | ファイルを特定したフレーム |
|---|---|
| 最新runの訓練（2幅、計6状態） | 8i loot 1102、8i redandblack 1650、MVUB david 0054 |
| 校正用に分割・今回の訓練処理では未使用 | MVUB andrew 0079、MVUB phil 0061 |
| 最新runの内部Validation（全9点） | 8i longdress 1251、8i soldier 0638、MVUB ricardo 0108、MVUB sarah 0103 |
| 既存の正式固定Validation（全9点） | 8i longdress 1246、loot 1195、redandblack 1645、soldier 0731 |
| 既存の正式開発Validation（全9点） | 8i longdress 1301、loot 1152、redandblack 1602、soldier 0687 |
| 独立Test | 最新完成Plan版と保存済み標準Route10の当該正式評価では未使用。UVGもこの研究評価の集計に含めない |

`split` は元PLYのSHA-256を照合し、内部の訓練・校正・評価群間で重複を禁止する。標準Route10の保存済み研究モデルは`--cached-train`で同じ3フレーム・幅3.0を学習した。標準版の通常起動は訓練系列に属する追加フレームも取り込む。最新完成Planはキャッシュ済み3フレームへ固定している。内部Validationは**今回の追加MLP**に対して系列を留保した分割であり、凍結Route9の全学習履歴に対して完全に未知と主張する根拠にはならない。正式固定・開発は本実験の内部モデルの教師に用いない。 [split](/home/maejima/MasterEx/myNet/experiments/route10/data.py:32) · [正式Validationの別管理](/home/maejima/MasterEx/myNet/experiments/route10/data.py:88) · [最新run分割](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/split.json) · [固定・開発の元プロトコル](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/protected/protocol.json) · [開発フレームのindex](/home/maejima/MasterEx/myNet/experiments/route9_precision/plan.py:33)

### BD-rateの計算と保存済み結果

評価幅は \(1.0,1.25,1.5,1.75,2.0,2.25,2.5,3.0,4.0\)。幅1.75未満も全9点に含め、その場合のRoute10はAnchorと同じ。両データセットで当該フレームの実設定値は同じ9幅で、MPEGのpeakは8iが1023、MVUBが511。無編集Nativeを比較曲線に使い、Original GTと復号後のMPEG D1/D2・side込み総bitsを使う。\(f_{X,m}(Q)\) は方式 \(X\) の \(\log_{10}\mathrm{bpp}\) を品質 \(Q\) で補間した関数。Akimaを主要評価、PCHIPを補助評価として別々に求める。

\[
\Delta_m=\frac{1}{Q_{\max}-Q_{\min}}
   \int_{Q_{\min}}^{Q_{\max}}
      [f_{\mathrm{method},m}(Q)-f_{\mathrm{Baseline},m}(Q)]\,dQ,\qquad
\mathrm{BD}_m =100(10^{\Delta_m}-1)\ [\%].
\]

積分は評価する2曲線の共通PSNR範囲で、外挿なし。非単調なレート曲線に対する全9点raw診断を得られる場合も、集計のstrict-validからは分離する。ricardoは無編集側の2.5→3.0で4560→4576 bitsと増える一方で品質が下がることが保存資料で確認され、正式集計は3/4系列。データを削除して曲線を作り直す処理ではない。 [BD-rate実装](/home/maejima/MasterEx/myNet/utils/bdrate/curves.py:11) · [raw診断とstrict値の分離](/home/maejima/MasterEx/myNet/experiments/route8/rd.py:31) · [有効2軸の判定](/home/maejima/MasterEx/myNet/experiments/route10/evaluation.py:107) · [元の9系列資料](/data/maejima/log/independent_experiments/route10_20261218/REPORT.md)

| 完成Plan版768 Step、内部各系列 | Akima D1／D2 | PCHIP D1／D2 | strict |
|---|---:|---:|---|
| longdress | −3.966481%／−4.255648% | −3.913712%／−4.271472% | 有効 |
| soldier | −4.112114%／−4.455858% | −4.111331%／−4.421489% | 有効 |
| ricardo | −2.473743%／−3.257676% | −2.589557%／−3.314190% | raw診断 |
| sarah | −3.039178%／−3.270799% | −2.956074%／−3.291990% | 有効 |
| 有効3系列の平均 | −3.705924%／−3.994102% | −3.660372%／−3.994984% | 3/4 |

| 同一条件の固定・開発Validation | Route9 Akima D1／D2 | 標準Route10・16更新 Akima D1／D2 | 標準Route10・16更新 PCHIP D1／D2 |
|---|---:|---:|---:|
| 固定4/4 | −3.334535%／−3.975408% | −3.431876%／−4.069209% | −3.474287%／−4.061609% |
| 開発4/4 | −3.467182%／−4.339662% | −3.536262%／−4.406932% | −3.536382%／−4.411550% |

最新runに対応する固定・開発各4フレームの正式結果は確認できない。完成Plan版768の内部平均と標準Route10の固定・開発を直接比較してはいけない。完成Plan版を用いた既存短期対照では、同じlongdress・sarahの平均が初期 −3.4985%／−3.7550%から16更新 −3.5479%／−3.8038%へ改善したが、同じ2系列の標準Route10保護モデル −3.5813%／−3.8462%には届いていない。いずれからも全系列−5%達成は主張できない。 [768の全9点集計](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/validation/000768/summary.json) · [768の物理bits・PSNR・Plan](/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/220204_route10_hrjwvwwn/validation/000768/rd_points.csv) · [標準16更新・固定](/data/maejima/log/independent_experiments/route10_20261218/final_fixed/summary.json) · [標準16更新・開発](/data/maejima/log/independent_experiments/route10_20261218/final_development/summary.json) · [短期同一2系列比較](/data/maejima/log/independent_experiments/route10_plan_20261219.3pZ2Pm/REPORT.md)

## 8. 論文の差し替え箇所

以下は最新完成Plan版を本文へ反映する場合の一覧。現時点で確認できた旧資料は11月21日の第4・5章執筆用レポートで、今回指定された第3章本文・図3.1～3.8・式(3.1)～(3.8)・Algorithm 1の原稿は共有ワークスペースおよび参照した論文資料内から特定できなかった。図・式の番号は**差し替え先の提案**とし、現在の番号に対応する図の内容までは断定しない。第4章旧資料の表4.3は、幅1.0・同じ8フレーム・Episode 20の固定Validationを示している。 [確認できた旧第4章資料](/data/maejima/log/thesis_reports/20261121_evaluation_chapters_072424/20261121_thesis_evaluation_and_conclusion.md:360)

| 現行節 | 残せる説明 | 削除・改める説明 | 追加する説明 |
|---|---|---|---|
| 3.1 提案手法の全体構成 | Encoder前段で整数Voxelを編集し既存Codecを使う | 単一NetworkがSparse Tensorを直接編集する説明。標準版と完成Plan版の図の共用 | Original GT、Root、Anchorの3参照。固定規則、Actor、採点器、確定長、符号化・復号の処理フロー |
| 3.2 行動候補生成と合法性判定 | X0へのAdd・Prune、合法性判定と階層構造 | Count、Fine、独立Stop、Scalingを常に実行する説明。自由な座標を直接出力する説明 | X2～X7、単一占有子、merge/restore、同一Family・階層の複合Plan、N0/N1保存、Native等価性 |
| 3.3 行動選択と点群編集 | 合法Planから編集後のX0を生成する過程 | 学習中も採点器が探索標本を上書きする図。最新Plan推論に直接SRの双方向MSEを入力する説明 | 標本抽出と推論の上位2枠の違い。確定長と二軸最悪値の採択、Keepの意味 |
| 3.4 実測レート歪み評価に基づくネットワーク学習 | 実測CodecとMPEG評価で離散編集に教師を与える | 完成Planの中心損失をREINFORCE、Critic、Entropyとして記す部分 | PCHIP同品質利得、利得差の重み付き順位学習、二軸Huber回帰、Archive、探索日程、Algorithm 1 |
| 4.1 セットアップ | Native Codecの再利用、Original GTでの品質比較 | 複数AE/SR条件で学習、幅1.0のみ、という旧Run設定を流用する部分 | AE0/SR2、9幅、8i/MVUB・フレームID、peak、モデルhash、分割、未知Testの有無 |
| 4.2 比較手法 | 無編集Nativeは基準手法 | 保存済み標準Route10の結果をそのまま完成Planの結果に割り当てる説明。別条件のTeacherと直接比較する記述 | Route9 Keep、標準Route10・研究モデル、完成Planの初期／学習後、重み固定対照。固定規則・事後最良は診断と明示 |
| 4.3 評価指標 | 物理bits、BPP、D1/D2、BD-rate | 点数減少率や訓練報酬をBD-rateと解釈する説明 | side込み、Original GT点数分母、MPEG両方向、PCHIP教師とAkima主要評価の区別、strict-invalid・raw診断 |
| 4.4 トレーニング | 生の訓練曲線と固定条件性能を分けて表示 | 旧Episode設定・旧グラフの転用。損失低下だけで収束を主張する部分 | 当該runの16 Stepと新規既定100の区別、重み初期化、探索率、AdamW、Archive、保存再開、固定候補診断と9点時系列 |

| 図・式・表 | 最新完成Plan版で載せる内容 |
|---|---|
| 図3.1 | 量子化、凍結Route9、候補バンク、Actor、確定長、採点・Keep、既存Encoder/Decoderの全体図 |
| 図3.2 | X0、X1、X2、上位親の関係。編集階層とSOPA階層内8段を別の概念として描く |
| 図3.3 | mergeとrestoreの座標例。元X2、受け皿、消える親、保存N0/N1を表示 |
| 図3.4 | Source・Destination・Placementと空間区画、1・2・4移送の互換性・等価性 |
| 図3.5 | 19特徴→Actor順位→2候補、確定長付き二軸採点器→Keepゲート |
| 図3.6 | 主stream、side、Actual復号、Original GT参照のMPEG D1/D2教師生成 |
| 図3.7 | Archive内の同一状態ペアと二軸回帰。勾配の経路をActor／採点器に分ける |
| 図3.8 | 訓練時の確率標本化と推論時の決定的選択。直接SR入り版を載せる場合は標準Route10の対照図とする |
| 式(3.1)–(3.2) | 階層定義と整数X0移送、実X0編集費用 |
| 式(3.3)–(3.4) | Actorの探索混合分布、二軸採点とKeep基準 |
| 式(3.5)–(3.6) | 確定物理長、無編集RD曲線とKeep相対の二軸実測利得 |
| 式(3.7)–(3.8) | 利得差で重み付けしたペア順位損失、二軸Huberと全損失 |
| Algorithm 1 | `6の完成Plan版擬似コード。標準版を本文にする場合は、条件付き行動標本、EMA baseline、PG・順位・保持の処理に差し替える |
| 表4.3 | モデル系統、Checkpoint識別子、評価分割、全9条件、Akima/PCHIPのD1/D2、有効件数。正式固定・開発と最新runの内部評価は別行・別表で表示する |

第3章は「全体構成と参照点群」「合法な階層編集」「候補提案・確定レート・採択」「Actualによる順位・利得学習」「推論時の符号化」の順にすると、候補生成の固定範囲と学習される部分を追いやすい。本文の手法として標準Route10を採用する場合は、3.2～3.4の完成Plan版をそれぞれ条件付き6ヘッド、直接SRを含む採点、hybrid損失に差し替え、完成Plan版の比較だけを独立節へ移す。

