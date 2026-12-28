# Route12：実測条件付きRD学習の設計補足

これは独立試験オプション`--counterfactual-policy`の実装説明である。正式な性能非劣化・汎化は別の検証レポートで判定する。従来のshared-policy資料を上書きしない。

## 継承する構造

量子化・未編集X→観測/Root/基本Plan→Overlay→後続2候補→Native/SR特徴とScorer→Keep/採択→完成Planを元Xへ一回適用、というRoute12構造を継承する。推論時のActual品質による候補選び直しは行わない。内部の基本判断と候補プレビューは複数回存在する。

初段のCount、分散Prune、Fine、局所Actor、Selector、後段のMerge/Restore、多重解像度構造、合法性、整数集合、N0/N1、Codecは変更しない。特徴の並びと正規化は旧19次元のまま。新しいFamilyやAmount範囲を追加した手法ではない。

## 問題を切り分ける学習単位

以前の初段PGではlog probabilityの合計が約−12352となる例があり、Advantage約−0.0244から損失約301.8となった。大きい損失が大きい勾配や良い判断を意味するわけではない。今回、後段の一判断へRD差を直接対応付ける対照を構築した。

初期greedyまたは確率的に生成したtrajectoryから、分岐数が2以上ある一つの判断tを選ぶ。判断の優先順はSource、Destination、Amount、Placement、Scale、FamilyをStepで巡回する。存在しない分岐は飛ばす。

判断前の全prefix（head、特徴、選択index）を固定する。選択肢をiへ介入し、その後を現在のActorによるgreedy処理で完成させる。prefix特徴が一つでも異なったら停止する。合法生成器が返したPlanのみ実測し、棄却候補に架空の教師を与えない。

分岐集合Sは、元選択・現在の上位選択・教師を見ずに標本化した別選択から最大3件を構成する。完全な全選択肢の列挙ではない。同じ完成Voxel集合に到達する異なる潜在枝もあり、それぞれの条件付き確率を保持する。Native結果は整数集合・契約が等しい場合だけ再利用する。

実装：`counterfactual.Intervention.pick/update`。prefix以降のgreedy継続もNetworkに依存するため、更新後の性能は新たな実Forwardで検証する必要がある。

## 実測RD目的

Original GTをP、未編集量子化点群をX、候補編集点群をY、復号点群をD(Y)、全物理bitsをB(Y)、無編集9点の同品質レート補間をR_mとする。

\[
 c_m(Y)=\ln\frac{B(Y)}{B(X)}-\ln\frac{R_m(q_m(D(Y),P))}{B(X)},\qquad
 u(Y)=\frac12\operatorname{mean}_m c_m(Y)+\frac12\max_m c_m(Y).
\]

範囲外censor、下側の品質不足penalty、MSE fallbackは旧実装を引き継ぎ、statusを記録する。D1/D2の単純平均だけで重大な片軸劣化を隠す目的にはしないが、このworst混合も二軸の非劣化を保証する制約ではない。最終採用は全9点の両軸BD-rateで判定する。

実測した分岐iの完成PlanをY_i、既存Actorの条件付き確率をp_theta(i|h_t)として、有限測定集合内の分布を

\[
 \tilde p_\theta(i\mid h_t,S)=\frac{p_\theta(i\mid h_t)}{\sum_{j\in S}p_\theta(j\mid h_t)}
\]

とする。主更新損失は

\[
 L_{CF}=100\sum_{i\in S}\tilde p_\theta(i\mid h_t,S)\operatorname{stopgrad}(u(Y_i))
 +\lambda_{KL}D_{KL}(\tilde p_{\theta_0}\Vert\tilde p_\theta),\qquad \lambda_{KL}=0.02.
\]

これは実際に測ったRDに対する条件付き期待損失であり、順位ラベルの模倣ではない。Codecと整数編集へ直接微分せず、実測uを定数として、選択確率にだけ勾配を伝える。係数100は対数RDを百分率尺度へ換算する固定尺度で、実測値の改変や収束の演出ではない。

**重要な制約：** S外の行動を測定していないため、全方策の期待RDの不偏推定ではない。prefixの選び方、有限集合、greedy継続、更新後の分布移動も含めて、実測推論を改めて評価する。条件付き損失が低下しても全体BD-rate改善は保証されない。

初期の共有層直接更新試験では、数値的中心化により同じ期待損失から共通定数を引いた勾配等価式を使用した。その後の試験では表示上の混同を避け、上式の文字どおりの期待RDをdouble精度で計算する。定義の違うログ損失の絶対値を比較しない。

Scorerは引き続き実測二軸利得`-100(c_m(Y_i)-c_m(基本Plan))`のSmoothL1補助学習を行う。係数0.15。`--cf-learn actor/scorer/joint`で寄与を分ける。今回のCF経路で過去標本を無補正のPGへ流用しない。実測枝と教師・特徴はStep記録に保存する。

## 判断別残差Actor

継承した19→24(Tanh)→6のActor（630パラメータ）に、headごとの19次元線形残差を追加する。

\[
 \ell_h(x)=\ell_{h,old}(x)+w_h^T x,\qquad w_h=0\ \text{at initialization}.
\]

旧固定priorと既存特徴は維持しつつ、学習可能なw_hがその影響を補正できる。追加パラメータは6×19=114、Actor全体744。初期出力は旧Actorとbitwise一致することをテストする。初期能力を故意に劣化させない。

`AdaptiveActor`では一つの行列Parameterを使用する。`IsolatedActor`では6個の独立Parameterとする。後者は、あるheadを更新した後に別headを学習する際、Adamの過去momentにより未訪問headが動く問題も避ける。weight_decay=0、未使用Parameterはgrad=NoneとしてOptimizerがスキップする。

既定のadapter比較では旧Actorの630重みを凍結し、編集判断に入る残差114重みを学習する。これは初期方策を固定出力として利用する構成ではなく、全headのlogitは入力特徴に応じて学習で変化する。ただし「特徴Encoderを含む全重みを解凍した」と説明してはならない。`--cf-core-trainable`は共有層も更新する対照である。

`--learn second --cf-learn joint --cf-adapter`では、requires_grad対象は残差114＋Scorer626=740。初段と観測NNはこの切り分け試験では固定。`--cf-learn actor`ではScorerに勾配を作らず、実更新は残差のみ。初段共同学習は`--learn joint`で旧PGを残すが、初段の潜在行動問題をCF後段の変更で解決したことにはならない。

## 訓練と推論

```text
訓練:
  保護された初期重みを継承し、初期Checkpointを保存
  共通の基本Plan・2候補・Scorerで通常の出力を決定しActual測定
  同じ判断prefixから一判断の合法な別選択を最大3件完成させる
  Original GTとの最終復号品質・物理bitsから各枝のuを測定
  条件付き期待RDと保持KL、必要ならScorer補助を計算
  Backward、clip、AdamW。新しい重みでの次回候補を測定
  Step/Episode記録、正常PNG、Checkpoint
```

```text
推論:
  継承した基本Plan、Overlay、残差Actorによる共通2候補生成
  Native/SR代理特徴とScorerでKeep/候補を決定
  完成Planを元Xへ一回適用しSparsePCGCへ渡す
  CF枝の列挙・GT品質による再選択は行わない
```

実装参照：`adaptive_actor.py`、`counterfactual.py`、`counterfactual_input.py`、`shared_run.py`、`shared_policy.py`。ログ・PNGと保存再開の基盤はshared-policyを継承する。CPU Nativeの不変入力/契約が一致するキャッシュだけを利用し、学習NNの古い出力は再利用しない。

研究目的u、有限集合の更新損失L_CF、Stepの実測u、全9点のAkima/PCHIP BD-rateを別々に記載する。今回の短期試験をもって長期収束・未知系列への改善・全正式基準非劣化が確認されたとは説明しない。

## 実測後に判明した表現上の制約

同じ選択集合で共通のstate特徴sを加算するだけでは、\(\mathrm{softmax}(a_i+w^Ts)=\mathrm{softmax}(a_i)\)となる。したがってraw19特徴への線形残差だけでは、幅・点数とAmount/Source等の新しい交互作用を十分に表せない。既存trunkの非線形能力は継承するが、今回の残差が新たな特徴Encoderを学習したとは説明しない。次の対照には継承trunk特徴上の判断別残差、または零出力初期化の小さな非線形headを提案するが、未検証の構造を現在の完成手法として図示しない。

`--cf-estimator sampled`は同じ測定集合で一標本の局所PGを使う対照である。候補生成用乱数とは独立したStep/seed由来の乱数で標本化し、候補探索の乱数列を不必要に変えない。基準値は同じ測定集合の平均costで、当該選択標本に依存しない。期待値化との比較で、固定条件のgreedy結果が同じになる場合もあり、Rao–Blackwell化だけが改善の原因とは主張しない。
