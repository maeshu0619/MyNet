# Route12統合Plan版：学習・計算時間・性能制約の再診断

## ① 現在のシステム構成

本報告はReport32の結論を再利用するだけでなく、実際のPythonソース、旧短期Checkpoint、最新稼働中のCheckpointをCPUで再解析した。**本番コード・既存Checkpoint・ログは変更していない。今回新規Actual・追加訓練はゼロ**。ユーザーの長期訓練PID 3646721を確認したためGPU競合を避けた。独立CPU診断と静的解析は実施したが、要求されたA～EのActual対照と全処理の新規プロファイルは未実施である。根本原因を全て因果的に確定したとの主張はしない。

診断保存先：`/data/maejima/log/independent_experiments/route12_diagnosis_20261223/`。`analyze.py`、`analysis.json`、取得時点の`latest_readonly_snapshot.pth`を保存した。稼働中runは`/data/maejima/log/20261223/MyNetwork_train/SparsePCGC/195315_route12_yvt8tezt`。以下の「最新」は取得時点4更新で、その後の進行は含めない。

### 三経路の差

| 経路 | 基本編集 | 後段 | 学習時の重要な差 |
|---|---|---|---|
| 旧Route10 | 保護済みモデル、編集済み観測を再利用可能 | 元来の条件付きMerge/Restore | 初段Forwardをキャッシュで省略できる |
| Route11 | 同じ初段を学習可能化 | 同じ後段を共同学習 | 初段が変わるので再観測・再特徴が必要 |
| Route12統合Plan | 同じ重み・判断、疎なPlanを出力 | 元入力＋PlanのOverlayから後段候補を生成 | 後段の構造再構築を共有、最終出力のみ一回適用 |

Route12は単なるクラスの連結より進んでいるが、**判断過程としては条件付き二段階を維持している**。初段の入力依存判断を消していないので旧性能を再現できる。一回なのは最終出力へのPlan適用で、内部Forward・仮編集・候補生成の数ではない。

`planning_input.py:Corpus.observation`はCPU上のPruneモデルを実行し、原子行動の整合性を検証、全行動の一時座標を生成する。その後PruneだけをPlan化する。`first_planner.py:first_forward`はRoot選択→必要ならCount実現→SparseState更新→Fine/Top/局所Actor/Selectorの判断を行う。`projected.py:Space`は基本Planを反映した階層と局所点群をOverlayで表す。最後に`Plan.then`と`Plan.apply`を使う。

初段はRoot 9,505、分散Prune 650、Fine 1,474、Top 1,322、局所Actor 2,717、Selector 1,202、観測Network 625,792パラメータ。後段Actorは19→24(Tanh)→6ヘッド、630パラメータ、Scorerは19＋4 SR特徴→24(Tanh)→2出力、626パラメータ。Scorerは状態価値のCriticではなく候補の二軸利得予測器である。観測Encoderは凍結し、`models/route6/model.py:64`の編集ヘッドprefixを学習する。Checkpointのstate_dictにはbufferもあり、要素数をパラメータ数と混同しない。

推論の後段はgreedy候補を最大2件生成し、Scorerのmin(D1,D2)が正なら最大候補を選ぶ（`route10/evaluation.py:19–57`）。学習では候補1件を標本化し、候補とKeepの確率混合から選択する（`route11/inherited_training.py:104–160`）。Fine/Root等の分岐で実行数は変わるため、Network全体を「各1回」と固定して説明できない。Native要求数は実際のログに残るが、1要求＝SR1回とは限らない。

## ② 残っている課題と証拠

| 現象 | 確認した原因・制約 | 確実性 |
|---|---|---|
| 学習後のBD-rate非劣化が未達 | 初期重みは再現できるが、初段入力分布と後段候補分布が共に動く | 分布変化は実装上確実、悪化の個別寄与は対照未測定 |
| 初段に大きな勾配 | 原子行動の共同log probabilityと初段全体の一括clip | 勾配寄与を保存値から定量確認 |
| 学習損失と推論が不一致 | 学習は1標本＋確率的採択、評価は2候補＋厳格な二軸閾値 | コードで確認 |
| 高速化が小さい | 旧Route10で省略できたCPU観測Forward・初段判断を再実行 | 最新時間列とコードで確認 |
| 新候補の経験を保持しにくい | ReplayがAnchorハッシュで分割され、基本Plan更新で利用集合が変わる | コードで確認、寄与率未測定 |
| 最新長期訓練で性能監視がない | configのvalidate_every=0、4更新時点でvalidation空 | 確認済み。長期収束/最良性の証拠にはならない |

旧短期試験は毎Step観測学習、最新は16Stepごと・観測LR倍率0.1で異なる。**最新4更新では観測ヘッドの更新が一度もない**。旧試験の観測勾配だけで最新の悪化や遅さを説明するのは誤りである。

## ③ 学習が改善しない理由

### 実際の目的関数

未編集Xと編集Yの各軸コストは、範囲内では

\[c_m=\log(B_Y/B_X)-\log(B_{GT,m}(q_m(Y))/B_X).\]

コードは補間基準点のbitsをB_Xとし、同じ無編集曲線上のXに対して実質的に同品質レート差を計算する。ユーザー提案の分母B_GT(q(X))が常にB_Xに等しいかは、非単調曲線や平滑化時に別途照合が必要。

\[u(c)=\tfrac12\operatorname{mean}(c_1,c_2)+\tfrac12\max(c_1,c_2).\]

基本Planをa、後段候補をzとし、初段信号はs=0.75u(a)+0.25u(final)、状態別の更新前EMAをb_1としてL_1=(s−b_1)Σlogπ_1。後段差分δ=u(c(z)−c(a))、編集採択確率p、EMA b_2に対し

\[L_{PG2}=[100\delta(0.5+0.5p)-b_2]\sum\log\pi_2.\]

ScorerはゼロlogitのKeepとmin予測利得の編集をsoftmaxし、探索混合を加える。

\[L_S=100p\delta+0.15\operatorname{Huber}(\hat g,-100[c(z)-c(a)]).\]

全損失はL_1＋L_PG2＋L_S＋0.04L_pair＋0.1 KL(初期Root||現Root)。Replayは過去標本のPGではなくbest/worstのsoftplus順位学習。第1段・第2段は別AdamW、weight_decay=0、初段全体/後段全体をそれぞれclip=1。PGの正負を相殺して損失を0へ近づけることは学習目的ではない。

範囲外品質は`route10/unified_run.py:49–73`で曲線端へclampし、下側だけ0.10×PSNR不足を追加、status=censored。不成立時は0.5×MSE比へfallbackする。これは厳密な同品質レート差とは異なる教師で、除外せず使用される。今回取得した短期/最新の計12行は全てmeasured+measuredだったので、今回の悪化を範囲外処理のせいにはできない。

### 報酬配分と分布不一致

75/25は旧初段保護には合理性があるが、最終性能だけの目的とは一致しない。100/0は後段に有利な初段変更を評価できず、0/100は純粋な協調目的に近い一方、未成熟な後段の失敗で基本編集を壊す可能性がある。50/50・25/75はその中間。`analysis.json:credit_sensitivity`で保存Actualから5配分の信号値を再計算したが、**それぞれで再学習・Actualした結果ではない**。EMAも配分ごとに異なるので単に信号を差し替えた評価を性能比較に使わない。

初段と後段が別Optimizerであるため、初段PGと後段の100倍尺度が直接一つの勾配を相殺するわけではない。ただし各段のEMA・Scorer補助項との相対強度は違う。後段PGの0.5＋0.5pは「候補自体の改善」と「実際に採択される最終性能」を混ぜた代理目的であり、最終RDのみを最小化する厳密な一つの目的とは異なる。

推論の2候補・min>0と、学習の1候補・探索混合・期待差分が異なる。この差、Anchor変動でのReplay断片化、初期Root以外の保持制約不足はLR調整だけでは解決しない。Root KLが小さくても観測/Fine/Selector全体が保持された証拠にはならない。

### 勾配集中の再計算

|旧短期Step|初段全体norm|観測の二乗寄与率|一括clip倍率|
|---|---:|---:|---:|
|1|13.849|99.735%|0.072207|
|2|188.532|99.997%|0.005304|
|3|3.664|19.579%|0.272952|
|4|1.220|4.060%|0.819759|

4/4で初段clipは事実だが、観測支配は特にStep1/2である。Step3は19.58%、Step4は4.06%で、常時支配とする説明は不正確。一括clipにより他初段ヘッドもStep2では約0.0053倍になる。ただしAdamは一次/二次モーメントを使うため、clip倍率がそのまま重み更新倍率になるわけではない。

|モジュール|最大pre norm|最大post norm（再計算）|L2更新量|全state浮動小数点重みに対する相対量|
|---|---:|---:|---:|---:|
|first.root|3.08192|0.978527|7.65651e-05|2.43775e-06|
|first.prune|0.0271806|0.0222815|9.35952e-06|2.64581e-06|
|first.fine|0.0604136|0.01649|2.2473e-05|5.17477e-06|
|first.top|0.0111901|0.00305435|9.46651e-06|2.31333e-06|
|first.local_actor|1.13666|0.310255|2.96652e-05|5.31594e-06|
|first.selector|0.0342967|0.028115|2.43126e-05|6.42242e-06|
|first.observation|188.529|0.999986|6.77194e-05|2.0917e-08|
|second.actor|0.192953|0.192953|0.00283101|0.000966792|
|second.scorer|0.0871895|0.0871895|0.00321736|0.00114037|

相対量の分母はbufferを含む浮動小数点stateで、学習対象パラメータだけへの相対更新ではない。生勾配TensorはCheckpointに保存されていないため、正確なパラメータ別最大勾配・平均絶対勾配・RMS、モジュール別Adam moment、全方策KLの実測値は復元不能。モジュールnormからそれらを捏造しない。段別Adam一次moment L2は初段0.21242、後段0.02182、二次moment総和0.0039981/0.00005925。状態を持つパラメータ要素は45,333/1,256（使われなかったパラメータもあるため全学習可能数ではない）。

原子Whereは`models/route6/sampling.py:sample_where_order/where_prefix_log_prob`でGumbel順序のPlackett–Luce prefix確率を合計する。棄却を含むattempted prefixは潜在trajectoryの一部であり、採択原子だけの確率へ置換すると一般に誤る。Amountも実標本に対するNormal/Categorical likelihoodで、detached sampleを使用する。

重要な未解決点：観測ForwardはAdd/Prune/Adjustの共同確率を返すが、Route12はPruneだけを抽出して後続へ渡す（`planning_input.py:91–113`）。出力に効かない潜在行動は期待値では勾配ゼロでも標本分散を増やせる。さらにRootがStartGT等を選んでも観測logpを加える経路がある。不要な潜在変数を解析的に周辺化できるかが、単なるnorm縮小より本質的な診断になる。ただしAmountや候補生成が操作間で依存するので、Add/Adjust項を無条件削除してよいとはまだ確認できない。

局所Actorのrank>0は既存の決定論的提案を使い、その分の確率はPGへ入らない（`inherited_policy.py:120`）。これは全候補生成処理を完全な確率方策として最適化している説明と一致しない。静的な候補生成も多く、全編集判断が滑らかに学習可能という意味でもない。

## ④ BD-rateの改善余地

旧更新0のloot −3.489198/−3.440811、david −4.546397/−4.611039に対し、−5%には約1.511/1.559、0.454/0.389パーセントポイント不足する。同一品質域で追加のレート比として換算するとloot約1.565/1.615%、david約0.475/0.408%が必要。曲線の共通範囲が変わればこの換算は厳密な到達保証にはならない。

旧4更新LR比0.1でlootは−3.514892/−3.449325へ改善したが、davidは−4.488907/−4.564218へ悪化。LR比0.01でもdavid D1だけ改善しD2が悪化。よって「共同学習が効かない」ではなく「一部改善を他条件へ維持できていない」が正確。

Report31の訓練Actualでは旧初段だけでloot約−3.445/−3.379、david約−4.030/−4.078。後段単独は約0/−0.005、−0.162/−0.143。Count24候補で9件両軸改善、Merge等42候補で8件両軸改善という既存証拠は、N0/N1と占有構造を両方持つ必要性を示すが、組み合わせの加算性や−5%到達を証明しない。候補事後最良も有限集合内の診断に過ぎない。

8i/MVUB全系列の最新統合版の再Forwardは未実施。philの固定規則成功を未知系列でのNetwork成功と同一視しない。過去Route1～12の全コード・全Checkpointを今回網羅的に再実行したわけではない。今回直接根拠を追跡したのはRoute6観測、Route9基本編集群、Route10/11/12と関連Actualである。

## ⑤ 計算時間の内訳

|データ|更新数|合計秒|平均|中央値|p95|最大|Actual|
|---|---:|---:|---:|---:|---:|---:|---:|
|low|4|61.735|15.434|12.453|28.883|30.791|13|
|high|4|54.358|13.590|9.914|28.584|31.116|8|
|latest|4|118.585|29.646|28.170|47.875|50.150|8|

最新4更新の保存タイミング：

|項目|合計秒|Step総時間への割合|
|---|---:|---:|
|first_seconds|79.054|66.66%|
|observation_forward_seconds|36.431|30.72%|
|observation_compile_seconds|1.164|0.98%|
|observation_total_seconds|60.678|51.17%|
|candidate_actual_seconds|19.200|16.19%|
|candidate_features_seconds|1.864|1.57%|
|native_seconds|20.985|17.70%|
|optimizer_seconds|0.085|0.07%|

これらは入れ子の時間であり、足し算できない。初段時間に観測Forward/Nativeが含まれ、Native時間には後段Actualも含まれる。最新ではOptimizerは0.1%未満で、Backwardを高速化しても主要問題は解決しない。観測Forwardだけで約30.7%、初段全体約66.7%。観測総時間とForward/compileの差はI/O・準備・検証・Native等を含む未分解部分で、全てをCodec時間と呼ばない。

旧同条件warm4件はRoute11平均11.529、Route12 10.287秒だが、Actual6対0の差がある。旧Route10二巡目平均0.048秒は固定初段の観測結果を再利用している。CPU観測NNの実行と多くの候補作成を省略した時間で、全段学習の計算量と同等ではない。今回の最新値29.646秒は異なる系列/キャッシュ/初期化も含み、10.287秒から設計が3倍遅くなったとは判定しない。

Root・各ヘッド・SparseTensor・KDTree・SOPA・SR・I/O・転送の独立したcold/warm対照は保存列だけでは復元不能。CPU/GPUを含む新規の細粒度計測は未実施。要求された全項目を計測済みと扱わない。

## ⑥ 統合の完成度と中間処理の分類

|処理|分類|条件と障害|
|---|---|---|
|元入力の占有インデックス|B 共有|既にLRU共有。NN重みに依存しない|
|編集後X1/X2・セル内集合|C 差分|既にOverlay化。順序と参照数を維持|
|全行動replay照合用の一時座標|A 削除候補|更新0診断で十分なら本番で省略可能。NN内部座標とは別|
|Pruneモデル内部座標|C/D|後続判断が座標に依存するため直接削除不可。Plan専用実現APIの等価試験が必要|
|Root SparseState|C候補|Overlay版へ変更できる可能性。全参照フィールドを要監査|
|同一ordered X2/N1のSOPA/SR|B 条件付き共有|原点、順序、weights、Native契約等の一致が必要|
|N0だけ異なるSR点選択|B 条件付き共有|同一logitsとtop-k順序を厳密に再現。既存4件診断のみ|
|異なるX2のSOPA/SR|E またはD|大域依存。占有数だけでの共有は禁止|
|参照KDTree|B/C|不変原点のtreeは共有済み。大量削除時のsurvivor treeもコスト|
|完成候補の全座標|E 現API|Nativeが全点を要求。Plan対応Native APIは別開発|
|中間GT品質測定|A/B 一部|deferredで既に省略。75%基本報酬を維持する限り基本品質は必要|
|複数候補判断を共通Encoder化|D|旧入力意味が違う。重みを連結するだけでは等価にならない|

演算等価性を保てる構造共有と、蒸留/近似が必要な判断統合を分ける。後者は更新0で旧出力を保証できない。

## ⑦ 改善案の比較

|案|課題・根拠|BD-rateの期待|時間の期待|難易度/リスク|優先|
|---|---|---|---|---|---|
|共通候補上のA～E対照と重み交換|因果帰属不足|直接改善でなく必要な診断|キャッシュでActual節約|中/低|1|
|潜在行動の周辺化・操作別credit|使われない操作の共同PG|分散低下の仮説、未測定|Forward省略には直結しない|高/中|2|
|学習と推論の2候補採択を揃える|1標本とgreedy2枠の不一致|選択誤り低減の仮説|プレビュー増の可能性|中/中|2|
|Anchorを状態条件として使う共有Scorer/Replay|Anchor変動による経験断片化|汎化改善の仮説|教師再利用増|高/中|3|
|モジュール別clip/信頼領域|全初段clipの干渉|旧判断保持の仮説|ほぼ不変|中/中|3|
|Count/Prune/親削減の協調候補|候補空間の不足|既存Actualの根拠あり、加算性未確認|候補予算内なら制御可|高/高|4|
|Plan専用実現・Overlay SparseState|初段配列の再実現|等価なら不変|CPU削減の期待|高/中|4|
|同一SR logitsの共有|Count候補の重複SR|等価なら不変|条件該当時に有効|中/低～中|4|
|共通Encoderへ全面置換|複数判断の完全融合|未検証|削減可能性|非常に高/高|後回し|

別Optimizerは段別には既に実装済み。さらにモジュール別へ分けるだけでは、同じ勾配・Adam設定なら改善根拠はない。意味があるのはclip範囲・信頼領域・更新頻度・教師を分離すること。Advantage正規化は行動に依存しない尺度で行い、小さなbatch内で自己標本の平均を引く場合のバイアスも管理する。原子行動数で単純に割る方法は、行動数が方策で変わるなら目的を変え得る。

## ⑧ 次回の具体的な開発・検証計画

1. **生産経路を変更する前に独立診断器を作る。** GPU解放後、訓練loot/david＋別校正系列、幅1.75/2.25/3で共通候補と初期Forwardを固定。A更新なし、B初段のみ、C後段のみ、D共同、E観測のみ一時freezeを各4更新、2 seedで比較。候補数・測定予算・初期seedを揃え、Actualキー一致を再利用する。初期目安は新規Actual40～80件、差が不明な場合だけ追加する。
2. Bには静的に見つかった診断上の障害がある。`integrated_training.py:45–49`はsecond_selected時にcompiledが一件であることを仮定するが、`learn=first`では決定的後段が2候補を生成し得る。選択候補のIDからPlanを特定する独立診断器を使う必要がある。Eもobserver-every=0だけではモジュール構成が変わるため、同じ重み構成のままrequires_grad/Optimizerだけを変える。今回は本番コードを修正しない。
3. 同一保存状態から各損失の勾配を個別に取得する。原子行動数・attempted/rejected・Amount/Where/native係数logp、実採用Prune数を記録し、全jointと正しく周辺化したPrune経路の勾配分散を比較する。生勾配を保存してRMS・最大/平均を測定する。これなしに188というnormだけを根拠に学習を変更しない。
4. 同じ候補集合でActor0/学習×Scorer0/学習を交換し、良候補の存在→生成→上位2枠→Scorer採択を追跡する。Actualを測らない候補にラベルを割り当てない。共通評価損失・Regret・両軸誤採択を使用する。
5. まず固定した基本Planに対してCount近傍と同費用Prune位置、Mergeを変える。単独と組合せを12～24追加Actualで比較。有限候補の事後最良が必要改善幅に近づかない場合は学習実験を増やさずSource/Destination空間を再設計する。状態によって中間が悪く最終だけ良い候補が確認された場合に、最終報酬重みを増やす根拠が得られる。
6. cold/warmの独立計測は同じ確定行動を再生して3経路を比較する。CPUスコープとNative worker内SOPA/SR/MPEG区間を別に測り、同期の有無も固定。合計可能な排他的区間と入れ子時間を分離。各条件複数回、初期化を別枠、平均/中央値/p95/最大を保存する。
7. 学習未使用の校正系列で二軸悪化を抑えられた構成だけ、全9点へ進める。更新0は固定4×9＋開発4×9を現在のForwardで一度照合し、候補・特徴・ordered入力の最初の不一致を停止条件にする。全9系列の各9点は別表へ保存する。正式Validationを教師や閾値調整には使わない。

合格条件は、同じ入力/候補予算/探索率での候補品質と選択Regret改善、基本能力保持、校正系列で二軸非劣化、その後の正式4指標非劣化である。−5%到達性は未確定であり、長期訓練だけを根拠に推奨しない。

## 参照先・再現性

- 基準旧Route10：`/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth`、SHA `d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232`。
- 旧短期Actual・18条件一致・resume：`/data/maejima/log/independent_experiments/route12_integrated_20261223.OIcffw/`。low/highはtrain_ratio001/01、全9点はeval_ratio001/01、更新0はplanner_nine_compact。
- 初段除去対照：`/data/maejima/log/independent_experiments/route12_actual_20261223.hXTF3X/`、four_conditions.csv、diagnostic_summary.json。
- `experiments/route12/planning_input.py:20,29,48`、`first_planner.py:21,29`、`plan.py:19,45,77`、`projected.py:20,61,102,111`。
- `experiments/route11/inherited_training.py:21–46,49–101,104–234`：RD、PG、credit、clip、Optimizer。
- `experiments/route11/inherited_policy.py:26–143,148–172`：分布/候補/モデル登録。
- `models/route6/controller.py:8335–8355,8480–8500`、`models/route6/sampling.py:sample_joint_amounts,where_prefix_log_prob`、`models/route6/model.py:64–97`：原子確率と凍結設定。
- `experiments/route10/proposal.py:22–105`、`evaluation.py:19–57`、`learning.py:17–66`：19次元Actor、推論2枠、Replay/日程。
- `experiments/route12/integrated_run.py:180–185,198–222,279–311`：CPU RNG保存、best基準、実行設定。

今回の静的診断・CPU再計算は上記analysis.jsonで再現可能。稼働中runへの書込みや既存経路の修正は行っていない。CUDA RNG一般の保存保証は別途必要だが、今回の観測モデルは明示的にCPUロードされるため、その未保存を今回の不一致原因とはしない。
