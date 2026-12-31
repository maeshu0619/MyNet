# Report43 実装の数理・範囲

実装は独立した `--test_route 12 --full-bd-policy`。Report42の`--bd-curve-policy`は対照として保持する。現方式は同一重みで9条件を収集する方策勾配であり、CodecやAkima補間を通常の誤差逆伝播で微分するものではない。

## 1. 前処理の実体と学習範囲

原42の観測モデルを**現在モデルとして直接更新**する。推論用にEncoder全体の固定コピーを重ねない。入力→PointTransformer Encoder→64ch融合→64→32→8 Adapter→構造特徴との融合→原子操作のAmount/Where→既存基本6群→既存追加Actor/Scorer→完成Plan→元Voxel集合へ一括適用する。

観測器はAdd/Prune/Adjustの仮想編集を行うが、Route12の観測入力として消費するのは従来通りPrune。Add/Adjustも競合・試行順を通じてPruneを変え得るため、その潜在確率を無条件に削除しない。基本編集側のAdd/Prune/Adjust/Count/Fine/Keep、後段のMerge/Restore/Keep、最大2候補、N0/N1保持、合法性、Plan競合解決、Codecは維持する。候補の幾何poolそのものは既存の固定合法生成器であり、全座標空間を自由生成するモデルとは説明しない。一方、Amount、pool内の全順位、移送/配置判断は現在の学習重みに依存する。

|研究段階|観測学習|編集学習|学習可能要素|
|---|---|---|---:|
|1|固定|基本6群・追加Actor/Scorer|17,598|
|2|有効な共有Actor/操作head/Amount/Where/特徴gate|同上|73,662|
|3|上記＋Encoder全有効層432,096＋Adapter2,344|同上|508,102|

現在モデルの総parameterは625,792＋18,270＝644,062、最大508,102/644,062＝78.89%。観測の未使用別モード135,288とRoot未使用672は固定。fuse_mlp57,920はEncoder432,096の**内数**。参照分布のTensor、基本/追加の学習用参照コピー、外部SparsePCGCは別集計する。parameter要素数、Forward訪問、勾配present、非ゼロ、実更新、推論Planへの因果的効果は別指標である。

## 2. 実行した行動の尤度

条件qの観測潜在行動をu、基本行動をa、追加提案をbとする。

\[
p_\theta(u,a,b\mid X,q)=p_{\theta_o}(u\mid X,q)p_{\theta_1}(a\mid X,u,q)p_{\theta_2}(b\mid X,u,a,q).
\]

観測の操作量は3操作それぞれのCategoricalと、正のbinに条件付けたNormalのFine潜在値。安全上限や整数化は決定的な実行関数として扱い、Normalの標本をdetachしてlog密度を評価する。初期のbinに近い**固定soft prior**を訓練探索へ加えるが、全binの支持を残す。推論時はこの訓練用priorを加えず、現モデルの従来greedy経路を使う。初期を意図的に悪化させない。

Whereは全合法poolのPlackett–Luce順位。温度は初期分布の採用境界付近の広がりと、先に標本化したAmountに条件付ける。固定確率2%の広域温度も使う。候補を除外したり、初期モデルのprefixを強制したりしない。executorの**棄却を含む実試行prefix**と候補IDを照合して、その確率を評価する。法的支持・順序が変わって参照との比較条件が崩れた場合は停止する。

固定参照は初回更新前に同一入力で取得した分布。観測の正則化はAmountのCategorical/Normal KLと、実試行prefixの最終試行直前（n−1件を除外、n=0なら全pool）の同一残余合法集合での条件付きWhere KL。後者を全順位分布の厳密KLとは説明しない。基本/追加は既存同状態KLを維持。参照は訓練用であり、推論で保存済み最適Planを使わない。

## 3. 9点BD目的と量子化条件別の信用割当

実符号量（主＋復号に必要なside）と元GTに対する復号D1/D2からstrictな9点曲線Cを作る。BD単位は%で、bpp分母は元GT点数。Akimaを主指標としPCHIPも全9点で記録する。

\[
J(C)=\tfrac14(B_1(C)+B_2(C))+\tfrac12\max(B_1(C),B_2(C)).
\]

qごとの乱数ストリームを独立にし、9点収集中に重みを更新しない。現在のq行動と独立な初期greedy RD点R_qでqだけを差し替え、観測・基本に対して

\[
A_{o1,q}=J(C)-J(C_{q\leftarrow R_q})
\]

を使う。追加Actorでは同じ現在基本行動で実測したAnchor点H_qを使い

\[
A_{2,q}=J(C)-J(C_{q\leftarrow H_q}).
\]

H_qは基本行動に依存するため、**観測・基本のbaselineには使わない**。他8条件の標本はqの行動と独立である。各項のbaselineは対応するscoreの条件付き期待値が0となる条件を満たす。差し替え曲線のstrict BDが無効なら、現在行動に依存しない過去EMAにfallbackし、無効理由とBD値nullを記録する。測定していないBDを補完しない。toy全列挙試験でこのbaselineによる期待勾配の不偏性を確認したが、実点群での分散削減や性能改善の証明とは別である。

\[
L_{PG}=\sum_{q\in Q}\{A_{o1,q}[\log p_o(u_q)+\log p_1(a_q)]+A_{2,q}\log p_2(b_q)\}.
\]

実装の既定値`--credit rb`では、追加提案を条件として、実際のepsilon-greedy採択コインだけを条件付き平均化する。Keepを含む測定済み候補sごとに9点曲線を構成し、

\[
\bar J_q=\sum_s\rho_q(s\mid b_q)J(C_{q\leftarrow s}),\qquad
\bar A_{2,q}=\bar J_q-J(C_{q\leftarrow H_q})
\]

で追加Actorの項を置き換える。各項は個別の実測RD点による**非線形な全9点BD**。平均RD点を作ってBDを取る処理ではない。提案の確率は積分せず、実際の提案・棄却・重複を含む標本のlog確率を使う。提案に条件付けた採択コインの分布はActorに直接依存せず、この部分の全列挙テストで期待勾配を確認した。Scorerのgreedy採否を微分したとは説明しない。無効な候補差し替え曲線では標本化された追加信用に戻し、理由を記録する。対照`--credit replace`は上記の標本採択信用、`--credit curve`は全曲線共通信用である。

9で割らず全曲線の期待コストのscore推定とする。コストが基準より低いとA<0であり、勾配降下でその標本の確率を増やす。旧全曲線共通Advantageは`--credit curve`で対照として残す。古いlog確率をon-policy更新にReplayしない。

実曲線自体がstrict無効なら既定は更新前停止して9点を全保存。`--invalid-curve penalty`は別途宣言する実行可能性コストであり、その値をBDとは掲載しない。無効曲線を除外して平均を良く見せない。

## 4. Scorerと総損失

ScorerのD1/D2教師は、他8点を実測の現在点に保ち、qをAnchorまたは実測候補へ差し替えたBDの差。有限の測定候補に限定する。両軸利得Huberと、悪い軸の利得に基づくgap加重pair順位を用いる。

\[
L=L_{PG}+0.10L_{KL,1}+0.02L_{KL,2}+0.01L_{KL,o}+0.15L_{Huber}+0.04L_{rank}.
\]

基本KLは既存Root＋他基本判断の集計、観測KLは上記の限定的な条件付き正則化。PGの符号とBD指標は同じものではなく、PG Lossの単調減少は要求しない。Scorerの採否を微分できたとは主張しない。Scorerは教師損失、Actorと観測は実際の標本確率で更新する。

## 5. 研究用の解凍と正式採用を分離

`ResearchGate.research`は有効な実勾配・実更新・最低曲線数を条件に、上限付きの研究で表現範囲を拡張する。改善できないWhereだけに次段階の資格を固定しない。これは正式な採用許可ではない。

`best.pth`は探索なし**開発**評価だけで選ぶ。初期に対してD1/D2双方が非劣化（数値許容1e−8pp）かつJが1e−8ppより改善した場合だけ置き換える。Testは訓練/研究ゲート/選定へ入れない。初期bestを保持して劣化したlatestを採用しない。Validation実施が無い診断ではbestはinitialのままである。

## 6. 計算・既存資産の保護

学習対象Encoder/head/Adapterの出力を固定cacheとして使わない。Encoder解凍時は各qで現在Forwardを実行し、入力Plan cacheも無効化する。固定元点群のKDTree/軸順と、Codec契約・点群・量子化・Plan結果・counts・品質設定を照合できる実測cacheのみ再利用する。Codec/SRの検証付きpreview receiptは維持。モデル出力をActualの代わりにしない。

既存コードはrun.pyの明示的な新分岐以外変更しない。プロセス内のobserver補正は新経路だけに適用し、旧modelsファイルを書き換えない。旧実行の厳密source guardは無効化せず、検証済みsource_snapshotを別コードディレクトリへ復元する。`export_revision.py`は実験JSONを丸ごと複製しない。

42.pthの全学習フレーム・最初のRootの全履歴は未復元。開発4フレームはモデル選択用で独立Testではなく、別名の既知PLYも未知形状の汎化証明ではない。

## 7. 固定要素・読み取りの解釈

観測の固定135,288要素の内訳は`observer_inventory.csv`。actuator 2,439、cost_attributor 20,168、cause 584、policy_module 20,935、network_only_codec_policy 22,122、network_k_proposal_policy 28,606、single_plan_student 25,489、algorithmic_proposal_selector 6,227、full_cloud_amount_selector 8,718。これらは他モードの互換性を保つため残す。actuatorの一部2,114要素は実点群の実行中に読み取りを検出したが、有効なBD主目的への接続は未確認である。読み取りだけを学習対象拡張の根拠にしない。

Parameter属性読み取り計測は下限であり、`ParameterList`を介する追加Actor residual144要素などを取り逃す。Residualは主目的勾配と実更新で別途確認する。単なるForward hookの訪問要素数を完全な因果的使用数と報告しない。観測bufferは現stateで1,533、編集buffer232。過去資料の観測buffer4,679とは一致せず、今回のparameter集計へ足し込まない。

CPUの学習・評価結果、CPU Forward＋既存hybrid実測cacheの照合、新規hybrid計測を区別する。Report43中はGPUが他ユーザー利用中のため新規hybridは未実施。外部Codecの固定SOPA1,251,217、SR209,921、AE1,498,849は前処理644,062要素に含めない。AE=0でAE/SLNEの実行を主張しない。
