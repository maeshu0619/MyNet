# Route12：最新ログの原因分析と、予定Step前半の探索・実測RD学習試験

作成日：2026-12-28。既存最良モデルを置換しない独立試験`--half-rd-policy`の記録。

## 1. 結論と検証範囲

最新のユーザー訓練は旧`--integrated-plan`経路だった。比較対象のRoute10で美しく低下していた値は主に順位損失であり、同じRunの選択Regretは悪化していた。したがって、**その曲線形状を再現することを性能改善の成功条件にしてはいけない**。

今回、予定Stepの50%までに探索率を滑らかに低下させる独立オプション、推論と整合する条件付き実測RD学習、探索なしの固定Actual監視を追加した。16更新の比較では固定条件のActual RDが8更新まで改善し、重み固定対照では変化しなかった。しかし12・16更新で一部戻りがあり、最適化損失も単調には低下していない。**半分まで損失が必ず低下する、長期収束する、過去最高や−5%を達成する、という条件は未達・未保証**である。

全9点評価後、未訓練幅への更新波及を防ぐ追加修正も実施した。最終の幅限定版は訓練2系列平均D1 **−4.043371%**、D2 **−4.047106%**。初期より両軸改善しdavidを維持したが、前回CF試験の2系列平均−4.046288%/−4.050108%には僅かに届かない。正式Validationの4指標非劣化も未確認なので、既存最良版を置換しない。

この試験では既存基本編集とScorerを保護し、後段Actorへ追加した144パラメータを学習する。全Network共同学習の完成版とは区別する。既存の共同学習経路は保存したままである。

## 2. 調査した最新ログと参照ログ

|項目|最新Route12|参照Route10|
|---|---|---|
|Run|`/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/052625_route12_ozkwdl6t`|`/data/maejima/log/20261220/MyNetwork_train/SparsePCGC/051107_route10_3ouinjxv`|
|schema|`route12-plans-v1`|`route10-plan-v1`|
|実行経路・目的|旧integrated-plan、共同PG|完成Plan、plan_pair|
|記録Step数|1,600|8,192|
|Step時間合計|12,089.51秒（3時間21分29.5秒）|17,044.10秒（4時間44分4.1秒）|
|平均Step時間|7.556秒|2.081秒|
|固定Validation|無効（validate_every=0）|32更新ごと|
|固定条件probe|なし|あり|

時間合計はCSVのStep時間の和で、起動・全Validation・図生成を含む壁時計時間ではない。キャッシュ・Actual回数が異なるため速度比をNetwork構造だけに帰属できない。

`log_comparison.json`で最初・中央・最後の各約10%の平均を比較した。

|測定量|初期|中央|終盤|
|---|---:|---:|---:|
|最新：最適化loss|−3.313915|3.229527|1.588019|
|最新：探索中Actual RD|−0.018224|−0.019918|−0.027426|
|最新：epsilon|0.45|0.205|0.08|
|最新：新規Actual/Step|2.3625|2.1063|2.0438|
|参照：最適化loss|0.601744|0.374662|0.313690|
|参照：うちrank|0.584214|0.363346|0.303529|
|参照：新規Actual/Step|0.5836|0.02934|0.003663|

参照Runの固定probeはRegretが初期0.0467986→最終0.4621161、選択利得が0→−0.4153175、優良候補保持率が1→0へ悪化した。最初のValidation（32更新）のD1/D2は−3.815327%/−4.096981%、最後（8,192更新）は−3.712784%/−3.999548%。これはこのRun内の比較であり、標準Route10の正式基準とは別である。

最新RunのActual RD低下には探索率低下が混在し、固定条件の評価がないため、重み更新の効果を分離できない。最新Runが新shared/CF学習を実行したという解釈も誤りである。Checkpoint/configのschemaから実行経路を区別した。

![参照RunのlossとRegret](figures/route12_half/reference_loss_and_regret.png)

## 3. 問題の原因

1. **比較しているlossの定義が違う。** 符号付きPGと、非負の順位・回帰損失を絶対値や曲線形状で比較していた。PGはAdvantageとlog probabilityの積であり、0付近を横断しても学習失敗とは限らない。一方、順位損失の低下も性能改善の十分条件ではない。
2. **実行経路が古い。** 最新Runは旧integrated-plan。新しいオプションを明示しなければ新設計へ切り替わらない。既存互換性を守るため旧デフォルトは勝手に変更しない。
3. **探索と学習を分離する観測が不足。** 最新Runは正式Validation無効・固定probeなし。探索中のRD低下だけでは方策改善を確認できない。
4. **条件付き教師の分布が決定的推論と異なる。** 最初の試行では標本化したprefix上の一判断を学習し、固定greedy推論が悪化した。prefixを推論と同じgreedyへ揃えた上で、介入する判断をActual探索する方式へ変更した。
5. **線形追加ヘッドの状態依存に限界。** raw19特徴に対する線形残差では、候補間で同じ状態特徴の項はsoftmaxで相殺する。継承したTanh表現上の残差で状態と行動の非線形な交互作用を表現する。これは表現力の根拠であり、汎化改善を保証するものではない。
6. **単一条件と9点BD-rateの混同。** 点ごとの負のRD値を百分率BD-rateと読んではいけない。品質・レート曲線全体で別途検証する必要がある。

## 4. 追加した独立経路と現在の構成

```text
Original GT → 量子化した未編集整数集合X
 → 継承した基本編集判断 → 疎な基本Plan
 → Overlay/占有特徴 → 継承後段Actor＋学習残差
 → 合法な最大2候補 → Native/SR特徴 → 継承Scorerで採択
 → 基本・後続Plan合成 → Xへ一回の最終適用
 → SparsePCGC復号 → Original GTとのMPEG D1/D2
```

内部には継承した複数の条件付き判断とCodecプレビューが残る。最終適用一回を候補生成全体一回と説明しない。推論ではGT品質による候補の事後選び直しを行わない。

今回の既定学習対象は`ContextActor.delta`の6×24=144個。継承Actor本体630とScorer626、基本編集側は凍結。後段Actor全体は774パラメータになる。凍結Tanh表現を再利用するため、新たなSparse CNN Forwardは増やしていない。初期delta=0で旧Actorの全6ヘッド出力とbitwise一致する単体検証を行った。旧19特徴の意味・順序・正規化、Family/Amount/Placement、合法性、N0/N1、Codecは変更していない。

### 探索と予定Step数

予定更新数をH、0始まりStepをt、終了比率をf=0.5とし、

\[
z=\min\left(1,\frac{t}{(H-1)f}\right),\quad
\epsilon_t=0.08+(0.45-0.08)\frac{1+\cos(\pi z)}2.
\]

10,000更新では約5,001更新でepsilon=0.08へ到達する。総予定長を変えれば自動的に対応する。前半は一つの合法な条件付き判断について広域の代替を探索し、後半はWhere/Amount等の既存判断に近い代替を増やす。最大3分岐のActual予算は維持する。基本Planとprefixはgreedy、最終採択は同じ2候補とKeepに対するepsilon探索を残す。

温度は実際に条件付きリスクへ使う1.0で固定。使用していない温度の低下をログへ表示しない。学習率は追加144重みに0.01、後半は倍率1→0.4へ線形低下。これは全継承NetworkへLR=0.01を与える設定ではない。

**探索率を半分まで下げることと、実測lossが半分まで下がることは別である。** loss値を加工・平行移動・単調化する処理は追加していない。

## 5. 実測目的関数

継承した`inherited_training.outcome`で、元のGTと最終復号点群のPSNR、付加情報込み物理bitsから各軸の同品質レート差を計算する。

\[
c_m(Y)=\ln\frac{B(Y)}{R_m(q_m(Y))},\qquad
u(Y)=\tfrac12\operatorname{mean}_{m\in\{D1,D2\}}c_m(Y)
+\tfrac12\max_m c_m(Y).
\]

範囲外censor・品質不足ペナルティ・fallbackは既存処理を継承しstatusを保存する。範囲外の行を厳密な同品質レート差とは説明しない。MPEG参照GT、法線、bpp分母、9点BD計算条件は変更しない。

条件付き判断hで実測済みの分岐集合Iに限定して、

\[
\tilde p_i=\frac{p_\theta(i\mid h)}{\sum_{j\in I}p_\theta(j\mid h)},\quad
L=100\sum_{i\in I}\tilde p_i u_i
+0.02D_{KL}(\tilde p_0\Vert\tilde p_\theta).
\]

これは同じprefix・合法空間でActual測定した最大3分岐の条件付き期待RDを微分する目的であり、ランキング学習ではない。実測していない候補へRD教師を割り当てない。一方、有限部分集合の選び方が方策依存なので、全方策の大域的期待RDに対する不偏勾配とは主張しない。

この試験のactor-only設定ではScorer回帰・PGによる基本編集更新は行わない。既存全体共同学習を正常化し終えたものとも説明しない。Actual/整数編集を直接微分せず、Actual値を定数として条件付き確率の勾配を計算する。良いuは負になり得るため、この最適化lossも負で正常である。

## 6. 短期比較・失敗後の修正

すべて訓練分割のloot/david、幅3、seed247の更新、probeの入力seed247/248、CPU診断Codec。probeのseed二つは二つの学習seed実験を意味しない。正式Validationで設定選定していない。

|方式|実行更新|固定probe初期|4更新|8更新|12/16更新|
|---|---:|---:|---:|---:|---:|
|標本化prefix・LR=.003|8|−0.05534256|−0.05520504|−0.05520504|未実施|
|greedy prefix・LR=.003|8|同上|−0.05590353|−0.05520504|未実施|
|greedy prefix・LR=.01|16|同上|−0.05582149|**−0.05636393**|−0.05607184|
|重み固定・同じ日程|16|同上|同上|同上|同上|

値は探索なしの平均Actual RDで、BD-rateではない。採択・候補数・合法性・入力条件は固定している。8更新では各入力のD1/D2コストとも初期非劣化を満たした。Regretは初期0.000128185→8更新0→16更新0.000141095。最終RDは初期より改善したが、最終Regretは初期よりわずかに悪い。後半の戻りを隠さず、8更新を診断用`best_probe.pth`として保存した。

同じ16更新で、探索中RDの前半/後半平均は学習あり−0.05142634/−0.05596310、重み固定−0.05142634/−0.05560889。探索日程だけでも後半は改善する。固定probeが学習ありだけ変化したことが、重み更新による局所的改善の根拠である。

ただし学習ありの最適化loss前半/後半平均は−5.534398/−5.506097で、単調低下ではない。条件付き教師集合が変化するlossだけを固定性能の代わりに使わない。

後半の戻りも候補生成と採点に分解できた。loot/seed247では8更新の選択RD=候補内最良RD=−0.06224921に対し、16更新は選択−0.06030076、候補内最良−0.06086514、Regret=0.00056438。**候補内最良自体の後退0.00138407と、Scorerの選択誤差0.00056438の両方**がある。seed248は同時に改善しており、入力条件間で更新効果が異なる。小さいKL制約だけでは過去の優良候補保持を保証できず、Scorerを凍結した対照では新候補分布への適応も未解決である。これは探索率の調整だけでは解決できない。

![固定重み対照との比較](figures/route12_half/learned_vs_frozen.png)
![実際の最適化loss](figures/route12_half/optimization_loss.png)

## 7. 全9点BD-rateの確認

8更新の診断Checkpointを実際のForwardで全18条件評価した。CPU Actualの既存結果を再利用し、新規9件の符号化を追加した。固定probeの幅3の改善をそのまま全9点性能とみなしていない。

|方式|loot D1/D2 Akima|david D1/D2 Akima|2系列平均 D1/D2|
|---|---|---|---|
|初期・継承方策|−3.489198 / −3.440811|−4.546397 / −4.611039|−4.017798 / −4.025925|
|前回CF rawヘッド試験|−3.546179 / −3.489177|−4.546397 / −4.611039|−4.046288 / −4.050108|
|今回：幅の適用範囲を制限しない144ヘッド|−3.577161 / −3.518515|−4.542387 / −4.596717|−4.059774 / −4.057616|

今回の幅無制限版のPCHIPはloot −3.644680/−3.523100、david −4.504293/−4.536025%。全曲線9点・status=ok、共通品質範囲比は約0.9763〜0.9860。lootのD1には曲線交差があり、平均BDの改善が全点の改善を意味しない。

**2系列平均は改善したが、davidが悪化したため、この幅無制限版は非劣化条件未達で正式採用しない。** 原因は未訓練の幅2.25：bitsは6056で同じだがD1 55.5236→55.5200、D2 56.8934→56.8772 dB。訓練・probeの幅3ではこの変化がなく、追加重みの量子化条件間の波及だった。lootも未訓練幅2/2.5/4で判断が変化していた。

この原因を受け、独立対照`--cf-width-support`を追加した。保存した訓練幅に一致する条件だけへ学習残差を適用し、それ以外では継承Actorを厳密に保つ。幅は既存19特徴のlog幅から照合し、GT・形状ID・Actual値で切り替えない。これは未訓練条件への更新波及を防ぐための正当な条件付きパラメータ適用範囲であり、悪化した形状だけ旧Planを読み込む方式ではない。範囲外の全6ヘッドのbitwise出力一致・範囲内の従来残差出力一致をテストに追加した。

追加16更新では同じ訓練幅の最終モデル全Tensorが幅無制限対照と一致した。学習内容を変更せず、適用範囲だけを制御できた。8更新Checkpointの全18条件を再度Forwardし、正確なCodec入力のActualキャッシュを再利用して評価した。新規符号化はこの追加評価では0件。

|最終：訓練幅限定版|Akima D1|Akima D2|PCHIP D1|PCHIP D2|
|---|---:|---:|---:|---:|
|loot|−3.540345%|−3.483174%|−3.607658%|−3.486177%|
|david|−4.546397%|−4.611039%|−4.506789%|−4.549280%|
|2系列平均|−4.043371%|−4.047106%|−4.057224%|−4.017728%|

初期比のAkima改善は2系列平均でD1 −0.025574、D2 −0.021181パーセントポイント。前回CF版との比較ではD1 +0.002917、D2 +0.003002ポイントの悪化であり、「過去最高更新」とは報告しない。最終版と初期の物理bits/PSNRが変化した条件はloot幅3のみで、他17条件は一致した。ここでの一致は今回Forward後の物理bits/PSNRによるもので、全18条件の新規再符号化を意味しない。

固定/開発正式Validation、全9系列、独立Testの追加測定は今回の設定選定には使用していない。GPUが他プロセスで使用中のためCPU診断を利用し、CPU/hybridの計算時間・契約を混同しない。

## 8. ログ・Checkpoint・保存再開

新オプションでもRoute1準拠の日付別保存先・Step/Episode CSV・Episode終了PNG更新を維持。実測probeは`policy_probe.csv/png`へ分離し、既定では各Episodeに実行する。100Step/Episodeなら100Stepごとに更新される。`total_loss.png`は実最適化lossの生データ・5Step移動平均・Episode平均を区別する。今回の幅適用範囲対照の公開ログは`/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/095442_route12_supported16.txt`、図は同じprefixの`_total_loss.png`・`_policy_probe.png`である。

PNGは既存Agg/Pillow検証/atomic replaceを継承。比較Run各15枚のPNGを実際にPillowで開けることを確認した。論文資料の比較図はPNG/SVGで`reports/figures/route12_half/`へ保存した。未実施ValidationのBD-rateを補間して描かない。

`aligned_fast16`の8更新保存→16更新再開と、`continuous16`の連続16更新で、モデル、Optimizer、訓練Generator、Torch/NumPy/Python/CUDA RNG、Archive、best値が完全一致。計測秒数・キャッシュ回数・実行設定のパス等は一致対象外。証拠は`resume_comparison.json`。

Checkpointは初期・最新・Episode・診断probe最良・正式Validation最良を区別する。`best_probe`は各固定訓練条件の両軸非劣化＋平均RD改善のみであり、正式なBD-rate最良モデルではない。

## 9. 変更ファイルと保護

|ファイル|変更内容|
|---|---|
|`experiments/route12/run.py:main`|明示フラグ`--half-rd-policy`の独立プリセット|
|`half_schedule.py:schedule`|予定Step半分までのcosine探索率・後半LR|
|`adaptive_actor.py:ContextActor/distribution`|継承Tanh特徴上の144パラメータ残差|
|`counterfactual.py:update`|広域→近傍探索・後半LR適用|
|`shared_training.py:update`|任意の基本探索停止・greedy prefix・日程共有|
|`fixed_monitor.py:measure/record`|探索なしActual、重複Step防止、RNG保護|
|`shared_run.py:main/train`|引数、probe、予算見積、診断best保存|
|`safe_monitor.py:render`|固定probe縦並び図|
|`shared_runtime.py:publish`|日付別probe CSV/PNGリンク|
|`half_tests.py`|日程・初期等価・表現・RNG/再記録検証|
|`HALF_README.md`、`README.md`|起動・再開・設計・検証範囲|

作業前ソースtar・Git状態/差分・62項目SHA・既存最新/参照Runのコピーを独立実験フォルダへ保存した。保護対象の旧Run Checkpoint/CSV/設定/PNG、train.pyに変更なし。Gitには作業開始前から大量の未コミット差分があり、すべてを今回の変更として扱わない。他Route、Codec、Decoder、稼働中プロセスを変更・停止していない。

今回の変更に関連する26単体テストが合格。保存再開と複数EpisodeのCPU Actualは別途実行しており、単体テストだけを性能根拠にしていない。

全短期対照・連続/再開確認を合わせて88 Iterationを実行した。新規Actualは訓練/probe計28件、最初の全9点評価9件、幅限定版の再評価0件、合計37件。キャッシュ再利用により同じ入力を再符号化していない。幅限定版の16Step時間合計は29.99秒（平均1.874秒、中央値1.744秒）、別途probe計53.92秒と初期化・図生成・評価時間を要した。幅無制限版の新規Actual混在16Stepは計83.74秒であり、両者の時間差を幅制限による高速化と解釈してはいけない。cold/warm・入力範囲が異なる旧Route10との同条件速度比は今回未測定。

## 10. 実行方法と残る判断

[短い実行README](../experiments/route12/HALF_README.md)を参照。新方式は次で新規開始する。

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --half-rd-policy --cf-width-support --episodes 100 --steps-per-episode 100 --validate-every 10
```

旧`052625`へのresumeは別schemaのため不可。新しいRunから再開する。今回は長期訓練を実行していない。このコマンドは次の研究試験を行うための設定であり、長期非劣化を実証済みとして推奨するものではない。

今後は、①訓練外系列の固定probeと複数学習seed、②全9点の正式Validation非劣化、③後半の候補保持/Regret悪化への対処、④初段・Scorerの凍結解除を一要素ずつ比較、の順に確認する。半分までlossを下げるための人工的調整は行わない。

## 11. 証拠ファイル

独立実験ルート：`/data/maejima/log/independent_experiments/route12_half_20261228`

- `sources_before.tar`、`before_sha256.json`、`git_before.txt/.patch`：作業前保護。
- `protected/latest/`、`protected/reference/`：既存Run保護コピー。
- `log_comparison.json`：最新/参照の集計。
- `learn16/`、`frozen16/`、`aligned16/`：不採用の初期対照も保持。
- `aligned_fast16/`：最終候補16更新、probe、全15PNG、Checkpoint。
- `aligned_frozen16/`：同じ日程・重み固定対照。
- `continuous16/`、`resume_comparison.json`：連続/再開検証。
- `rd_best_run/`、`rd_best/`、`rd_best.log`：全9点Actual評価。
- `supported16/`、`supported_equivalence.json`：訓練幅限定残差の追加16更新と学習結果一致。
- `rd_supported_run/`、`rd_supported/`：追加修正後の全9点Forward評価。
- `results_summary.json`、`analyze_results.py`：集計と保護検査。
- `tests_final.log`：26テスト。
- `this_turn.patch`、`sources_after_sha256.json`、`git_after.txt/.patch`：今回の独立差分と変更後状態。Route12が作業前からGit未追跡なので、Git diffだけでなく作業前tarとのファイル単位diffを保存した。

旧正式基準は固定D1 −3.431876%/D2 −4.069209%、開発D1 −3.536262%/D2 −4.406932%を維持する。同条件の4指標非劣化を今回達成したとは報告しない。
