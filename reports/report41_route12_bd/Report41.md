# Report41：観測Prune適応と実測BD-rate方策勾配の実験経路

2026-12-29。**正式訓練はNO-GO。依頼された最終システムは未完成。** 調査だけでなく独立コードを実装し、単体・回帰・実点群の更新0試験を行った。観測Adapter/fuseの実編集への接続、段階移行gate、正式Validation/最良選定、一致する最新版での実点群9点BD更新・保存再開・学習改善は残っている。新経路を既存正式版へ置き換えていない。

## 1. 実装した構成と保護

入口：`python -B train.py --test_route 12 --bd-curve-policy`。run.pyの変更は明示分岐3行のみ（run_before.py参照）。False/Route10/half/shared/staged-jointの既存分岐・本体は保持。R38最終joint12ファイルのSHA一致はprotection.json。既存PID573683の訓練は停止/再開していない。新規GPU実行なし、長期訓練なし。

|ファイル|実装した役割|
|---|---|
|bd_observer.py|凍結42から候補Actor MLP289＋Proposal MLP289を複製。共有native/探索6要素は固定。Prune以外のlogit/Amount/poolは凍結モデルが計算。インスタンス内の候補順序呼び出しだけを差し替える|
|bd_point.py|joint updaterの独立派生。点ごとのBackward/stepを行わず、生成に使った有効logp・KL・Actual行・候補を返す。greedy提案のlogpはPGに入れない|
|bd_objective.py|9条件の厳格Akima/PCHIP、BD-PG、同一曲線の反実仮想BD教師を計算。途中のparameter更新、欠落点、順序違いを拒否|
|bd_run.py|同一重みで9点収集→BD損失→一回更新。独立出力、部分曲線の診断保存、モデル/Optimizer/EMA/RNG、コードmanifest、CSV/PNG|
|bd_prefix.py|384ch融合前の厳密cache＋学習suffix再計算のutility。prefix固定/evalを検査。実観測のPruneグラフへの統合は未完|
|bd_tests.py|曲線目的から勾配/更新、途中重み変更拒否、無効曲線、prefix cache、Prune/他操作の隔離、RNG、prefix確率の正規化|

**部分学習はWhere578だけ。** 元の観測625792は固定し、学習する578＋固定6の複製を加えるため、現実験の前処理総数は644646（644062＋584）、最大学習対象は編集17598＋578＝18176。参照は元の凍結モジュールを共有し二重計上しない。学習可能数と実効更新数は別。Adapter2344/fuse57920を形式的に登録して割合を上げていない。

## 2. 条件付き観測方策

凍結モデルのPrune logitをs0、同じ固定候補特徴上の継承MLPをgθ/g0とし、`sθ=s0+gθ−g0`。更新0のgreedyで元の順位を保つ。提案MLPの中心化softsignも明示して計算。推論時にもこの凍結基盤＋学習残差という構造を使い、隠れた最適Planの読み込み/重み置換は行わない。

PruneだけGumbelで順位を標本化し、実際に試行したprefixのPlackett–Luce log確率を計算。棄却された試行も含み、未訪問suffixは周辺化する。Add/Adjustは同じ凍結分布・決定順を使う。Pruneによる競合で後続操作の実現結果が変わることと、そのlogitが変わることを区別する。実際にRoute12が消費するのはPrune Plan。

旧`_joint_policy_log_prob`は学習に使用しない。観測Forward内のfork_rng/seed42が各条件の探索乱数を巻き戻す問題を避け、外部Generatorを使う（基本/後段と同じ保存対象RNG）。同じ曲線の9点には進行するRNGを使い、各条件の確率を条件付きで積み上げる。

最終追加したKLは同じ初期合法pool上の参照/現在Categorical KLをlog_softmaxで安定計算する。全prefix累積の比率計算には深いsuffixでunderflowする可能性があるため採用しない。初期状態上の正則化であり、全軌跡/最終Plan分布の厳密KLとは呼ばない。実運用での尺度/係数効果は未検証。

## 3. BD-rateを主目的へ反映する方法

一つの学習単位を同じフレームの9条件（1/1.25/1.5/1.75/2/2.25/2.5/3/4）とする。収集中は全パラメータを固定する。曲線をまたぐ古いlogpは再利用しない。

\[
J_{BD}=0.5(B_1+B_2)/2+0.5\max(B_1,B_2),\quad
L_{PG}=(J_{BD}-b_{\rm history}(X))\sum_{q=1}^{9}\log\pi_\theta(z_q\mid X,q,\text{history}).
\]

J_BDの単位は**パーセントポイント**。最終コードは最初だけ同じ更新前の重みで探索なし9点曲線を測りbaselineを初期化する。global/専用RNGを復元してから標本化し、以後は過去曲線のEMAを更新前baselineとして使う。baselineは現在の標本行動と独立な履歴の関数なので、過去方策の曲線値をcontrol variateに使うことと、古いlogp/RD点を現在の報酬曲線へ混ぜることは異なる。後者は行わない。毎更新にgreedy9点を増やさず、目的のBD-PGを維持する。旧v4診断は初回baseline0で、両者を同一実験として合算しない。BDは非微分可能な実測定数だが、log確率の微分を通じて方策を更新する。BD定数を損失に足すだけの実装ではない。

主ストリームと付加情報を含む既存Nativeのphysical bits、Original GT対最終復号D1/D2を用いる。BDは共通分母によるrateの一様スケールに不変なので、旧APIへ全行の`bpp=bits`を渡して共通スケールにし、編集点数由来の分母を混ぜない。出力の実bpp記録とこの内部正規化は別。

Akimaが主目的、PCHIPも有効であることを必須とする。strict_status無効、非単調性による無効、共通範囲不足、重複品質等では**全点を保持して更新前に停止**。点や系列の任意除外、raw診断値での成功扱い、欠落点の補完はしない。この停止規則は無効曲線への罰則を学習する方式ではなく、その頻発時には訓練が進まない制約を持つ。

補助は既存の基本/後段方策KL、観測prefix KL、Scorer Huber。Scorer教師は、同じ9点中の対象点だけKeep/候補の実測値へ差し替えて求めるD1/D2の**全曲線BD利得**。追加Codecは不要。無効な反実仮想には回帰教師を作らない。選択された主曲線自体が無効なら全更新停止。旧単点JのHuber/順位をBD主損失へ無条件に混ぜていない。Scorer rankingは新実験では未接続。

初期LRは基本1e−5、後段1e−4、観測1e−6、AdamW decay0。各Optimizerでclip1。前処理全体の一括clipではないが、現在の基本側は6群まとめたclipであり、最適なmodule配分の検証は未完。単点Jは診断ログとして残し、主PGの報酬へ使わない。

## 4. 検証結果と失敗からの修正

- `tests_final.log`：単体・既存回帰36件（最終実行ログ参照）。合成RD曲線の−4%を計算し、そのBD-PGだけで非ゼロ勾配とOptimizer更新を確認。**合成fixtureであり新規Actual改善ではない。**
- `observer_zero.json`：実loot幅1.75で既存/新観測のfull整数集合・Prune集合が一致、登録対象578。Codecストリームや正式18条件の同等性ではない。
- 初期実装で継承元のrequires_grad=FalseがProposal複製に残り289しか学習可能でなかったため修正し、凍結継承を模した回帰を追加。
- controllerの同一関数が二つの別名で公開されていたため、インスタンスpatchのsource契約を別名対応に修正。旧クラス定義は変更していない。
- 点updaterへ観測Optimizerまで渡して`Models.observer`を探すエラーを修正。点collectorへはfirst/secondだけを渡し、観測は曲線commit側で更新する。
- Actor greedy提案のlogpを報酬に混ぜないよう修正。観測のseed42巻戻しを独立Generatorへ変更。無効曲線のテストはbpp/physical bitsの統一も確認。

CPU実点群の9点試行は`cpu_curve*.log`に失敗・中断も含めて保存した。v3はRNG対応の不備を発見したため今回の診断だけを中断し、v4を別Runへ分離。既存ユーザーRunは操作していない。実点群試行中に参照共有/KL/audit/evaluation隔離等も改良したので、v4と最終ソースを同一revisionと扱わない。

v4ではCPU実測9点から一回の更新が完了した（以下）。ただし、**正式な学習前後BD-rate、A/B/C同予算比較、最終コードの連続/再開一致は未完了。** 学習効果や−5%を主張しない。R40の初期/4000の7/36変化点は同レポートのCSVを再利用。longdress等のレート微減＋品質低下という問題を、本実装が解決したという証拠はまだない。

## 5. 段階的解凍・高速化の完成度

実行CLIで選べるのはfixed/whereだけ。編集6群/後段Core・Residual・ScorerとWhereを同じ9点報酬で更新するpilotを実装したが、現行スケジュールに相当する自動解凍/開発非劣化gateは**未実装**。固定割合の段階追加だけで完成扱いにしていない。

adapter/fuseを学習するには、学習特徴がfixed pool上のPrune scoreにだけ届く接続と、他操作/Amountの固定出力を保持する経路を作る必要がある。現Whereはfeatures.detachにより固定文脈を厳密に保つため、単純にAdapterを解凍しても届かない。FusionPrefixは384chの固定prefixをcacheし、suffix再計算・suffix勾配・prefix重み変更時の失効を単体確認。さらに実際のPointTransformerクラスでも出力の完全一致と融合末尾57920中16132要素の感度更新を確認した（fusion_real_class.json、人工入力の出力感度試験でありBD学習ではない）。ただし、これだけで実観測の特徴学習が成立したとはいわない。

worker常駐と既存同一Codec入力のphysical cacheは利用。観測の学習出力は固定出力cacheへ入れない。新規Codec一回はCPUで数十秒になり、曲線commit時間は9環境Step分＋Backward。R38の限定warm1.8秒と比べて高速化を主張しない。性能改善幅あたり時間は改善未確認のため算出不能。

## 6. ログ・checkpoint・評価

curves.csvには9点完了位置のTraining Step、曲線数/Optimizer更新数、D1/D2、J_BD、PG loss、最適化loss、時間/Actual件数を別列に保存。曲線ごとのJSONに全点、候補、最終bits/PSNR/単点J、parameter更新数を保存。greedy baselineの9条件は訓練Stepへ足さず、baseline_environment_steps/総environment_stepsへ別記する。最新版はBD-PGのみの勾配監査と補助込み監査も区別する。PNGは9点曲線（現在1Episode）完了時のみ、measured_bd/optimization/timeに分ける。未完成曲線へBDを補完しない。

評価は`--mode evaluate --output NEW_DIR`で訓練とは別保存。実装初期の評価が訓練Checkpointへ書き戻す危険を除去した。初期/latest、Optimizer、RNG、EMAの保存は実装したが実点群でのresume一致は未検証。正式な開発全体の自動Validation・D1/D2双方非劣化によるbest保存は未実装で、訓練曲線最良をbestへ昇格させない。

## 7. 教授指摘と正式化までの必須作業

`02_issue_plan.csv`は全97原文・locator・既存判定を保持し、今回の実装範囲と未完を追記。コード存在でAへ変更しない。共同学習・損失・計算時間の証拠は部分的に追加したが、学習寄与/独立性/祖先履歴/公開環境/権利/参考文献/AI手続は解決していない。論文本体は編集しない。

優先順：
1. 最終revisionで9点の実点群BD-PG単独勾配/更新を確認し、同コード連続/再開と観測確率の対応を検証。
2. 更新0のhybrid全18条件と開発9点。GPU競合を避け、既存訓練を停止しない。
3. 固定旧J / 固定BD / Where学習BDの同初期・同Actual予算比較。探索なし前後評価を行う。
4. 改善の根拠がある場合だけAdapter接続→384ch prefix/融合末尾接続を実装し段階gateを統合。
5. 自動開発Validation、双方非劣化best、全依存のsource/checkpoint記録、グループ評価を完成。

**開始可否：NO-GO。** 起動可能な実験CLIと、依頼の正式訓練システムの完成は別。開始・再開・評価の実装済みCLIは`experiments/route12/BD_README.md`。今回は短期診断コマンドのみを掲載し、未検証の長期条件を推奨しない。

## CPU実測v4：9点の曲線報酬による一更新

`cpu_curve_result.json`、Run=`/data/maejima/log/independent_experiments/report41_cpu_curve_v4`。同じ初期重みの9点を収集し、一回だけOptimizer更新した。探索曲線であり、学習後の決定論的推論性能ではない。

- Akima D1 −2.271108%、D2 −2.365414%、J_BD −2.294685。PCHIP D1 −2.295909%、D2 −2.360154%。
- 567.97秒/Optimizer更新、新規Actual32。初期基準9点準備を含むCPU診断。単点Stepのwarm時間とは比較しない。
- 基本Root7009/Prune530/Fine1218/Top913/Local Actor2308/Selector1010、後段Actor578/Scorer554、観測MLP322要素が変化。観測の登録578すべてが同じStepで非ゼロとは限らない。
- 補助込みclip前grad norm：基本173.801、後段.02154、観測241.792。PG loss122284.49は長いPrune prefixのlog確率和とpercent単位のAdvantageに由来する。最適化Lossの大きさをBD改善量と呼ばない。

初回baseline0の分散が大きいため、最終コードは同重みgreedy曲線baselineへ変更した。v4は初期の勾配/更新疎通の証拠で、最新版の効果や旧方式との性能優劣の証拠にはしない。新baselineの診断は別Run v5で実施する。

## v5/v6の原因切分けと学習後評価

v5（greedy baseline導入）は探索曲線がv4と同値。初期greedyのJ_BDは−3.452907906841、探索J_BDは−2.294684716934。悪い探索行動のAdvantageは正になり、損失最小化がその確率を下げる向きへ変わる。PG lossの符号変化はbaseline設計の変更であって、性能改善ではない。v5は646.40秒、新規Actual29。

**v5の追加ActorにはBD-PG勾配がゼロだった。** Active幅1.75以上の全点でproposal_exploration_branch=Falseとなり、Actor更新は補助項由来だった。これを「全段がBD報酬で学習」とは報告しない。最終修正は、訓練かつepsilon>0のとき追加2提案を既存方策から標本化する方式（uniformで悪い候補を選ばせる方式ではない）。epsilon0・評価時は元のgreedy。未学習対照`--learn none`も追加したが、その実点群対照比較は未実施。

v6で三者のBD-PG疎通を確認（cpu_curve_v6_result.json）：

|区分|BD-PG単独の非ゼロ要素|BD-PG norm（clip前）|補助込みnorm|
|---|---:|---:|---:|
|基本6群|13044|255.1661|255.1661|
|追加Actor（ScorerはPG対象外）|726|4.64012|second全体4.64036|
|観測Where MLP|322|324.2814|324.2814|

実変更は基本Root7009/Prune530/Fine1218/Top913/Local2364/Selector1010、追加Actor core582＋residual144、Scorer554、観測322要素。v6は590.06秒、Actual30。探索曲線D1−1.514175/D2−1.275149%。v5との差は提案探索方式の違いであり、学習による改善/悪化の比較には使わない。各Runは同じ初期から独立した一更新で、3更新の連続学習ではない。

|探索なしCPU評価|Akima D1|Akima D2|J_BD|PCHIP D1/D2|
|---|---:|---:|---:|---|
|v5一更新後|−3.489198%|−3.440811%|−3.452907906841|−3.557525/−3.443929%|
|v6一更新後|−3.489198%|−3.440811%|−3.452907906841|同上|

両方とも初期greedyの**統合J_BDと一致し、改善を検出できていない**。予備v5/v6は初期greedyのD1/D2個別値・全RD点を保存していなかったため、個別軸の前後一致はscalarから逆算して証明しない。最終コードはinitial_greedy_rd.jsonへ初期の全9点/両軸を保存する修正済み。CPU値が過去報告の値と一致してもhybrid等価性の代替証拠にはしない。

v6後の評価は180.51秒、Actual2。v5後は497.67秒、Actual18。前者は不要な評価用教師/重複baselineを削除した版で、重み・cache条件も異なるため63.7%の同条件高速化を証明したとはしない。Baselineのearly-cache probeはActual上限1で失敗し、効果未確認のoverrideは最終コードから除去。評価値を合わせるために別入力のcacheを強制流用していない。

観測のみの固定診断（observer_policy_probe.json、R40のloot幅1.75 descriptor）：TV=0→2.97344e−6、KL=0→3.27288e−8、試行prefix560、境界margin=1.50055e−5→1.46925e−5。Prune560個の集合hashは同じ。更新は分布を動かしたが、この入力で決定的な編集は動いていない。top1 margin.473は複数Pruneの採否境界ではないので、これだけで停滞を説明しない。単に更新数を増やす前に、この境界と有効候補のRDを調べる。

最終修正では残差を`base+(current-reference)`の順で計算し、初期の微小な丸め差を除いた。最新版の実点群観測zeroはfull/Pruneとも一致、unitではtiny logitsも厳密一致。物理v6の後にこの数値修正・ログ/manifest/評価I/Oを反映しており、**最新revisionのhybrid18条件・保存再開・全曲線物理再評価は未完**。Sourceが異なるRunを無条件でresumeしない。

残る最優先は①Adapter/fuseをfixed pool上のPrune scoreへ接続する実装、②同条件A/B/Cと両軸の開発評価、③段階gate/自動Validation/best保存、④最新版hybrid回帰/再開一致。現時点で正式採用/長期開始GOにはしない。

## 最終監査メモ

最終回帰36件合格、BDファイル6個compile/CLI help成功、既存joint12ソースと祖先Checkpoint12個はSHA一致。独立CPU Runの15PNGをPillowでverify/load済み（protection_final.json）。全97項目の一意性を確認。実行器prefix IDと生成器のindex列が一致しない場合は更新前に停止する検査を追加し、実点群診断でも一致を確認した。

本実装のPG lossは、厳格BDが定義できた曲線のscore-function更新である。無効曲線を含む全方策supportに対して完全な期待目的を定義した最適化器とは主張しない。現状は無効時停止であり、事前定義した制約違反目的または有効性を保証する方策の設計は別の未完事項。ricardoの基準自体が無効な場合も値を補完しない。

最終コードでのポイント収集ログは単点J由来の旧PG/Scorer/Regretをdiagnostic_single_j_*へ明示し、更新に使うBD-PGと区別した。観測TV・初期pool KL・prefix境界margin・実行ID列も保存する。物理v6の後にログ/厳密zero残差/参照provenance照合/訓練分割guard等を反映したため、最新版での全物理回帰はまだ必要。

旧RunのCheckpoint/log/訓練は変更しておらず、新規長期訓練も開始していない。今回の成果は実測BD-PGの独立実験経路であり、観測特徴層まで含む正式な段階的共同学習システムの完成ではない。
