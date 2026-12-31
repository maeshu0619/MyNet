# Report43：前処理全体の実測BD共同学習・実装と短期検証

2026-12-30。正式長期訓練：**NO-GO**。8曲線後の探索なし訓練lootは両軸改善したが、開発4平均はD1 −3.536262→−3.521209%、D2 −4.406932→−4.421223%で、D1非劣化を満たさない。実装と上限付きCPU試験を進めたが、学習可能割合・勾配・重み更新を性能向上の証拠にはしない。新規hybrid評価は、他ユーザーのGPU使用を避けるという指示に従い未実施。旧Route10/Report42最良を正式な代替として保護する。−5%達成の主張はしない。

## 1. 再開位置、資産保護、revision

Report35/35-1/36の原文・祖先履歴、Report40の観測構造、Report42の更新0/データ分割・D2出所を再利用した。教授の18頁チェック報告全文と全97原文列を照合し、最新68頁論文との版違いを維持した。両PDFのSHAと変更無しは`pdf_provenance.json`。旧78頁版の未取得原本を現在の論文と同一視しない。

独立入口は`train.py --test_route 12 --full-bd-policy`。既存ソースへの追加は`experiments/route12/run.py`の明示的3行dispatchのみ。`planning_input.py`等の開始前差分はユーザーの既存変更として保存した。元models、Codec、False/Route10/half/shared/joint/Report42 BDは変更していない。プロセス内observer補正は新経路だけ。`before_hashes.json / git_before.patch / before/`と終了時の`protection_final.json`を参照。

|revision/Run|用途|扱い|
|---|---|---|
|V2/V3 CPU pilot|観測の全点探索、epsilon適用、追加Actor信用ゼロを診断|保存済みの別設計。V4の8曲線結果と混ぜない|
|V4 `report43_cpu_full_v4`|全観測・編集、条件別信用＋追加Actor条件付き平均化、8曲線|性能比較の学習側|
|V4 `report43_cpu_curve_control`|同じ初期・seed・入力・探索・8曲線・Actual上限で全曲線共通信用|対照。学習範囲は同じ全体解凍で、旧Report42そのものとは違う|
|V4 `report43_cpu_split_v4`|1→2曲線再開|連続2との数値比較|
|V5 `report43_cpu_auto_v5`|研究段階移行、最小曲線数、現在の環境guard、Forward読み取り監査|V4と分けた段階試験|
|V5 continuous/split|現在revisionの保存・再開|完了した結果だけを追補に記載|

Runの基底は`/data/maejima/log/independent_experiments/`。各Runに`source_snapshot/sources.json/config.json/provenance.json`、初期/最新/bestを保存。V4評価は検証したsnapshotを`report43_v4_code/myNet`へ独立復元し、元のguardを無効化せず実行した。元モデル内容と絶対パスを署名する継承Selectorに対するasset-root adapterは記録付き。第三者環境への完全可搬性の証明ではない。

V5では、初期化中断の参照分布復旧、段階移行直後のlatest保存、研究warmupとminimum-stage-curvesの統合、固定段階内だけのEncoder cache維持、環境/外部Codec実装・重みの固定guard、RNGを変えないプロット、CSV再描画を追加した。主BD推定式を変更したrevisionではないが、厳密なsource guardがあるため旧Runへ暗黙適用しない。

### 変更ファイルと関数（V5）

|ファイル（experiments/route12/）|対応位置・役割|
|---|---|
|run.py|main、新フラグの3行dispatchだけを追加|
|full_run.py|parser:34、audit_grad:86、main:133、内部collect/deterministic。9点transaction、Optimizer/保存再開、開発選定と監査|
|full_observer.py|FullObserver:30、attach/amount/order/score/set_stage。現在の元42の勾配・操作確率・解凍・cache制御|
|full_point.py|proposals:18、_update:36。共通編集器を呼び、棄却を含む実際の提案log確率を収集。ここでは更新しない|
|full_credit.py|replacement_credit:5、policy_loss:23、conditional_actor_credit:28。量子化条件別・追加採択コインの信用|
|full_objective.py|scorer_losses:5。全9点の測定候補だけによるBD利得教師|
|full_control.py|ResearchGate:6。研究用解凍を正式採用と分離|
|full_monitor.py|csv_history:7、render:30。実Training Step・PG/BD分離、RNG安全なEpisode描画|
|full_codec_guard.py|check:64。外部Codec実装53ファイル・3重みを照合、元Codecを変更しない|
|full_replay.py|MeasuredReplay:6、CacheOnlyPreview:29。既存hybrid計測の読み取り専用照合、miss時は新GPU処理へfallbackしない|
|full_tests.py|FullTests:11。信用・尤度・gate・cache・入出力/描画の新規試験|
|FULL_BD_README.md|現在の入口・検証済みコマンド・未達条件。旧BD_FORMAL_READMEは上書きしない|

独立した診断/書き出しコードは本reportディレクトリ内。export_rd.pyは原物理row・side header・品質契約を検証してCSV/BDを再生成し、export_revision.pyは旧source guardを保持してsnapshotを復元する。新規の再生成可能cache約550MBは本ディレクトリの.gitignoreで公開対象から除外し、既存の17GB級履歴や実験資産は削除していない。

## 2. Network全体と固定の範囲

```mermaid
flowchart LR
 X[入力PLY・整数量子化] --> O[観測Encoder 432096]
 O --> A[Adapter 2344・操作head 56064]
 A --> P[Add/Prune/AdjustのAmount・Where・競合]
 P --> B[Prune観測Plan・基本編集6群]
 B --> S[Anchorと多重解像度状態再計算]
 S --> T[追加Actor 最大2提案・Scorer・Keep]
 T --> F[Plan統合・元Voxelへ一括適用]
 F --> C[固定SparsePCGC・復号]
 C --> R[元GTに対する物理bits・D1/D2・9点BD]
 R --> L[観測/基本/追加ActorのBD-PGとScorer教師学習]
 L --> O
 L --> B
 L --> T
```

N0/N1保持は追加編集が現在Anchorに対して満たす制約であり、観測Pruneや基本Countで元入力から点数が変わることと区別する。訓練72点すべてで追加編集後のN0/N1がAnchorと一致した（count_invariants.json）。

最終編集の一括適用と、内部の候補生成・仮編集・Native/SRプレビューが複数段階あることを区別する。観測は単なる特徴抽出器ではなく原子編集提案器。Route12が消費する観測PlanはPruneだが、Add/Adjustは先行競合や試行を通じてPruneへ影響し得る。従って潜在行動の確率を削除せず記録する。

観測特徴を基本/追加の全MLPへ直接連結した設計ではない。観測の編集結果と再計算したCodec/幾何構造を介して後段の状態・候補が変わり、共通の最終BD報酬で更新される階層的方策。固定Codecを微分可能にしたという意味のend-to-endではない。

現在前処理は**644,062**要素、学習上限**508,102（78.8902%）**。観測625,792と編集18,270。Report42の704,910は固定原観測に加えてWhere584/Adapter2,344/fusion57,920の適応用コピーを持つ別構成。本方式では現在の元観測を直接更新し、この推論用重複コピーを持たない。割合の増加には本当の学習範囲拡張と集計対象の違いがある。

|研究段階|学習可能|Observer Optimizerへの登録|説明|
|---|---:|---:|---|
|1|17,598|490,504（固定中）|編集6群＋追加Actor/Scorer。固定中の観測はgrad無し|
|2|73,662|490,504|観測head/Amount/Where/特徴gate 56,064を追加|
|3|508,102|490,504|Encoder432,096＋Adapter2,344を追加|

`optimizer_updates`は共同更新ラウンド数で、各ラウンド内にfirst/second/observerの最大3回のAdamW step呼出がある。固定中の観測は呼出されてもgradが無ければ更新されない。編集Optimizer登録17,598は各段で共通。観測Optimizerへ将来解凍する重みを登録しておくことと、その時点の学習可能数は違う。解凍前の勾配/Adamモーメント更新を捏造しない。Optimizerを段階ごとに作り直さず、既存モーメントと学習率を継承する。

固定観測135,288の全内訳・名前は`observer_inventory.csv`。actuator2,439、cost_attributor20,168、cause584、policy_module20,935、network_only_codec_policy22,122、network_k_proposal_policy28,606、single_plan_student25,489、algorithmic_proposal_selector6,227、full_cloud_amount_selector8,718。別モード互換性・無効な損失経路を理由に固定する。actuator2,114要素は読み取りがあるがBD主目的への接続は未確認で、無根拠に解凍しない。Rootのdecision576＋dual96＝672も現経路で未使用のため固定。

観測bufferは現在のstateで1,533、編集232。Report40のbuffer4,679という記述を今回の厳密stateと一致すると扱わない。BN統計はeval固定だが有効なaffineは学習対象。外部SOPA1,251,217、SR209,921、AE1,498,849は別集計。AE=0ではAE/SLNEを実行していると説明しない。

## 3. 学習確率、信用割当、補助損失

詳細な導出と実装対応は`design_notes.md`。`FullObserver`はencoder_0grad/no_grad/detachを新経路内で補正し、正規化の元Forward値を維持しながら現在特徴の勾配を接続した。ゼロRMSのsqrtの微分も有限にした。単なるrequires_grad変更ではない。

観測Amountは3操作のCategoricalと正のbinに条件付けたNormal。Whereは全合法poolのGumbel/Plackett–Luce順位。実際の温度とlikelihoodの温度を一致させ、棄却・競合を含むexecutorの全試行prefixを照合する。初期Amount付近への固定soft prior、Where境界の初期分布依存温度と2%広域温度は**訓練用の明示した事前知識**。候補支持は残す。推論時に初期モデルの最良Planを強制しない。

qごとに独立した乱数系列を作り、9点収集中の重み版を検査する。epsilonは観測・基本・追加提案の探索コインへ作用し、探索しない決定論的枝のscoreを誤ってPGへ入れない。εは固定horizon中点までcosineでfloorへ落とす。その後floorを維持し、途中停止に合わせてスケジュールを圧縮しない。

\[
J_{BD}(C)=\tfrac14(B_{D1}(C)+B_{D2}(C))+\tfrac12\max(B_{D1}(C),B_{D2}(C)).
\]

観測・基本の信用は初期greedy実測点へのqだけの差し替えで
\(A_{o1,q}=J(C)-J(C_{q\leftarrow R_q})\)。追加Actorは現在基本行動で実測したAnchorをbaselineとし、提案に条件付けた実際の採択コインをRao–Blackwell平均化する。

\[
\bar A_{2,q}=\sum_s\rho_q(s\mid\text{提案})J(C_{q\leftarrow s})-J(C_{q\leftarrow H_q}),\quad
L_{PG}=\sum_q\{A_{o1,q}(\log p_o+\log p_1)+\bar A_{2,q}\log p_2\}.
\]

Anchorは基本行動に依存するため基本/観測のbaselineにはしない。他8条件の独立性を利用し、**平均RD点のBDではなく候補ごとの非線形全9点BDを平均**する。追加Actorは提案確率を学習し、ScorerのargmaxをPGと呼ばない。候補がKeep採択になっても提案の有効信用が消えない場合がある。全曲線共通Advantageは`--credit curve`で保持した。

\[
L=L_{PG}+0.10L_{KL,1}+0.02L_{KL,2}+0.01L_{KL,o}
 +0.15L_{Huber}+0.04L_{rank}.
\]

Scorer教師は実測有限候補のq差し替えによるD1/D2 BD利得。回帰・順位による更新でありPGではない。観測KLはAmountと実試行prefixの最終試行直前の同一残余pool（n−1件を除外、n=0は全pool）の条件付きKLで、全順位の厳密KLと誇張しない。古い経験のlog確率をon-policy PGへ流用しない。完全な全行動空間期待値、BD補間の通常微分、単点J最適化のいずれでもない。

実曲線のstrict無効は全点を保存して更新前停止。差し替え曲線が無効の場合は記録し、現在対象行動と独立な過去EMAのbaselineへ戻す。追加条件付き平均化の無効時は標本信用へ戻す。任意点の除外/補完なし。明示的penaltyは別制約コストで、BD=100%等とは報告しない。

## 4. 実効学習監査と勾配バランス

`training_summary.json`にV4の8曲線すべての主目的単独・補助込み・clip後norm、非ゼロ/更新数、相対更新量、LRを保存。Scorer以外の全編集群と観測3群でBD主目的由来の非ゼロを確認した。全要素に常に非ゼロがあるわけではない。最初の曲線で追加Actor主PGが0だった問題は、探索コインと量子化幅制約の組合せによるもので、条件付き平均化導入後も標本枝が無ければPGは0と記録する。

|群|総数|学習可能・総損失graph present最大|BD-PG非ゼロ最大|1曲線の実更新最大|
|---|---:|---:|---:|---:|
|Root|9,505|8,833|7,009|7,009|
|Prune|650|650|554|554|
|Fine|1,474|1,474|1,282|1,282|
|Top|1,322|1,322|889|888|
|Local Actor|2,717|2,717|2,364|2,420|
|Selector|1,202|1,202|1,042|1,042|
|追加Actor|774|774|726|726|
|Scorer|626|626|0（教師学習）|554|
|観測Encoder|432,096|432,096|284,673|276,582|
|Adapter|2,344|2,344|1,416|1,406|
|観測head|56,064|56,064|28,081|24,646|

初期→8曲線の最終差分は321,874要素。Encoder281,180、Adapter1,415、head24,806等。最大登録508,102と実変更321,874は別。ForwardはhookとParameter属性読み取りを併用したが、ParameterListの手動アクセス等は読み取り計測だけでは漏れる。表のgraph presentは実計算グラフの証拠、非ゼロは別である。個々の重みの最終BDへの因果効果を全508,102要素で証明したとはしない。

曲線2のhead生norm64.969→clip後約1、Encoder0.0763→同値、Adapter約2.22e−5。8曲線でhead clip5回、Root4回、Local Actor3回、Encoder0回。モジュール別clipのためheadがEncoder全体を一括縮小しない。相対更新最大はhead7.41e−5、Encoder4.72e−6。normの差だけでLRを上げず、効果と安定性を分けた。

`feature_learning.json`は独立した同一loot幅1.75 greedy Forward。粗特徴相対L2変化2.978%、Adapter後2.155%、3操作の試行prefixが変化、Prune560→573。Amount binは3操作とも同じだが連続meanは変化した。特徴・操作が変化しないという停滞は解消したが、これだけでは性能改善ではない。

## 5. 初期回帰、保存再開、cache、推論

- `tests_verified.log`: **69試験合格**。旧shared/joint/BD等も含む。Gumbelの全列挙/標本頻度、Normal score、棄却提案の尤度、非線形信用、条件付き平均化の期待勾配、研究/採用gate分離、RNGとCSVプロット等。
- `initial18_final.json`: V4 Forwardの候補順・候補Plan・採択・最終Plan・physical bits・stream/復号hash・D1/D2は、保護された既存hybrid18点に一致。ただし**CPU Forward＋保存済みhybrid実測の照合**で、新規hybrid評価ではない。
- `forward_zero18.json`: 原42とのCPU Forward18点。loot幅1だけ元Encoderのcache hitでhook回数が0対1となった。元データを消さず、`feature_calls_loot_q1.json`で実際に消費する64ch特徴、Adapter/Amount/Where/Prune/出力が厳密一致することを補足した。hook回数の差を数値一致へ改ざんしない。
- `resume_equality.json`: V4連続2対1→2の25項目が厳密一致。重み・Optimizer・全RNG・参照分布値・EMA・BD・Plan・物理出力・主/総/clip後勾配・更新。同じ曲線2で新規Actualありとcache再利用側の差があっても一致した。壁時計時間・run-local絶対パスは同一としない。
- 最新V5も連続2対1→2の25項目が厳密一致（resume_v5_equality.json）。さらにV4対V5の同じ最初の2曲線では重み/Optimizer/勾配/物理出力等22項目が一致（revision_equivalence.json）。V4の8曲線をV5で8曲線再実行したとは扱わない。
- 新規形状`novel_two_spheres.ply`12,728点はCPU推論/符号化2928bitsと元SparsePCGC Decoderの整数集合一致。Keepだったため編集能力の汎化証明ではない。別名の既知実点群では833削除、15288bitsと編集出力を確認。既知形状を未知形状と呼ばない。

生の主/付加stream、復号、入力gridとPlan hashは各物理rowとcurveに保存。学習中の特徴・確率はcacheしない。固定stage1/2だけEncoderの固定出力を再利用し、stage3は全Encoderを再計算する。全Encoder解凍中に384ch prefixを固定cacheすることは不適切なので行わない。元点群KDTree、厳密な実測Codec結果、検証付きNative/SR previewは引き続き再利用する。

## 6. 短期性能比較と停滞原因

8曲線完了のRBと共通信用対照を、同じ初期、loot訓練、seed247、horizon8、探索設定、Actual上限400で比較した。実消費はRB146、対照112で**同じではない**。CPU backend contractは`7fd3e067…`。探索なし開発4×9点の初期と学習後は`development_comparison.json`、最終数値は末尾の追補表。

初期開発平均はCPUでD1 **−3.536262357%**、D2 **−4.406931750%**。Report42 hybridの数値と偶然同じでも、backend同等性の根拠にはしない。基準loot1102の−3.489198/−3.440811と、過去−3.4672/−4.3397は別集計。後者は開発4の基本Anchorのみの平均（half6000）であり、lootの最終結果ではない。出所追跡はReport42§D2関連資料を継承した。

RBの探索Jは−3.3476→−3.4822→−3.2613→−3.3732→−3.4030→−3.4712→−3.5049→−3.4527。単調ではなく、floorへの探索率低下も含むため学習成果としない。訓練72点中、初期から最終Planが変わった55点、うち54点は物理出力も変化、1点は同一物理出力だった。編集変化とCodecにとっての変化を区別した。

新方式の訓練測定候補96件中、両軸利得正43件、Scorerの非正予測による見逃し17件、誤った正予測2件。候補内の全曲線反実仮想Regretは平均0.001693pp、共通信用対照0.001864pp。ただし探索採択も含み、greedy評価の改善量ではない。ScorerのBD利得回帰RMSE0.4018ppに対して実利得は小さい。継承Scorerの解析的prior/単点由来尺度と9点教師の校正、保守的なKeep閾値に課題が残る。

したがって停滞を「観測固定だけ」や「パラメータ数だけ」で説明しない。特徴・Pruneが変化するところまでは改善した。次の論点は、(i)その変化の品質、(ii)Scorerの校正と小さな採択境界、(iii)量子化条件間の非線形信用分散、(iv)訓練1フレームへの適応と開発汎化である。候補oracleの改善をNetwork自身の性能として掲載しない。学習率を無根拠に増やしたり、悪化初期化で改善幅を作ったりしない。

数学的に妥当なscore推定でも、最適化しているのは探索混合方策の期待実測BDであり、決定論的argmax推論のBDと常に一致するわけではない。また、mean＋worst目的の減少は両軸それぞれの改善を保証しない。このためgreedy両軸条件は採用時に独立に検証する。今回の上限8曲線は訓練loot1フレームの短期比較であり、3訓練フレームを使う正式予算や複数seedへの因果的な一般化はしない。

軸の構造にも違いがある。訓練loot1102の初期はD1−3.489198/D2−3.440811でD2が悪い軸、開発4の初期は全フレームでD1が悪い軸だった。本目的は悪い軸の局所係数が0.75、他軸が0.25となるため、この違いは単一フレーム適応の汎化リスクになる。ただし今回の探索8曲線では悪い軸はD1/D2各4回であり、D2だけへ固定された学習だったとは断定しない。層別の因果とデータ偏りの分離には、宣言済み訓練3フレームを用いる上限付き対照が必要である。

## 7. 研究解凍と正式bestの選定

Whereが改善しないと特徴層へ絶対進めない旧循環を解消した。`ResearchGate.research`は最小曲線数・有効PG/更新で**上限付き研究の範囲**を広げる。Stage1は基本と追加Actor、Stage2は操作headの証拠を使う。これは開発性能の悪化モデルを正式採用する許可ではない。

正式bestは探索なし開発4平均について、初期に対してD1/D2双方が非劣化（許容1e−8pp）かつJが改善した場合だけ更新する。Stage別bestも初期に対する両軸条件を緩和しない。Validation無効の診断Runのbestはinitialで、最新モデルと混同しない。独立Testは訓練・解凍・選定に使っていない。祖先42/Rootの全データ履歴が未復元のため、宣言外フレームを完全独立と断言しない。

## 8. 計算時間・メモリ・高速化の限界

`runtime_summary.json`。V4 CPUのRBは平均403.0秒/曲線、中央値430.8秒、p95615.1秒。新規Actualあり7曲線の平均448.9秒、全warm1曲線81.7秒。対照は平均341.0秒、中央値314.7秒、p95611.6秒で、物理評価消費が少ない。これを純粋なアルゴリズム速度差としない。並行診断・サーバ負荷あり。

RBの8曲線transaction3224秒中、Native worker要求2287秒（約71%、包括計時）、観測Forward394秒（約12%）、候補特徴/preview613秒、観測Native957秒。これらは重複するので足し合わせない。収集後のBD信用/教師/監査/Backward/更新/解放は合計43.7秒。単体Optimizer時間とは違う。固定Codecの新規評価が支配的で、観測Forwardをゼロにしてもこの条件で50%削減にはならない。

常駐worker、KDTree/軸順、厳密physical cache、重複候補の同一入力再利用、固定段階の特徴cacheを維持した。点再利用counter比率RB71.0%、対照77.8%はこのRunの値。新規full方式の同条件cold/warm対を揃えた50%高速化は未証明。以前の固定観測のwarm速度やR42 hybrid121秒を全Encoder学習の速度に代入しない。

プロセス木RSS標本peakはRB約8096MiB、対照9290MiB、初期開発9882MiB（OS共有・標本間隔の影響あり）。9条件の観測graphは一更新まで保持し、その後解放する。GPU未使用でVRAM最適化やhybridでのpeakは未測定。

CPU計画値（新規Actualあり449秒/曲線、初期化/Validation/待機を除く）：32曲線3.99h、64曲線7.98h、128曲線15.96h、256曲線31.92h、512曲線63.85h。50%余裕を付けると5.99/11.97/23.94/47.88/95.77h。これは長期実測ではなく条件付き外挿。開発4の実測時間は評価JSONから別加算する。正式hybridの時間は未測定。

## 9. ログとプロット

`curves.csv`のEpisodeは完了curve、横軸は実完了Training Step（9,18,…72）、Optimizer回数は別列。PNGはEpisode完了ごと、RNG保存復元・Agg/Pillow検証・atomic置換。毎点のPNG再生成はしない。実測BD/JとPG/最適化Lossを別図とした。主画像は`validation_d1.png/validation_d2.png/validation_objective.png`、全体最適化Lossは`optimization_loss.png`。

CLI `--mode plot-csv --output NEW_DIR`で既存ログを壊さず再描画できる。欠測のBD/物理変化を架空の0にしない。手動の学習後開発評価は追補図として明示し、訓練中にValidationを行ったようにはCSVへ書き戻さない。最終図の検査結果は`plot_verification.json`。

## 10. 教授の97件・論文修正・再現性

全97原文、以前の判定、今回のコード、客観証拠、残存課題、論文locatorは`02_issue_plan.csv`。**完全解決2、コード/設計＋追加実験14、論文本体修正66、外部依存/権利/再現性8、著者手続の未解決3、証拠不足4**。大分類では完全2、部分88、未解決/判定不能7。97件すべてを解決したとは報告しない。

|対象|今回の根拠・残る作業|
|---|---|
|C3/C4/No1–4|現在の共同BD学習とOptimizer実効性は本コード/監査。現68頁PDF40–52の旧単点/Route8/half式・Algorithm1を本設計へ統一する。性能優位の主張は未承認|
|C1/C2/No5/6/24|旧78頁版の表4.4・図4.4の原本/画像が不十分。現在68頁のRoute8表をRoute12結果へ見せかけない|
|C5/No20、分割関連|42/Root等の祖先学習履歴の未復元部分を明記。開発はモデル選択用で、独立Testと書き換えない|
|No11–18/22|全9点のbits/bpp/元GT PSNR、Akima/PCHIP、操作/物理hashとCPU時間を取得。正式hybrid/全系列/複数seed/アブレーションが不足|
|VVN/SOPA/SLNE関連|phase2原本照合を維持。VVNも局所/subtree編集を行い、surrogateはG-PCC。AE=0で未使用SLNEを使ったと説明しない。異なるフレーム/重み/訓練条件のBDを公平比較としない|
|No72–79|新README・snapshot・環境/Codec guardを追加。研究室固定パス/署名、外部モデル入手・ライセンス/公開可否は未完。不要cacheを無断削除/履歴変更していない|
|No80|full入口の任意PLY/原Decoder互換のCPU実行。未知実形状の汎化・第三者配置・正式hybridは別の不足|
|C15–17|表紙/大学AI利用規定/正式類似度検査等は著者の手続。コードで完了認定しない|

具体的な現68頁修正位置はphase2/03_thesis_corrections.mdと台帳を継承。PDF40–49のVoxel操作・合法性・図3.1–3.10は正しい範囲で維持し、観測解凍と潜在行動・固定priorを追記。PDF49–52の逐次Route8 PG/報酬・Algorithmは9点transaction/条件別信用/KL/Scorer教師へ変更。PDF54は今回のLR/曲線/分割/Optimizer、55と59–62は対応する実測Route12結果と操作・時間へ更新。63–64の旧結論を実証範囲へ限定、66–68の参考文献は原典/大学規定に従い著者が修正する。古い78頁の式番号を現在の番号と混ぜない。

## 11. 次の採否・実行手順

正式な長期訓練を自動開始していない。検証済み入口、CPU開始/再開、開発評価、best評価、任意PLY、再描画コマンドは`experiments/route12/FULL_BD_README.md`。32曲線/horizon128のhybridコマンドは**承認後の上限付き候補で、正式推奨・改善確認済みコマンドではない**。初期Checkpointは既存署名付きRoute10_000016と42.pth（SHAはprovenance）を維持し、latestの無条件昇格はしない。

1. GPUが空いて割当を確保できた後、新規hybridの更新0全18点を確認。保存済み実測照合を代用しない。
2. 今回のCPU開発結果の系列/q別の符号量対品質とScorer見逃しを根拠に、訓練データだけで校正の小比較を設計。容量拡張や長期化を自動的な次の答えにしない。
3. 同消費Actualに近い最小比較で、探索なし開発両軸非劣化＋J改善を複数位置で確認できた候補だけを続行する。無更新探索対照・片段対照・観測固定対照は未完であり、今の共通信用対照と同一視しない。
4. Day5までに改善見込み、Day7までに採用モデル。未達なら保護Route10/Report42初期を採用し、共同学習の改善を論文の主張から外す。残期間は独立Test、アブレーション、論文・再現環境へ残す。

### 教授への回答の範囲

- 「本当に学習しているか」：BD主目的からの全有効群graph・勾配・更新と特徴/Prune変化は提示できる。全重みが非ゼロ更新し、汎化BDが改善したとの回答はしない。
- 「なぜ全モデルを解凍しないか」：未使用Root/別モードは有効な最終行動scoreへ接続せず、形式的な割合増加を避ける。外部Codecと参照は研究対象外。
- 「なぜ二段階か」：原子Pruneと基本編集がAnchorを作り、占有構造上のMerge/Restoreが条件付きで作用する。完成Planは統合する。共同学習の相乗効果はアブレーション未完で仮説に留まる。
- 「BDそのものを学習したか」：実測9点のscore-function推定であり、BD定数をLossに足すだけの方法ではない。探索greedy混合、独立baseline、条件付き採択の積分範囲を明示できる。
- 「なぜ性能がまだ良くならないか」：特徴/編集の変化と有利な変化は別。微小利得のScorer校正、全9点信用分散、訓練/開発差の客観資料を提示し、未証明の−5%を約束しない。

最終の数値表、現在revisionの再開・段階試験、保護確認と図は以下の追補・JSONを正とする。

<!-- FINAL_MEASUREMENTS -->

## 12. 完了後の実測追補（CPUのみ）

|方式|開発D1 BD %|開発D2 BD %|平均J_BD %|初期比D1 pp|初期比D2 pp|両軸非劣化＋J改善|
|---|---:|---:|---:|---:|---:|---|
|initial|-3.536262357|-4.406931750|-3.753929705|+0.000000000|+0.000000000|初期基準|
|rb8|-3.521209483|-4.421223020|-3.746212867|+0.015052875|-0.014291271|False|
|curve8|-3.534206284|-4.432049067|-3.758666980|+0.002056073|-0.025117318|False|

差の単位ppはpercentage point。負が改善。これは手動の探索なし追加開発評価であり、診断Runのbest.pthを事後更新していない。

|開発フレーム|初期D1/D2 %|RB8 D1/D2 %|共通信用8 D1/D2 %|
|---|---|---|---|
|development/8i_longdress_longdress_vox10_1301_59162967|-3.622381 / -3.891372|-3.617764 / -3.989486|-3.617184 / -3.991944|
|development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0|-3.526115 / -5.541641|-3.532037 / -5.543766|-3.531203 / -5.549444|
|development/8i_soldier_soldier_vox10_0687_7a2d41df|-3.705296 / -4.802387|-3.653462 / -4.766326|-3.700564 / -4.795819|
|development/8i_loot_loot_vox10_1152_9f7fd7c6|-3.291257 / -3.392328|-3.281575 / -3.385314|-3.287875 / -3.390989|

PCHIPも同じ全9点で保存。全フレームの元bits/bpp/PSNR・Plan・復号hashは各evaluation_*.json。

- rb8: 開発36点の変化 {'prune_changed': 36, 'plan_changed': 36, 'stream_changed': 36, 'decoded_changed': 36, 'rd_point_changed': 35}。符号量だけを削減して品質を落とした点も全てdevelopment_point_deltas.csvへ保存。

- curve8: 開発36点の変化 {'prune_changed': 36, 'plan_changed': 36, 'stream_changed': 36, 'decoded_changed': 36, 'rd_point_changed': 34}。符号量だけを削減して品質を落とした点も全てdevelopment_point_deltas.csvへ保存。

### 最新V5の段階試験

完了6曲線、54 Training Steps、6更新。各曲線の(stage,学習可能,実更新)は [(1, 17598, 14232), (1, 17598, 14466), (2, 73662, 38281), (2, 73662, 39208), (3, 508102, 320153), (3, 508102, 319854)]。

段階履歴: `[{"curve": 2, "training_step": 18, "previous": 1, "stage": 2, "reason": "bounded_research_scope_expansion_not_model_adoption"}, {"curve": 4, "training_step": 36, "previous": 2, "stage": 3, "reason": "bounded_research_scope_expansion_not_model_adoption"}]`。研究解凍の履歴であり、開発改善による採用とはしない。

最新V5の連続2対1→2再開：25項目、全一致=True。`resume_v5_equality.json`。

### 正式採否

**NO-GOを維持する。** 新規hybrid適格性は未完。探索なし開発両軸の非劣化・改善の判定は上表に従い、未達モデルをbestへ昇格しない。観測全層の更新と編集変化が確認できても、性能の完成条件を満たしたとはしない。正式長期訓練は開始していない。

旧ソース72ファイル（新dispatchを除く）と既存Checkpoint13個のhashは全一致。`protection_final.json`。生成図は`plots_rb8/`と`plots_curve8/`、検証済みCSV再描画は`report43_v5_replot_full8`。

### 訓練フレーム自身の探索なし評価

`training_greedy_comparison.json`。訓練loot1102の初期→8曲線greedyは d1: -3.489198322 → -3.515153889（差-0.025955567pp） / d2: -3.440811102 → -3.450063345（差-0.009252243pp） / j_bd: -3.452907907 → -3.466335981（差-0.013428074pp）。開発loot1152と混同しない。追加訓練ではなく保存済み8更新モデルの評価である。

全物理RD表とstrict Akima/PCHIP再計算は`/data/maejima/log/independent_experiments/report43_rd_final_{initial,rb8,curve8,training8}/`。計13曲線・234行を元の物理stream/side header/quality契約と照合した。

### PCHIPと開発評価の実時間

|方式|PCHIP D1平均 %|PCHIP D2平均 %|開発4秒|新規Actual|
|---|---:|---:|---:|---:|
|initial|-3.536381885|-4.411549796|4183.2|180|
|rb8|-3.520131525|-4.428798247|3539.3|144|
|curve8|-3.531528789|-4.438170318|3535.4|144|

CPUの初期化・Native基準計測も含む評価transactionの和。並行サーバ負荷があり、純粋なScorer/Forwardの比較ではない。訓練449秒/曲線にこの開発評価を8曲線ごとに加える必要がある。旧hybridの評価時間は流用しない。

### CPU計算予算の追補

新規Actualあり学習449秒/曲線、開発4評価3539秒を8曲線ごと、初期開発評価4183秒として外挿。訓練用初期基準・モデルロード・待機・余裕時間は別途必要。hybridの見積もりではない。

|曲線数|学習のみh|定期開発h|初期開発を含む計h|
|---:|---:|---:|---:|
|32|3.99|3.93|9.08|
|64|7.98|7.87|17.01|
|128|15.96|15.73|32.85|
|256|31.92|31.46|64.55|
|512|63.85|62.92|127.93|

研究解凍だけでは当該段階のstageN_bestを作らず、未採用のstageN_entryだけを保存する。段階bestは開発選定条件を満たした場合に保存する。今回Validation無効の診断ではbestはinitialの重み・観測stateと一致し、recordsは0のまま（completion.json）。
