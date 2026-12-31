# Report36：Route12正式設計の再検討と共同学習化の実現可能性

調査日：2026-12-29。**設計判断・独立CPU診断まで。新方式の実装・Actual訓練・GPU評価は未実施。** 本書で「提案」とする損失・制御は既存の正式実装と区別する。

一次調査[Report35](../report.md)、二次調査[Report35-1](../phase2/01_summary.md)を前提とする。PDFは二次抽出済みのページ付きテキストと原文97件台帳を再利用し、再抽出・Git全履歴・同じ1000更新重み比較は行っていない。PDFページはPDFビューアの通し番号。教授が確認した78頁版と提供68頁版は別。原本SHA・比較の詳細は二次資料を参照。

## 第1章：結論と正式設計の推薦

**推奨は案B＋D：既存shared経路を基盤とする段階的共同ファインチューニング＋同一候補上の方策正則化。** 既存の基本編集6モジュールと後段Actor/Scorerを継承し、まず観測42.pthとCodecを固定したまま、実際に使われる判断層を段階的に更新する。半方式の144残差だけの適応からは拡張するが、全Encoderの再学習、新しい編集器、全ランダム初期化は行わない。

これは**暫定の開発採用案**であり、BD-rate維持を実証した正式モデルではない。既存sharedにPG/Scorer学習/二Optimizer/モジュールclipがあり実装の再利用は現実的。一方、旧jointの安定した優越は未実証で、requires_gradを変更するだけの採用は不可。2～3日で実装可否、遅くともDay5で継続可否を判定する。

新たな事実：

- halfの保存済み正式評価は6000更新まで存在。開発は旧Route10を微小に上回るが固定は悪い。四指標非劣化ではない。
- Root 9,505のうち、Root呼出しで`decision=None`のため`decision.weight`576、別評価用`count.dual.weight`96はForward未使用。少なくとも672は「全解凍＝実質学習」とならない。
- 既存7モジュールの独立CPUグラフ診断では更新可能性を確認。ただし合成特徴・仮の固定コストであり、Actual学習効果の証明ではない。local_actorの実行診断は今回未実施。
- fineは40更新、pruneはstep8（内部複数optimizer更新）、Rootリリースはstep16、local_actor/Selectorは64更新系に由来する。これらは一つのend-to-end事前学習ではなく、異なる学習・選定段階の合成物。
- 祖先Selectorの教師生成対象にlongdress1251・soldier0638が明記される。最新Route12で訓練していないだけでは、そのフレームを完全未学習と呼べない。

既存最良の保護、同条件更新0、実勾配と行動、短期固定探索対照、開発選定、最後に固定評価と独立Test、の順を守る。−5%は目標であり到達可能性は未証明。

## 第2章：パラメータ取得履歴と固定化

### 2.1 現在のロード系譜

対象Run：`/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b`。一次の実行分岐halfを引継ぐ。変更を示す新たな実行コマンドは本調査では確認していない。

`route9_online/foundation.py:references/protect/Foundation`がroot/prune/fine/topと42、Codecを保護。`route9_selector/evaluate.py:Selector`が64Actorの署名を検証してlocal_actorとSelectorを復元。`route12/shared_run.py:Models初期化`が`route10_000016.pth`の後段Actor/Scorerを読む。元モデル本体は変更していない。

|モジュール|数|確認した直接の取得元|学習・初期化と固定の実態|
|---|---:|---|---|
|first.root|9,505|coverage_20261209/releases/51149d67522c/checkpoint.pth、ファイルSHA `6c443e…24ce1`|SplitPolicy.root。リリース元amount/steps/000016、Root凍結設定が既にある。従って16をRoot更新数とは呼ばない。さらに前はRoute9/Route8継承|
|first.prune|650|joint_20261210/releases/bcf0dfe7a577/checkpoint.pth|24→24 Tanh→2。末層零初期化後Actual二軸Huber。step8、27教師、過去報告は内部32 optimizer更新を記録|
|first.fine|1,474|precision_20261210/releases/82205ea832d1/checkpoint.pth|43→32 SiLU→2。末層零初期化。trial11_fine_plus seed938、pair、40更新。参照prune SHAを記録|
|first.top|1,322|toprefine_20261210/releases/1b1f55174563/checkpoint.pth|52→24 SiLU→2。末層零初期化。trial top_existing seed309、top目的。fineを参照。release単体に総optimizer回数はない|
|first.local_actor|2,717|actor_long_U1VRvO/exports/a6a933458874…/checkpoint.pth|7Family、Amount/Where/12配置潜在変数の既存Proposer。64更新版。親base SHA `453012…c0d939`、通常乱数初期化と過去Actor継承を区別する必要がある|
|first.selector|1,202|同exportのselector.pth SHA `d1e9e9…e430d8`|spec direct、72→16 SiLU→2＋scale buffer。Actor64に依存し、offset校正値も利用。Actorの64とSelectorのfit反復数は同義ではない|
|second.actor|774|route10_000016、SHA `d377bad9…91232`の630＋half144|19→24 Tanh→6。coreの初期headはstd.035、bias0。Route10のActual学習16更新後を継承。half residualは零初期化し144のみ更新|
|second.scorer|626|同Route10_000016|23→24 Tanh→2、末層零初期化後にActual教師で学習。halfで固定。固定rate/geometry項＋学習残差であり純粋NN出力のみではない|

全SHAとstate形状・メタデータは[checkpoint_lineage_metadata.json](checkpoint_lineage_metadata.json)。prune/fine/topの参照SHAは線形な重み継承ではなく、**教師を作る比較原点**を意味する場合がある。fineはpruneの650重みを1474へコピーしていない。topも同様。事前学習と比較基準依存を区別する。

### 2.2 損失・Optimizer・データの追跡

- Root：`models/route9/policy.py:EditingPolicy`→`route9_refine/policy.py:SplitPolicy`。Route9初期はRoute8 stable8。零追加はstructure/decision等。Rootとstable8/Route9の0/128を限定比較し、共通Tensorが一致しないことを確認した。現在Rootを「stable8をそのままコピーした」とは説明できない。`ancestor_root_comparison.json`に比較対象/一致数を保存。Rootが最初に得た全更新列・正確な固定開始点は未復元。amountリリースの設定ではLR1e−4/clip5/seed938/freeze_root=True、ただしこれは後続学習の設定を含む。
- prune：`route9_joint/run.py:Study.optimize`、AdamW .008/WD.01、Huber beta.25。Rootを固定した二軸等品質差教師。14訓練フレーム・27教師の記録は`route9_joint_20261210/REPORT.md`。この報告を新規因果実験と扱わない。
- fine：`route9_precision/learner.py:fit`、AdamW .003/WD.02、pairは`.4 Huber＋rank`。16bankファイルのフレーム/q/hashを`lineage_bank_details.json`へ追記。40更新のリリースと係数を直接照合。
- top：`route9_toprefine/model.py:fit/top_penalty`、AdamW .0025/WD.012、top重点順位＋期待項等。8bankの実フレーム/qを同JSONへ保存。訓練/追試/正式選定を区別する。releaseはhistoryなし、総回数は未確認。
- local_actor：`route9_stability/learning.py:Learner`のActor PG/安定化、ActorLR.00015、valueLR.0001、clip2、探索.3、Replay256等はexport/configに残る。Actorと旧valueを同時学習した過去のjointは、**基本編集＋Route10追加編集の共同学習**ではない。
- Selector：`route9_selector/train.py:fit`既定AdamW .002/WD.02、72次元教師、offset校正。これは現releaseの全fit回数を証明しない。`collect.py:TRAIN/EXTRA`に長袖1251/兵士0638、loot1075/1202、redandblack1552/1650等が明記。学習データをphase3で新規取得したわけではない。
- 後段：`route10/learning.py:Learner`はActor/Scorer一つのAdamW、PG/順位/保持/entropy/Scorerを使用する経路。最新halfは別物。Route10のRun設定とmanifestを基準に当時のLR等を引用し、halfの.01やjointの二Optimizerを遡及適用しない。

Root/Actor等のbufferであるmean/scale、Selectorのscale/offset、設定priorは学習parameterと別。`decision.weight`の零初期化はランダムでもRD学習の成果でもない。継承重みの一部が未使用・零のまま残る場合もあるため「全18270がRD学習済み」とは主張しない。

### 2.3 固定化とその理由

`Foundation`と`Selector/actor_from`は署名付き選定モデルをeval/freezeする。旧Route10で比較原点と候補分布を固定する設計に対応。Route11/12 sharedはこれを解凍する管理を追加。halfはcf_actorのみを固定trunkの残差で適応し、基本/Scorerを再固定している。固定がすべて「性能悪化が実験で確定したから」だという個別の因果記録はない。保護・低分散・少予算という設計上の説明と、実証済み理由を区別する。

### 2.4 全依存Networkとの区分

18,270は管理モジュールのみ。基本16,870、後段1,400。提案ではこの重み集合を継承して更新範囲を拡張する。42観測モデルは別管理の既存前処理モデルで、外部Codecではない。過去集計の625,792 parameterとstate627,325要素は別。42に加わるroute6条件層を含む現インスタンスの厳密総数は未確定。

外部CodecはSOPA state1,251,217、SR state209,921、保存AE state1,499,009要素（buffer含む、二次調査再利用）。AE0ではAE/SLNEの保存重みを実行総数へ加えない。これらを18270へ足してParameter総数と称さない。現時点の完全なnamed_parameters重複除外集計は不足しており、提出表では区分別既知数＋未確認を示す。CPUグラフ試験でCodec/Encoderの解凍は行っていない。

## 第3章：既存の共同学習経路

|経路|学習対象・損失|編集と評価|使用可否|
|---|---|---|---|
|Route9各派生|Count/基本Actor、分散prune/fine/top/Selectorを段階的学習|各派生で固定の比較原点、Actual教師|有効な初期知識。ただし一つのjointではない|
|Route10標準|固定基本＋追加Actor/Scorer、PG/順位/保持等|条件付きMerge/Restore、Native/SR、最終Actual|保護した正式比較元|
|Route10 Plan|基本固定、完成Plan順位/回帰中心|広い完成候補の評価|標準と実験損失を混ぜない|
|Route11 inherited|基本PG＋後段PG/Scorer、段別AdamW|二段実現/再観測、余分なNative等|勾配実績あり、安定非劣化は未証明|
|Route12 integrated|同知識、Plan/Overlay化|最終Plan一回適用、内部依存判断複数|更新0等価18条件の既存証拠あり|
|Route12 shared|最大2候補を推論と共有。基本PG、後段PG、Scorer Huber/順位、RootKL|共通proposals/select、採択候補以外も教師測定|再利用する基盤。半方式とは更新設計が違う|
|Route12 half|基本/Scorer固定、144残差の有限条件付き期待RD＋KL|第1候補traceの一判断を最大3実測分岐|現稼働。全体jointではない|
|counterfactual＋first|shared_updateへfirst optimizerだけ渡し、その後CFでsecondを更新できる|初段更新前の状態を使う後段分岐。二段のoptimizer呼出し|設定で到達可能だが、同時の正しいjoint成功を証明しない|

全対象の関数・クラス行番号は[code_references.md](code_references.md)（今回のAST抽出）を参照。コード：`inherited_policy.py:Models/Decisions`、`shared_training.py:update`、`counterfactual.py:update`、`shared_run.py:553–600`。sharedではScorer選択はno_gradで、Scorerは教師回帰から学ぶ。選択確率へ直接PGが通る設計ではない。

halfフラグに単に`--learn joint`を足すと、lock_first_exploration等のhalf既定により初段PGが発生しない可能性がある。起動フラグだけでjoint化を宣言しない。counterfactual設計ではfirstとsecondの処理順、基準状態、Optimizer更新タイミングをmanifestへ記録する必要がある。

## 第4章：勾配経路・更新の診断

### 4.1 今回実行した最小CPU診断

[gradient_probe.py](gradient_probe.py)は実際のクラス/保護重みをCPUで読み、同一合成特徴上の有限確率分布へ仮の固定costを与えて3回AdamWする。これは**グラフ疎通だけの試験**であり、点群Forward・合法Plan生成・Codec・MPEG・実測RDはゼロ。結果は`gradient_probe.json`、六種類の集計は`gradient_coverage.csv`。

|モジュール|登録/Optimizer要素|grad存在要素|3回後に値が変わった要素|意味|
|---|---:|---:|---:|---|
|root|9505|8833|8833|672はgrad None。使用条件の説明が必要|
|prune|650|650|650|固定に起因するグラフ切断はない|
|fine|1474|1474|1474|実候補数1では信号が出ない場合あり|
|top|1322|1322|1322|実処理ではq≤1.75等の条件付き|
|local_actor|2717|未測定|未測定|過去Actual勾配あり、現経路での確率対応を別試験|
|selector|1202|1202|1202|候補生成時no_gradとの区別が必要|
|second.actor|774|JSON参照|529|一つのheadだけを使用したfixture。未訪問headまで更新を要求しない|
|second.scorer|626|626|601|minを取る軸や入力零等で非ゼロ要素は総数と異なる|

最初の無条件randnのRoot fixtureは全候補softmaxが数値飽和し、grad存在8833でも非ゼロ0/更新0だった。削除せず`gradient_probe_random_fixture.json`に保持。その後mean/scale近傍の小振幅fixtureで上表を得た。この比較は**合成入力の尺度への依存性**であり、実データでもRootが飽和しているという証拠ではない。実入力分布を測る必要がある。

今回のfixtureはgreedy argmaxを変えた証拠ではない。実推論判断へ影響したparameterの厳密個数は全行未測定。動かなかった重みを動かすための人工的損失・WDは使わず、因果性はparameter個数でなく固定入力での方策/候補/選択/Plan変化で確認する。

### 4.2 実学習での接続と切断

- Root：Root選択logπ→初段PG。`models/route9/policy.py:forward`はdualを呼ばず、Rootではdecision入力なし。両層を恒久的に解凍しても最終RDへの有効勾配にはならない。出力共通biasは分布の加算不変性があり、微小な数値更新を学習寄与と誇張しない。
- prune/fine/top/selector：`Decisions.pick`が実標本の混合分布logπを保存。greedy時は保存しない。候補集合1、q条件で未実行なら正しく更新ゼロ。
- local_actor：rank0の確率的提案だけ既存log項を保存し、rank>0は決定論的提案。`ViewFeatures.shortlist`やmaterializeの合法/重複処理の後も、実標本の潜在trajectoryを保持する必要がある。全候補すべてを確率生成と説明しない。
- second Actor：各Family/Scale/Source/Destination/Amount/Placementのtrace logπ。整数座標・no_grad測定へ通常のbackpropは通らず、score-functionまたは測定有限分岐目的を使う。
- Scorer：previewのrate/geometryは定数、2出力NNはHuber/順位で学習。no_grad採択をそのまま方策勾配とは呼ばない。
- 42観測：現halfは固定。既存共同経路の原子共同確率とPruneのみ消費の対応は未解決。最初の採用試験でここを解凍しない。

「学習可能に登録」「Optimizer登録」「grad Noneでない」「非ゼロgrad」「値の更新」「実行動とRDの変化」を個別ログへ保存する。提案方式の実データで6段階すべてを満たしたという証拠はまだない。

## 第5章：過去の停滞・悪化の原因

既存診断`20261223_route12_root_cause_diagnosis.md`を再利用。旧4更新の初段pre normは13.849/188.532/3.664/1.220、観測の二乗寄与99.735/99.997/19.579/4.060%。観測が常時支配したのではない。一括clipは他ヘッドも縮小し、Step2で約.0053倍。Adamの実更新が同率に縮むという意味ではない。

確認済み実装上の原因候補：

1. **信号の不整合**：旧inheritedの1候補確率採択と推論2候補二軸閾値、基本75%報酬、後段の採択確率重み等が異なる。sharedで候補経路は共有されたが、halfは有限一判断目的で選択器まで直接最適化していない。
2. **非定常性**：基本Planが動くと後段の特徴/合法候補/採点教師が動く。固定ScorerのままActorだけ調整しても改善候補を棄却し得る。因果寄与は同条件交換/対照で未確定。
3. **保持制約の範囲不足**：RootKLだけではFine/local/Selector等を保護しない。halfの同部分集合KLも未測定全空間の保持を保証しない。
4. **経験再利用の制限**：Anchor hashでReplayが分断。旧状態の特徴・相対利得を新Anchorに流用するのは誤り。物理RDのキャッシュと過去方策PGは別。
5. **候補の不足と選択誤りを混同**：初段が寄与の大部分を担う。後段単独拡大の失敗をjoint PGだけで治せるとは限らない。

旧4更新LR比.1でloot D1/D2は改善、davidは悪化した。従って「jointは原理的に失敗」でも「更新不足だけ」でもない。データ不足、選択器、初段の寄与を実測対照で切り分ける。半方式の新しい64行ではKeep12/64であり、少なくともその範囲を「Keepだけへの収束」とは言えない。

### 5.1 12月27日sharedの対照は既に実施されている

[既存shared検証](../../20261227_route12_shared_validation.md)の保存集計を再利用した。`route12_unified_20261224/stage_joint8`と`stage_frozen8`は各8iteration、同じ探索日程/seedで全Stepの選択が一致、平均実測RD−0.04070905、Regret0.00021321。探索なし4条件の初期/conditional8/stage8も全てRD−0.05534256、Regret0.00012818、測定候補8/両軸改善6/Keep0で一致した。固定特徴102判断（複数選択肢75）のgreedy変化0、最大TV約0.000232、平均KL約1.00e−8という**更新が順位境界を越えなかった証拠**がある。

同資料の`final_local_split`4iterationはq1.75/3を含み9群すべてで非ゼロ更新。初段最大norm61.24、Root最大L2更新4.18e−5、後段Actor1.18e−3、Scorer1.17e−3。したがって「基本側が学習できるか」は過去にも接続の証拠があり、未解決なのは有効性である。ただし当時の観測付きモデルと現在halfの追加144つきモデルは同一ではない。

**今回の推奨を『sharedを再実行すれば解決する』と解釈してはいけない。** 新試験との差分は、観測確率問題の切離し、実効判断層の明示、Root以外の同状態KL、段階的解凍、判定マージン/方策変化とActualの同時診断。モジュールclip、最終報酬、stage探索、再開/PNGは既にあるため新規成果として数えない。KLを増やすだけでは小変化をさらに抑える危険がある。16更新でTV/マージンも候補も変化しなければ、単に64へ延ばさず、未訪問・実効LR・正則化・Scorerの順位余裕のどこが原因かを診断する。

## 第6章：方式比較

|案|変更・学習範囲|安定性/旧性能リスク|時間と論文|判断|
|---|---|---|---|---|
|A 全体即時微調整|管理8モジュール、必要なら観測も解凍|分布変動最大。観測の確率整合未解決|初段再実行/新規Actual増。論文修正中|最初には選ばない|
|B 段階的joint|後段→基本判断を順次解凍、最後両段更新|原因帰属と停止が容易。非劣化保証なし|既存shared再利用、数日pilot|主推奨|
|C 両側残差|零残差を基本側にも追加|更新0は等価にしやすいが表現と勾配は要確認|新規wrapper・Checkpoint差分、論文追記大|B失敗時の二次候補。全重み更新とは呼ばない|
|D 方策正則化/蒸留|同じ合法状態上で初期方策を参照|局所保持に有用。過強なら学習しない|参照forward増、Actual不要。中程度変更|Bと併用し検証|
|E 有限判断介入＋一部joint|基本にも測定分岐を導入し期待RDで更新|条件付き目的として妥当だがScorer不整合と予算増|Root/基本介入機構の追加が必要|2週間で全面採用は避ける|

全18,270を登録する案と、有効な17,598以下を登録する案は同じではない。672は現Root未使用のため、推奨では除外候補。17,598は**既知の未使用層だけを引いた上限**であり、すべてが同じStepで非ゼロgradとなる数ではない。buffer/固定Encoder/Codecは含めない。多くの管理重みを更新可能にすることは構造上可能だが、全分岐の訪問と性能改善の実証は別。

## 第7章：推薦Networkの構成

```text
Original P → 同じ量子化X → 固定42観測と構造特徴
 → 継承Root/分散Prune/Fine/Top/local_actor/Selector（段階的に学習）
 → 基本Plan A → Overlay/多重解像度・局所特徴
 → 継承Actor core＋144残差（学習）から最大2候補
 → 同じNative/SOPA/SR特徴 → 二軸Scorer（学習）＋Keep
 → Plan合成 → Xへ最終一回適用 → 不変SparsePCGC → 復号
```

入力・特徴順・正規化・固定prior・候補空間・タイブレーク・Count実現・合成/Codec順序は変更しない。観測Encoderと観測編集判断を固定し、その後の基本編集判断と追加編集判断を共同微調整する。この制限は論文へ明記し、**全Voxel編集判断を完全にゼロからend-to-end学習する**とは呼ばない。

観測Pruneが固定でもRootがStartGT/StartPrune/Countを選び、基本側の位置/量/配置が学習されれば「基本と追加の共同適応」は成立し得る。ただし固定42の寄与は大きく、アブレーションなしに新規学習だけの圧縮利得とは主張しない。固定観測そのものの適応が研究要件なら、この案はその要件を完全には満たさず、別の高リスク課題になる。

## 第8章：報酬・損失・Optimizerの提案

### 8.1 評価値と研究目的

原点群P、量子化X、基本結果A、最終結果Y、復号\(\hat P(Y;c)\)。総物理bitsをB、原GTに対するPSNRをq_m、無編集曲線の同品質bitsをR_mとする。範囲内：

\[
 c_m(Y)=\log\frac{B(Y)}{R_m(q_m(Y))},\quad
 J(Y)=\tfrac12\operatorname{mean}_{m}c_m(Y)+\tfrac12\max_m c_m(Y).
\]

必要なら圧縮項\(\log[B(Y)/B(X)]\)、幾何項\(-\log[R_m(q_m(Y))/B(X)]\)へ分ける。双方の和が各c_m。Xの品質が補間点ならJ(X)がほぼ0になるが、非単調/範囲外処理では厳密0を仮定しない。コードのcensored/fallbackとstatusを残し、範囲外値を厳密同品質差と呼ばない。

\[G_1=J(X)-J(A),\quad G_2=J(A)-J(Y),\quad G_T=J(X)-J(Y).\]

加法\(G_T=G_1+G_2\)は同じscalar Jなら成立する。しかし「二軸差にutilityをかける」ことと「utility差」はmaxのため一般に違う。既存報酬を数式だけ置換しない。BD-rateは全9点の別指標であり、このJ自体ではない。

### 8.2 基本側の信用割当

提案主目的：\(\min_{\theta_1,\theta_2}E[J(Y)]\)。まず\(r_1=G_T\)（α=0）、後段は\(r_2=G_2\)を候補とする。初段Aが与えられればJ(A)は後段行動非依存なので後段baselineに使える。一方、初段PGでJ(A)をbaselineとして引くと初段行動依存であり、最終目的への不偏性は一般に失われる。

\[L_{PG1}=-(r_1-b_1)\sum_{t\in T_1}\log\mu_1(a_t\mid h_t),\quad
 L_{PG2}=-(r_2-b_2)\sum_{t\in T_2}\log\mu_2(a_t\mid h_t).\]

baselineは更新前の状態別履歴/EMAなど、現在行動に依存しないもの。baseline/Advantageはdetachし、実測RDへ通常の微分は通さない。複数候補・棄却・重複も含む実標本の確率列を保存し、不要に見えるlog項を削除しない。

α=.75/.5/.25/0の\(r_1=\alpha G_1+(1-\alpha)G_T\)は**異なる目的**。α>0は基本単独保護を目的へ混ぜるので最終Jのみとは説明できない。最小試験はα=0＋保持制約と既存.75を各16更新で比較し、全部の係数を長時間試す必要はない。安定しない場合だけ.5を候補にする。

### 8.3 探索確率の整合

sharedのstage方式は確率εで探索枝、残りgreedy枝。探索枝内のcategorical/temperatureと潜在標本logpを使い、分岐確率自体がparameter非依存である範囲で探索目的の勾配を推定できる。greedy枝からargmaxの勾配が得られるとは主張しない。初段/後段の探索coin、使用確率、実標本とrecomputed logpを記録する。

この推定は固定ε/温度の**探索方策目的**で、決定的推論のBDの厳密勾配ではない。greedy枝とsoft分布を混ぜた周辺確率を後付けで当てない。Rootは既存のFamily×条件付き分布、localのNormalは実潜在layout、重複/違法後の補正は潜在trajectoryの決定的写像として扱う。

Scorerの採択はgreedy＋parameter非依存の探索混合でno_grad。Scorerは以下の補助教師で改善する。このため、PGとScorer学習を合わせた全体が滑らかな単一期待Jの厳密勾配とは限らない。交互の方策改善・価値回帰として正確に説明する。

### 8.4 ScorerとKL

\[g_{im}=-100[c_m(Y_i)-c_m(A)],\quad
 L_S=\operatorname{Huber}(\hat g_i,g_i),\quad
 L_R=\sum_{g_i>g_j}w_{ij}\operatorname{softplus}(s_j-s_i),\ s_i=\min_m\hat g_{im}.\]

既存sharedの.15 Huberとreplay係数の順位項を初期比較として維持できるが、最終係数は教師尺度を確認して固定。Keepの相対利得は0。未測定候補へ教師を捏造せず、古いAnchor差分を新Anchorで使わない。Replayは回帰/順位用、過去のlogπを現在のon-policy PGに再利用しない。

\[L_{KL,k}=D_{KL}(\pi_{k,0}(\cdot\mid h,C)\Vert\pi_{k,\theta}(\cdot\mid h,C)).\]

参照は**現在と同じ状態h・同じ合法候補C・同じ特徴**で評価。旧軌跡の候補と新軌跡の別候補を同じ番号でKLに入れない。Rootだけでなく訪問したFine/Top/Selector/local/後段の条件分布へ適用する設計案。Normal layoutは同じ条件の分布間KL。参照に評価フレームの保存正解Planは使わない。参照forwardは訓練のみ、推論では除去。

\[L_1=L_{PG1}+\lambda_1 L_{KL,1},\quad
 L_2=L_{PG2}+\lambda_2 L_{KL,2}+\lambda_S L_S+\lambda_R L_R.\]

halfの有限部分集合期待RDは任意の個別対照として残す。主提案へPGと無条件に重ねると同じ行動を異なる分布目的で二重強化し、何を最小化しているか不明になる。主比較はsharedの整合したPG＋Scorerとし、CF追加は頭打ちが証明された場合のみ別実験。

Optimizerは段別AdamW/WD0、モジュールclip1を開始候補。LRは初段1e−6～1e−5、後段core1e−5～1e−4、residualはhalfの.01をそのまま全coreへ適用しない。初段/後段比.01/.1は試験値で保証値ではない。KLも初段.1、後段.02を無条件に継承せず同条件KL・相対更新・行動変化で判断する。Scorer回帰は低LRでwarmup可能。ログには実際の係数とparam groupを保存する。

## 第9章：段階的進行と知識保持

1. **S0**：保護Route10/Route12統合更新0を再現。half学習後を自動の出発点にせず、初期/half候補を同じ開発条件で選ぶ。正式比較のための更新0を保存。
2. **S1**：後段core＋residual＋Scorerを少数更新。基本固定、候補数/採択は推論を基準に共有。固定探索率の更新なし対照を同予算で置く。
3. **S2**：Root/Selector/Fine等の到達可能判断層を低LRで解凍。最初の16更新は分岐被覆を監視。必ず到達するために悪い行動を強制しない。
4. **S3**：同じ軌跡の最終RDから両段を更新し、32→64へ進める。基本に過大gradが出たら観測を解凍せず原因を確認。

学習率比、KL、clipは履歴付き。参照は明記された初期snapshotで、秘密の重み置換をしない。停止時に保護モデルへ戻すのは公開されたRun/Checkpoint選択であり、悪化を隠して訓練履歴を上書きしない。新しい段階のOptimizer状態/乱数/探索/EMA/Replayを保存する。

42固定のためその観測は厳密キーで再利用可能。root/fine等の学習後行動は再利用不可。物理結果のキーは入力整数集合/順序/原点/N0N1/q/Codec weightsと設定、品質キーは復号/Original GT/法線/metric条件まで必要。同じ完成入力なら基本/最終/比較候補でActualを共有できる。

## 第10章：変更ファイルと実装計画（未実施）

|優先|ファイル・関数|変更する内容|互換性・回帰|
|---|---|---|---|
|P0|shared_run.main / 新しい明示jointオプション|halfを変更せず新schema。段階/凍結/Optimizer/参照/データSHAをmanifest|旧half/Route10/False分岐を不変、旧optimizerを無理にresumeしない|
|P0|shared_training.update|同一軌跡で損失作成後に両Optimizer更新。最終J・基本baseline・確率整合を明示|採択/Plan/stream更新0不変。既存counterfactualの途中first更新をそのまま接続しない|
|P0|inherited_policy.Decisions/refinement/LocalProposals（新経路wrapper優先）|全訪問判断の分布/候補ID/潜在標本/KL情報を記録|rank>0決定論と無効候補を隠さない。共有旧関数の既定挙動不変|
|P0|first_planner.first_forward|同じ判断からtraceを返す拡張。Root未使用層を除外設定|編集実現と候補順/Count/Plan合成を変更しない|
|P1|shared_policy.proposals/select|既存2候補/二軸閾値を維持しtraceと採択理由を保存|探索0で旧推論と一致|
|P1|shared_runtime/validation_guard/Checkpoint保存|全parameter群・参照・groupLR・grad非ゼロ/更新・乱数復元記録|連続/途中再開比較、PNG正常性は既存対策を維持|
|P1|planning_input.Corpus/推論入力adapter|任意PLYと評価のnative_curve/法線準備を分離|Network変更不要。登録名・座標原点/量子化/出力PLY検証|
|P1|README/評価manifest|実行・祖先データ・ライセンス・raw CSV/図/weightsを一意化|既存サーバdefaults維持|

新しいjoint経路の実装前なので、存在しないjointフラグの長期コマンドを「検証済み」と出さない。既存`--shared-policy`等の入口はrun.pyとargparseを確認してから実装時READMEへ固定する。環境はmyOA/Torch1.11とNative/Torch1.10を分ける。

## 第11章：短期試験と採用ゲート

|ゲート|最小の試験|成功条件|失敗時|
|---|---|---|---|
|G0 更新0|既存loot/david18条件＋開発正式4frame9点|候補/値/選択/Plan/整数集合/主side/復号/品質一致|先へ進まず最初の不一致を修正|
|G1 グラフ|同一入力で実標本traceのlogp照合、各到達層grad/更新、16更新|両段の到達モジュールへ有効信号。未実行は区別|no_grad/detach/飽和/未訪問を原因別に修正|
|G2 因果対照|固定探索で更新なし/初段のみ/後段のみ/jointを同予算|両段の行動と測定候補品質を別記。jointの一方だけ悪化を隠さない|基本固定または旧最良へ退避|
|G3 短期性能|16→32→64更新、同一固定評価seed/候補予算|決定的開発D1/D2と初期との差を確認、最良を事前規則で選定|Day5まで有望でなければ共同版を主結果にしない|
|G4 正式採用|固定/開発全4指標＋Akima/PCHIP/系列別9点|旧正式基準と同条件で四指標非劣化、学習効果主張には凍結対照との差|未達モデルを旧最良へ上書きしない|

スコア改善だけでG1/G3完了とはしない。候補生成平均/事後最良/上位2被覆/選択regret/両軸改善率/false accept/miss/保持率を分ける。有限候補oracleは診断。限られた64更新で長期収束を断定しない。

G4の固定Validationを何度も使ってハイパーパラメータ探索しない。過去既に選定へ使用した固定は完全独立ではない。調整は開発に限定、固定は最終確認。事前規則として開発両軸非劣化の候補中、最悪軸改善→平均改善の順で選ぶ等をmanifestへ固定し、後付けで指標を変えない。

## 第12章：性能、アブレーション、独立性

### 12.1 最新の保存評価

|モデル/更新|固定D1|固定D2|開発D1|開発D2|
|---|---:|---:|---:|---:|
|保護Route10最良|−3.431876|−4.069209|−3.536262|−4.406932|
|half4000|−3.386197|−4.025903|−3.524555|−4.401855|
|half5000/6000|−3.386197|−4.025903|−3.538303|−4.413967|

単位%。保存`validation_latest.csv`参照。6000と4000の固定は同値、開発は改善。6000対旧Route10は開発D1約.002041pt/D2約.007035pt改善、固定は約.045679/.043306pt悪化。four-axis非劣化ではない。新規Actualではなく既存CSV。更新0の同正式4値がないため、学習による差を全部確定できない。

旧Route12更新0のloot/david平均−4.017798/−4.025925は訓練2系列で、上の固定/開発平均ではない。これを最新正式平均と混ぜない。

### 12.2 最小アブレーション

最初に再利用できる無編集・基本のみ・旧Route10の実入力/設定/ストリーム署名を照合。次に初期、固定基本＋後段、基本＋固定後段、joint、joint＋KLを同一seed/16更新・同じActual予算上限で比較。有望な2方式だけ32/64更新へ。複数seedはまず短期2seed、有効性の主張範囲を制限し、全方式長期化しない。

学習前後は同一入力/q/候補数/探索条件で候補も測定し、さらに探索0で実推論比較。Scorerのみのteacher-fit改善をActor生成改善とは呼ばない。基本変化時の同候補特徴/予測誤差も記録。

### 12.3 分割と既存研究

`ancestral_protocol_frames.json`は祖先Route9の訓練24/validation4のID/hashを保存。fine16bank/top8bankの実データは`lineage_bank_details.json`。longdress1251/soldier0638はSelector教師対象。loot1102/redandblack1650/david0054は最新訓練。andrew0079/0238、phil0061/0183、longdress1301等も祖先protocolに存在するが、protocol登録だけで全モジュールが全て使用したとは断定しない。使用量はbank/選定履歴を追加照合する。

42の完全な事前学習分割、Root前史、全校正履歴は不明。未学習フレームと未学習系列を区別し、祖先履歴不明のデータは「独立性未証明」。VVN同フレーム1300/0690/0023は存在するが、全祖先への非使用と同CodecSHAは未証明。比較は条件差を明記、既存文献の参考値から優越を主張しない。

AE0/SR2、9幅1/1.25/1.5/1.75/2/2.25/2.5/3/4、Original GTと復号、GT点数bpp、main＋side、metric法線/peak契約を固定する。Akima/PCHIPと共通品質域を両方保存。ricardo frame0108無編集4560→4576bitsの非単調は二次原証拠を再利用。都合の悪い点/系列を落とさずstrict有効数と診断値を別掲する。−5%未達は未達と記す。

### 12.4 6000更新の保存済み構成比較（追加訓練なし）

同じ評価summary内のanchor（基本のみ）とfullを再利用した。両群ともここでの正式4フレームは8iであり、MVUBを含む全系列平均ではない。

|群|基本のみD1/D2|追加込みD1/D2|追加の平均差（pt）|
|---|---|---|---|
|fixed|-3.334535/-3.975408|-3.386197/-4.025903|-0.051662/-0.050494|
|development|-3.467182/-4.339662|-3.538303/-4.413967|-0.071121/-0.074305|

根拠：`half6000_fixed_summary.json`、`half6000_development_summary.json`、`half6000_series_comparison.json`。全8フレームで追加込みが基本のみより両軸で良い。ただしこれは**追加編集全体の寄与**で、144重みの学習寄与ではない。更新0との同条件差が必要。現在Scorerが全候補を誤棄却しているとは言えず、同時に測定されなかった候補へのmiss率もこの表からは出せない。

比較契約について、同じformalフレームID、9幅、同じ集計関数への接続を確認したが、旧Route10と現halfの全条件のstream/GT/法線/Native契約を新規再Forwardで再検証してはいない。正式採用時G0/G4でこれらのreceiptを照合し、不一致があればその条件の差を先に解消する。

## 第13章：原稿を維持できる範囲

対応は[manuscript_map.csv](manuscript_map.csv)。図3.1～3.10を包括的に「そのまま可」とは認定しない。**Voxel移送/Merge/Restore/合法性の正しい構造説明は維持候補**で、学習矢印と条件付き二段/最終一回の位置付けを更新する。Encoder全面置換はしないので編集図の大幅描き直しは不要と見込むが、各図caption/接続は最終コードで確認する。

PDF40–49のActor/Scorerのcore寸法説明は維持し、144残差と学習対象/固定priorを追加。PDF49–52のRoute8式・max3手順・Adam1e−4/clip5等はそのまま使えない。二Optimizer、実測定数、実標本の条件付き確率、参照KL、Scorer補助損失へ修正する。旧78頁式番号を移植しない。

第4章Route8の78更新/現表4.4、結論の別Amount2000StepはRoute12結果へ差替えが必要で、joint設計を選ぶことでそのまま使えるようにはならない。旧結果は正しいラベルで参考比較へ残せる。最小変更より科学的整合性を優先する。

## 第14章：全97指摘への対応

[02_issue_plan.csv](02_issue_plan.csv)に二次の**97件すべての原文、PDFページ、個別locator、状態、根拠を保持**し、phase3設計の効果/対応/対象/証拠/完了条件/優先度/リスクを追加した。同じ原因は二次のP01～P10を継続利用。計画を作っただけでAへ格上げしていない。

|共通ID|設計で対応する範囲|別途必要な作業|
|---|---|---|
|P01版/結果|jointの採用方法を一つへ確定|旧78頁・旧図の出所、現3–5章の混在修正|
|P02学習対象/目的|両段の有効な更新と最終RD信号|実勾配・行動・学習対照の実証|
|P03履歴/独立性|設計変更だけでは解決しない|全祖先、校正、selectionの利用台帳|
|P04実験不足|統一評価/アブレーションを計画|9点、操作統計、時間、seed、原CSV|
|P05VVN/Codec|使用範囲を正確に説明|原典、公平条件、SLNE不使用、主side|
|P06記号|実コードへ合わせられる|X/A/YとN0/N1、rate単位の改稿|
|P07参考文献|無関係|一次書誌と引用番号確認|
|P08体裁|無関係|誤字・重複caption・図/単位|
|P09再現|manifest/adapterを計画|README、任意PLY、環境、権利/公開|
|P10著者手続|無関係|生成AI利用規定、類似度検査、著者回答|

二次主状態D50/E20/F8/G17/H2を継承し、今回は解決済み件数を増やしていない。追加訓練の計画が今回は生じるが、教授の原文が全97項目について共同訓練を要求するわけではない。生成AI支援の実際の利用を隠す回答はしない。

## 第15章：想定追加質問と回答範囲

|質問|現在回答できること|不足する証拠/作業|
|---|---|---|
|なぜ今jointへ変えるのか|教授の形式要件ではなく、基本と追加の協調適応という研究目的のため|joint対照で有用性を示す。優越未証明なら主張限定|
|全18270が学ぶのか|否。未使用層と条件分岐あり、固定42/Codecは別|gradient_coverageのActual版、到達率/更新を提出|
|両段が更新されればjoint成功か|同じ最終RDから更新は実装上joint。有効性は別|更新なし/片段学習との差とBD非劣化|
|初期性能をわざと落としていないか|同じ初期重み、探索0更新0等価を必須にする|G0の実ストリーム比較|
|固定priorだけで十分では|priorは継承知識。少数fixtureで学習残差は変化するが生成改善証明ではない|固定prior同じの凍結対照、必要時prior対照|
|なぜ42は固定か|確率整合/高分散と2週間の制約、旧能力維持|適応しない制限を明記。全編集器学習とは呼ばない|
|CountとMergeの効果を足せるか|最終RDで評価し加算BDの相乗主張はしない|同入力の構成アブレーション|
|最新halfが最良か|6000は開発僅か改善/固定悪化、四指標最良でない|正式更新0と凍結対照|
|教師が評価フレームに漏れていないか|祖先Selectorに旧掲載フレーム使用が確認できる|全祖先利用歴。不明なら独立性未証明|
|GTがない推論が可能か|特徴の入力自身参照とMPEG GTは別。現入口は曲線準備等の依存あり|adapterで推論と評価分離、任意PLY試験|
|2週間で−5%か|保証できない。既存最高維持と学習寄与の証明が先|Day5判定、未達なら保護モデルを正しく掲載|

## 第16章：2週間の作業日程と計算予算

期限の正確な日付は未指定。Day1=本判断の確認/着手日、Day14=提出準備完了とする。現在日からの目安は12/29～1/11だが大学締切を意味しない。

|日|作業|打切り条件/成果|
|---|---|---|
|Day1|採用案確認、全依存とsource/initial manifest、G0更新0の開発比較、旧モデル温存|初期不一致なら学習に進まない|
|Day2|sharedの確率trace/二Optimizer/KL最小実装とグラフ/再開試験|grad未接続なら対象を偽装せず原因を修正|
|Day3|16更新の凍結/片段/joint・α0と既存.75の最小比較、候補とScorer診断|異常なKL/品質劣化は停止、1日以内で原因を絞る|
|Day4|有望2方式だけ32/64、開発9点・短期seed対照|候補生成改善と選択改善を区別|
|Day5|joint採否の固定期限|両段実更新＋決定的開発非劣化がなければ代替へ|
|Day6～7|採用候補のみ必要量の訓練・アブレーション、正式固定確認|訓練延長は改善傾向とActual予算がある場合のみ|
|Day8～9|設計/Checkpointを固定し最終Test、全系列9点、Akima/PCHIP/ricardo|Testで再選定しない。不足/不成立も記録|
|Day10|任意PLY/Decoder、時間cold/warm、条件が揃えばVVN比較|不可能なVVN公平比較を優越表にしない|
|Day1～11並行|第3章/書誌/体裁/履歴/第4章の構造を修正|未測定数値は埋めない|
|Day11～12|全図表/数式/Checkpoint/実行コマンドを照合|旧Route8混在を除去|
|Day13～14|教授確認、PDF通読、再現/提出物・AI規定・類似度手続|新設計・追加訓練を凍結|

### 時間見積の根拠と不確実性

今回保存した最新64行（6871行取得時点の後にもう一度取得した統計snapshotは別時点）はwarm half、平均2.016秒、中央値1.839、p95 4.534、新規Actual0、reuse327件、CF分岐153件。`latest_log_statistics.json`が正確なsnapshot行数を持つ。これは新jointの時間ではない。基本が変わればwarm Actualの一致率が下がる。

既存shared stage_joint8は合計161.46秒（約20.18秒/iteration、新規Actual20）、固定8は104.79秒（約13.10秒、新規8）でキャッシュ条件が違う。同じ数値を純学習差とは呼ばない。別の既存共同型の例は平均13.59～29.65秒/Step（4件、キャッシュ/観測条件が異なる）。これを仮の容量計画として16更新約4～8分、32約7～16分、64約15～32分、初期化/Validationを除く。新規Actualで大きく増えるため上限保証ではない。Scorer/Encoder/Codecの追加実行数を最初の4～8Stepで測り直す。

half正式Validationは初回1508秒/新規24、6000回665秒/新規0。jointで同時間を期待しない。訓練3frame9点＝27条件のActual予算を基準に、各Step基本A＋最終2候補なら最大3候補出力の評価（さらにRoot等プレビューあり）。新規Actual数は重複とキャッシュで変わる。16/32/64で単純48/96/192件はこの3出力部分だけの上側見積であり全Native/Root回数の上限ではない。

短期比較はまず合計96～160更新、1日内にActual予算と傾向を判断。正式評価は4frame×9点を群ごと36条件、9系列なら81条件、初期/更新/構成比較分を加える。1条件のcold時間は未測定なので、4～8条件pilotで`T=準備+Σ新規Actual時間+preview+quality`を更新する。GPU使用は既存訓練と競合しない枠を確保してから。今回GPU処理は実行していない。

残り全期間を訓練へ配分しない。Day5/Day7の打切りを超えて「長期で戻るはず」と継続しない。

## 第17章：リスク、代替案、最終判断

### 代替と切替

- **Day3**：グラフ/確率の不整合が直らなければ、新jointを実験候補に留め、保護Route10/halfの論文整理を並行継続。
- **Day5**：同予算対照で基本と追加の実更新および開発非劣化を示せない場合、共同学習の主張を正式手法から外す。保護Route10を主性能結果、halfを残差適応の追加実験とする案を著者/教授へ提示。
- **Day7**：正式固定/開発4指標の非劣化が未達ならjointを最高性能モデルとして採用しない。初期性能や一部改善は、jointの限界・比較として正しく報告できる。

過去Route10が高性能でも論文で全体jointと書けるわけではない。half6000も固定非劣化を満たさない。比較モデルの名称・学習範囲・指標を別掲することが代替条件。

### 明確な回答

1. **共同学習化は現実的か**：既存shared再利用による限定的な共同微調整の実装は現実的。性能改善/2週間での正式採用は未確定。
2. **大部分の固定管理重みを学習できるか**：有効判断層は可能性が高い。Root未使用672等を除外し、各分岐の実測被覆を確認。今回7モジュールのグラフ疎通まで。過去sharedは観測含む9群のActual更新記録があるが、提案する新設定での全モジュールActual成功は未実施。
3. **妥当な保持法**：同じ事前重みから段階的解凍、同一状態/合法候補KL、低LR＋モジュールclip、最終RD、早期停止。観測/Codec固定を開示。
4. **論文の維持範囲**：正しいVoxel/階層/移送/Actor/Scorer図は維持候補。Route8学習節と実験、別方式の結論は置換必須。
5. **変更対象**：第10章の新jointオプション、shared_training、trace wrapper、first_planner、記録/adapter。旧False/他Route/Codecは不変。
6. **改善の根拠**：継承更新0の高性能、旧jointの一部改善、既存グラフ接続、half開発微改善。どれもjoint優越の証明ではなく、短期試験を行う合理性の根拠。
7. **最優先**：正式初期の同条件再現＋実データtrace/gradient被覆の16更新試験。全層解凍・長期開始が先ではない。
8. **まだ回答できないもの**：祖先42等の完全データ履歴、全依存Parameter厳密総数、旧78頁/旧図出所、最新half初期正式4値、全系列同条件学習効果、VVN重み/配布権利、公平比較、jointの汎化と−5%。

保護の前後検証は`integrity_after.json`。既存ソース、一次二次資料、ロードした保護Checkpointは変更しない。ユーザーRunの自然な進行は本調査による変更ではない。本書の計画は実装・実測が完了したと見なす根拠にはならない。


### 追記：診断と実装の境界

独立CPU試験のcostは手製の固定fixtureであり、性能指標として掲載してはならない。試験の最適化loss低下や確率変化を、RD改善・候補生成能力改善へ読み替えない。Root入力の2種類のfixture結果を両方残したのはこの区別のためである。

新方式でのログ集計は「Parameter Tensorにgradが存在する総要素」と「grad非ゼロ要素」を分ける。実推論判断に影響したparameterの厳密個数は通常、微小摂動の因果試験を全要素へ実施しない限り数えられない。提出用には個数を捏造せず、モジュールごとの固定入力での方策変化、候補/Plan/選択の変化、RDの差を証拠とする。

教授の97件台帳のphase3欄は共通原因別の作業を紐付けたもので、個別の原文と修正locatorはphase2列を引き継ぐ。共通作業が完了しても各項目の原文に対する改稿・証拠確認を行うまで解決済みとしない。
