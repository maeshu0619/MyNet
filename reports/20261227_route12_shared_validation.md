# Route12 shared-policy：実装・短期Actual検証レポート

## 判定

**研究試験版を実装したが、性能改善を含む全完成条件は未達である。既存最良モデルを置き換えない。** 更新0のloot/david全18条件の旧Route10等価性、学習対象の重み更新、保存再開、正常なPNG生成は確認した。一方、8更新後の固定条件・探索なし推論でRD改善を確認できなかった。正式固定・開発Validationと全9系列の学習後BD-rateも未完了である。現状を根拠に長期訓練による改善や−5%到達を推奨・保証しない。

実験台帳：`/data/maejima/log/independent_experiments/route12_unified_20261224/`（以下ROOT）。中断を挟み12月24～27日に実施。集計スクリプトは`ROOT/collect_results.py`、生集計は`ROOT/collected_results.json`。論文用の詳細な処理・数式・図は[設計資料](20261227_route12_shared_design.md)、コマンドは[README](../experiments/route12/SHARED_README.md)に記載した。

## 1. 保護と実行経路

- 変更前のRoute10/11/12とtrain.pyを`ROOT/sources_before.tar`へ保存。Git状態と差分は`git_before.txt`、`git_before.patch`へ保存した。
- 基準Checkpointと依存モデル、旧runの設定・Checkpointを`protected_snapshot/`に保護した。旧Route10の基準は`/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth`。SHA-256は`d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232`。
- `protected_manifest.json`の60ファイルは今回の終了前照合で全件一致。バックアップ内の既存Route12ソースとtrain.pyの比較では、変更はRoute12の`run.py`（明示的な新オプションのdispatch）と`README.md`だけである。既存のintegrated本体、Route10/11、Codec、Decoderは変更していない。
- 新経路は`python train.py --test_route 12 --shared-policy`。従来の`--integrated-plan`は維持した。新経路を既定へ切り替えていない。
- GPUは他の訓練に使用されていたため、新規GPU Actualを起動せず、同一hybrid契約のキャッシュ診断と独立CPU契約のActualを使った。他者のProcessを停止していない。

保護上の注意：初期に旧runのプロット再描画を行ったため、旧PNGは従来の描画関数で再生成した。旧CSV・JSONL・Checkpointは変更していないが、「全既存PNGのバイト列まで不変」とは主張しない。新しいplotコマンドは旧schemaに対して独立`--output`を要求し、同じ操作の再発を防ぐ。

## 2. 原因と変更内容

|問題|確認内容|今回の対応|残存事項|
|---|---|---|---|
|学習1候補、推論2候補|候補数・採択分布が異なる|`shared_policy.proposals/select`を学習・推論で共有。推論基準の最大2候補、二軸min>0採択、Keep、順序・重複処理を維持|探索中は標本化とgreedyの差がある|
|二候補時のPlan特定|旧更新器のcompiled一件仮定では曖昧|`completed_plan`が選択候補の座標hashでPlanを取得|既存経路は変更していない|
|探索率の解釈|条件付きsoftmax＋一様混合のεは「全体の非greedy率」ではない|既定のconditionalに加え、独立オプションstageを実装。確率εの探索枝／greedy枝を明示記録|stageの性能改善は未実証|
|報酬・基準の混在|旧75/25は基本Plan保護と最終RDを混合|75/25・50/50・25/75・0/100対照、最終RD目的とRoot保持KLを分離|どの配分が汎化に良いか未確定|
|候補選択の標本ノイズ|測定済み候補があっても選択一標本のみでcredit|`expected`で測定済み全候補・Keepの選択期待値を積分。追加Actual不要|完全なPG分散低減量は未測定|
|後段の大きな共通コスト|基本Plan品質が後段の差より大きい|`second-baseline anchor`で同じ基本Planの実測コストを後段baselineとして差し引く|初段にはこの行動依存baselineを流用しない|
|初段全体clip|観測勾配が他ヘッドも縮小する|module/stage clip対照、モジュール別pre/post・RMS・相対更新量記録|観測の不要潜在行動の周辺化は未解決|
|経験の不整合|過去標本を現在のPGへ流す危険|PGは現在の標本のみ。Archiveは絶対ActualとAnchor IDで保存|過去Archiveを有効に学習へ再利用する設計は未完成|
|キャッシュ探索漏れ|deferred経路に過去の検索先が欠ける|履歴キャッシュの検索先を追加。同一Codec入力の結果だけ利用|CPU baselineのrun間再利用に無駄が残る|
|プレビュー書込み先|原資料のNative descriptorを使うとsidecar生成先も原フォルダになり得る|不変descriptorをrun内へコピーしてから使用|学習出力キャッシュとは分離|
|PNG/Validation管理|未実施Validationの図欠落、保存中の読取りに弱い|Agg、Pillow decode、atomic replace、失敗時旧PNG保持、未測定表示|正式Validationでのbest保存のActual動作は未確認|

共通化したのは主に後段の候補生成・採択とPlanの取出しである。内部の基本Plan判断、Overlay、Root/Nativeプレビュー等は複数回ある。最終出力へのPlan適用が一回であることを、内部処理全体一回とは説明しない。

## 3. 更新0の等価性

`initial_finalcode/summary.json`は新経路の実際のNN ForwardでPlanを生成し、既存の同一hybrid契約Actualと照合した結果である。保存済み編集座標をNNの代わりに出力した結果ではない。**18/18条件で比較項目が全一致した。新規GPU符号化は行っていない。**

|系列|D1 Akima|D2 Akima|D1 PCHIP|D2 PCHIP|
|---|---:|---:|---:|---:|
|loot|−3.489198%|−3.440811%|−3.557525%|−3.443929%|
|david|−4.546397%|−4.611039%|−4.506789%|−4.549280%|
|2系列Akima平均|−4.017798%|−4.025925%|—|—|

これは訓練系列の更新0であり、固定・開発4指標の代用ではない。固定Validationのcache-only照合はlongdress幅1.75で必要キャッシュが見つからず停止した。未実測の点を旧値で埋めて新経路の正式評価済みとは扱わない。

保護する正式旧Route10値：固定D1 −3.431876%、D2 −4.069209%、開発D1 −3.536262%、D2 −4.406932%。今回、新しい学習後モデルがこれらを超えたとの証拠はない。

## 4. CPU Actualの条件と妥当性

CPU専用Native契約は`7fd3e06761030276894be046c832d00a88b6d5feff11b73da7035033167ffffb`、保護hybridは`b1416219b79295d48b932a7d7ba16d1a83c4f7fb96e8a93bbb8dec1355e0a9c1`で、混同・別名化しない。CPUの無編集9点曲線を実測し、Original GTをMPEG品質評価の参照として使用した。主streamとgeometry.side.binを含む物理bits、Original GT点数によるbppを用いる。

一件のbackend対照ではstream bytesが一致し、復号座標はソートした集合として一致した。一方、raw行順は異なるため復号PLYファイルのbyte一致ではない。これは全条件のCPU/GPU等価性証明にはならない。CPUでは正式fixed/development評価と正式bestへの昇格を禁止した。

観測NNに与えるNative descriptorについても調査した。CPU compact contextを代入すると、旧観測NNが要求するフィールド・構造・尺度と一致しなかった。そこで原入力に対する旧モデルのdescriptor仕様を維持し、入力Voxel hashを検証してrun内で使用する。GT品質は推論特徴に渡さない。

## 5. 短期Actual対照

基本条件はseed247、loot/david訓練フレーム、幅3、同じ初期重み、同じ候補上限である。以下のRDは単一点の自然対数尺度の実測目的値で、BD-rateではない。低い方が良い。

|比較|更新/iteration|平均RD（先頭4回）|平均Regret（先頭4回）|解釈|
|---|---:|---:|---:|---|
|A 更新なし・探索なし|4|−0.05560889|0|既存の決定的方策|
|B 更新なし・探索あり|4|−0.02058124|0.00058362|広域探索で自然な悪化も測定|
|C 初段のみ学習|4|−0.02058124|0.00058362|重み更新したが標本結果はBと同じ|
|D 後段のみ学習|4|−0.02058124|0.00058362|同上|
|E 旧inherited更新器|4|−0.02624564|0.00043663|一候補・異なるPG。厳密な同一候補対照ではない|
|F 共有2候補・75/25・段別clip|4|−0.02058124|0.00058362|「統一だけ」の完全な単因子実験ではない|
|G 共有2候補・最終RD・モジュールclip|4|−0.02058124|0.00058362|改善を検出できず|
|配分75/25、50/50、25/75|各4|−0.02058124|0.00058362|短期では優劣を決められない|
|期待credit／期待credit＋Anchor baseline|各4|−0.02058124|0.00058362|数式上の分散低減とActual改善を区別|

Actual上限を同じにしても、キャッシュを共有するため新規符号化数は同じではない。旧Eは候補数も違う。各runの`training_new_actual`、`budget_used`、再利用要求数は台帳に併記した。キャッシュヒット率を公平な計算速度比較に流用しない。

Gを8回まで延長した実測平均は−0.02972933、重み固定Bは−0.02972816。差は約1.18e−6にすぎず、安定した学習効果とは判断しない。期待credit＋Anchor baselineでも決定的推論は改善しなかった。

### 探索枝を明示した追加対照

`stage_joint8`と`stage_frozen8`は同じ日程・seedで8iteration実行した。双方とも初段探索3回、後段候補集合探索4回、平均実測RD **−0.04070905**、平均Regret **0.00021321**で、各Stepの選択結果は同じだった。共同版はOptimizer呼出11回、固定版は0回、固定版の全model stateは初期と一致した。

この方式の探索中の平均がconditional方式より良くても、greedy枝の割合が増えた効果を含む。学習効果とは扱わない。stageではgreedy枝に対して架空のPGを計算せず、勾配のないOptimizerもスキップするため、iteration数とOptimizer呼出回数を区別する。

### 固定条件・探索なしの推論

loot/david、幅3、seed247/248の4条件、候補上限2件で同じ比較を行った。

|項目|初期|conditional学習8回後|stage学習8回後|
|---|---:|---:|---:|
|実測RD平均|−0.05534256|−0.05534256|−0.05534256|
|選択Regret平均|0.00012818|0.00012818|0.00012818|
|測定候補|8|8|8|
|基本Planに対するD1/D2同時改善候補|6|6|6|
|Keep|0|0|0|

根拠：`cpu_probe_v2/probe.json`、`cpu_conditional_probe/probe.json`、`stage_probe/probe.json`。古い`cpu_probe/`には同時改善数の比較基準が不適切な診断が含まれるため採用しない。

固定特徴に対するActor診断は102判断、選択肢複数75判断でgreedy変更0。最大TV約0.000232、平均KL約1.00e−8。今回の小さい重み更新は、少なくともこの条件の順位境界を越えなかった。**原因は「更新していない」だけではないが、更新を大きくすれば必ず改善するとの根拠もない。**

stage第5回の総最適化損失は301.822だった。初段のlog probability合計−12352.406とAdvantage−0.0244334の積が301.811を占める。pre normは同Step初段1.425であり、大きいスカラー損失がそのまま同じ倍率の勾配になるわけではない。これは多数原子行動のlogp合計に依存するPGの尺度問題を直接示す。損失のピークを削除・圧縮して収束に見せず、生値と窓幅5Stepの移動平均を併記する。原子行動数で無条件に割ると目的関数を変え得るため、その修正は行っていない。

## 6. 勾配・全モジュールの更新

幅1.75/3を含む`final_local_split`の4回では、Root、分散Prune、Fine、Top、局所Actor、Selector、観測head、後段Actor、Scorerの全9群で非ゼロ更新を確認した。Topは幅3だけのstage8回では更新されなかったが、幅1.75条件では更新された。未使用の分岐を更新済みと扱わない。

同4回における最大L2更新量はRoot4.18e−5、観測2.86e−6、Top9.64e−6、後段Actor1.18e−3、Scorer1.17e−3。初段の最大pre normは61.24。観測を含むモジュールごとのclipで他headへの一括縮小は避けたが、勾配分散の根本解決やBD-rate改善を実証したことにはならない。

PGは標本化した条件付きtrajectoryのlog probabilityを用いる。重複候補や合法性棄却に至る潜在trajectoryを安易に消していない。観測NNの共同Add/Prune/Adjust確率をPrune利用時に周辺化できるかは未解決。出力に効かない行動が本当に独立かを確認するまでは削除しない。Root保持KLは他の全headの保持保証ではない。

Scorerは実測二軸利得の回帰・順位補助で更新する。現在のgreedy選択は離散的なので、最終RDがScorerへそのまま微分される構成ではない。すべての部品が純粋な単一RD勾配で更新されるという論文説明は不正確である。

## 7. ログ・画像・保存再開

各runにStep生値`training.jsonl/training.csv`、Episode平均`episodes.csv`、txt、Checkpointを保存する。Route1準拠の`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`へリンクを公開し、起動時に場所を表示する。今回の例は`004729_route12_stage_joint8.txt`（20261227）である。

`stage_joint8`は2Step×4Episodeで、各Episode終了Checkpointと12PNGを生成した。`total_loss.png`は実際の最適化損失、`compression.png`・`geometry.png`・`measured_rd.png`は実測成分で区別する。Pillow verifyと再decodeを実施し、atomic replace失敗時の旧PNG保持テストも合格した。Episode平均は1Episodeにつき1点、Step生値は別パネルに表示する。Validation未実施箇所は値を補間しない。

総損失のStep図には窓幅5Step・完全な5点がある区間のみの移動平均を追加した。CSVと最適化値は変更せず、Episode平均パネルと区別する。今回の短期図は単調低下しておらず、学習の成功を示す図としては扱わない。

`safe_monitor.render`はCSVから再描画でき、描画・評価は乱数状態を保存復元する。検証関数はmodelのtrain/evalとパラメータ・bufferの不変性も検査する。checkpointは全モデル、別Optimizer、現在位置、日程設定、EMA・Archive、Python/NumPy/Torch/dedicated RNG、初期化済みCUDA RNG、最良指標と履歴を保存する。schedulerは位置と設定から再構築する方式である。

`cpu_joint`の4＋4再開と連続8、幅1.75/3の2＋2再開と連続4で、model・Optimizer・各CPU RNG・Archiveが完全一致した。最新のrun内descriptorコピーを含む`final_local_split`と`final_continuous4`も一致した。CUDAでの実再開は未検証である。

追加したstage探索方式でも、予定8回のhorizonを固定した2＋2再開と連続実行の4回時点を比較し、model・Optimizer・dedicated/Torch/NumPy/Python RNG・Archiveが全件一致した（`collected_results.json:checks.stage_resume`）。

初期/latest/Episode/単軸best/共同bestを分離する。共同bestは事前定義した旧正式4指標の非劣化と少なくとも1指標改善が条件である。今回、正式Validation未完了なので新しい共同bestへの昇格はない。

## 8. 計算時間と追加測定

stage共同8iterationのStep時間合計161.46秒、重み固定8iteration104.79秒。これはCPU・キャッシュ条件が異なり、新規Actual20対8の差がある。差56.66秒をBackwardや共同学習だけの追加コストとは解釈しない。Step時間の平均・中央値・p95とcache件数は`collected_results.json`に保存した。baseline作成・probe・プロット等の総壁時計とは異なる。

旧1600更新runはStep時間合計19,812.63秒（5.50時間）、平均12.38秒、Validation履歴なしだった。今回は旧runを変更せず保存値を読んだ。新CPU試験との速度比較や高速化率は計算できない。

推論高速化の主張はしない。安全な計算共有は不変descriptorの再利用、既存Actual検索漏れ修正、不要な評価グラフ構築抑制に限定した。学習中のNN出力を古いモデルのキャッシュで置換していない。凍結Encoder特徴キャッシュ、GPU観測、Plan専用Prune実現等は未実装である。

新規Actualの成功result数・重複入力数・Codec時間は`final_inventory.json`に終了時点の集計を保存する。budget値は失敗前のchargeやbaselineを含む場合があり、物理符号化成功数とは区別する。hybridの更新0照合は既存結果再利用、短期訓練の新規符号化はCPUである。

終了時点ではCPU Codec成功result **164件**、キャッシュ入力キーのユニーク数 **113件**、resultに記録されたCodec処理時間合計 **1264.78秒**だった。同一入力の再符号化51件を含み、成功件数を新規候補数と呼ばない。baseline・再開・probe等を含む集計で、訓練Step時間の合計とは異なる。

## 9. 未達条件と次の優先事項

1. **学習による候補品質・選択改善が未実証。** 低LRを無根拠に増やすより、同一状態の良否候補と判断境界を固定し、どのPG・Scorer項が正しい方向へ更新しているかを、ヘッド別に共通候補上で確認する。今回は小さな更新とgreedy不変までは確認した。
2. **潜在行動の信用割当が未解決。** 観測の依存グラフと最終出力への影響を記録し、出力不変の潜在変数だけを正確に周辺化する。joint logpを単純に平均化・削除する変更は行わない。
3. **Scorer教師と最終選択の整合性。** min二軸教師の回帰・順位補助が誤採択と見逃しを減らすかを独立校正系列で検証する。Keep増加だけを成功にしない。後段期待creditは候補提案の学習であり、ScorerのRD直接最適化を代替しない。
4. **系列・条件の不足。** 今回は主に2訓練フレーム・1～2幅であり、未学習形状の学習改善は未実証。固定Validationを調整に使わず、訓練・校正・内部評価の役割を守って追加する。
5. **正式全9点の学習後評価が必要。** GPUが使用可能な時点で、まず更新0の正式4指標を新Forwardで一度照合する。校正で有望な学習版だけ正式評価へ進める。現時点で長期訓練だけに解決を委ねない。
6. **速度の公平な比較が必要。** 旧Route10/11/12と新経路を同backend・同入力・同キャッシュ・同Actual回数で測る。CPU baseline再利用の改善も正確な契約・品質キーの下で行う。

全14完成条件のうち、既存保護、訓練/推論の共通化機構、重み更新、ログ/PNG、CPU保存再開は確認した。正式更新0全Validation、汎化、学習改善、学習後正式BD-rate非劣化、GPU再開等は未達である。**完成済み・正式採用・長期収束確認済みとは報告しない。**

## 10. 変更ファイルと証拠

新規：`shared_policy.py`、`shared_training.py`、`shared_run.py`、`shared_input.py`、`shared_monitor.py`、`shared_runtime.py`、`safe_monitor.py`、`validation_guard.py`、`cache_only.py`、`cpu_diagnostic.py`、`shared_probe.py`、`ablation_suite.py`、`shared_tests.py`、`update_tests.py`、`paper_figures.py`、`SHARED_README.md`。既存変更はRoute12 dispatchとREADMEの案内。

主要コード参照：

- `shared_policy.py:9 proposals`、`:29 select`、`:44 completed_plan`、`:50 Models`。
- `shared_training.py:15 update`：実測・credit・補助損失・clip・更新・監視。
- `shared_run.py:86 result_row`、`:159 evaluate`、`:187 checkpoint`、`:195 train`、`:297 main`。
- `shared_input.py:7 local_contexts`：不変入力descriptorのローカル化。
- `safe_monitor.py:12 png`、`:33 render`：画像検証とatomic更新。
- `validation_guard.py:8 preserve`、`:28 preserve_rng`：評価/描画による状態変更防止。
- `shared_probe.py:11 compare`：同一条件の学習前後診断。

テスト：`ROOT/tests_final_complete.log`は最終の移動平均表示変更を含め23件合格。既存Plan/Route10回帰、shared候補/選択、勾配更新fixture、乱数保護、PNG破損防止等を含む。fixture合格をActual性能改善と読み替えない。

設計図8件は`reports/figures/route12_shared/`にPNGとSVGで保存した。各図は現在の実験的設計を説明するもので、未実証の性能を図中に付与していない。
