from pathlib import Path
import json,csv,hashlib,statistics
import numpy as np
O=Path(__file__).parent
speed=json.loads((O/'speed_summary.json').read_text());resume=json.loads((O/'latest_resume_equivalence.json').read_text());obs=json.loads((O/'observer_parameters.json').read_text());codec=json.loads((O/'codec_parameters.json').read_text())
rows=list(csv.DictReader(Path('reports/report37_route12_joint/02_issue_plan.csv').open()));fields=list(rows[0])+['Report38コード対応','Report38検証証拠','Report38未完了と完了条件']
for r in rows:
 g=r['共通問題ID']
 if g=='P02':a='段階境界・Prune勾配ガードを維持。KL連続半減を段別cooldown/回復へ変更。全体観測の固定範囲を明記';e='tests_final.log、observer_parameters.json、latest_resume_equivalence.json、Report37全群更新';u='同条件全9点で学習寄与・汎化を確認。観測42を含む全重み共同学習とは書かない'
 elif g=='P04':a='Episode平均を実累積Stepへ統一、有限値数/Optimizer回数を保存。I/O・CPU時計・メモリを記録';e='comparison.json、full_update_cache_equivalence.json、ablation.json、scorer_audit.json';u='hybrid18条件/開発9点/複数seed/独立Test。点コストをBD-rateと呼ばない'
 elif g=='P09':a='任意実PLY幅3の品質不要推論を修正。immutable journal/復元、旧Runの隔離コードexport';e='real_ply_result.json、latest_resume_equivalence.json、export_saved_bundle.log、JOINT_README';u='クリーン環境再現、権利、公開重み/パス設定は別途必要。入力試験を未学習系列と呼ばない'
 else:a='二次・三次の個別原文/locator/計画を維持。設計変更で解消扱いにしない';e='Report35-1/Report36と既存CSV原文列';u='個別の論文改稿・出典確認・履歴・著者手続を完了し再照合'
 r.update(dict(zip(fields[-3:],[a,e,u])))
with (O/'02_issue_plan.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
assert len(rows)==97
prep=obs['total_parameters']+18270
param=dict(observer=obs,editing_total=18270,editing_optimizer_ceiling=17598,preprocessor_total=prep,observer_percent=100*obs['total_parameters']/prep,editing_trainable_percent=100*17598/18270,preprocessor_trainable_percent=100*17598/prep,external_codec=codec,reference_policy_parameters=17644,note='reference Root shared, reference copies excluded from inference totals; actual grad/forward counts depend on visited states')
(O/'parameter_summary.json').write_text(json.dumps(param,indent=2))
text=f'''# Report38：共同学習経路の修正・高速化・最終監査

## 1. 結論と開始可否

**正式長期訓練：NO-GO。独立短期・回帰試験：GO。** 理由は実装の起動不能ではなく、最新revisionの正式hybrid全18条件・学習後の開発全9点・学習によるBD-rate改善の必須証拠がまだないため。性能未確認のまま10000更新を推奨しない。既存Run PID573683は停止・再開せず保護した。

Report35/35-1/36/37の原本照合・97件台帳・過去Actualを再利用した。今回PDF再抽出や全Git履歴・同じCheckpoint比較の反復は行っていない。新規GPU評価/長期訓練はゼロ。今回の測定はCPU専用契約を明記し、hybrid性能へ流用しない。

## 2. 最終設計と修正

|箇所|発見した問題|修正と根拠|
|---|---|---|
|joint_run/storage|毎Step全履歴のCheckpoint/CSV再書込、累積回数のO(n)再集計|immutable content-addressed eventsへ詳細を保存、Checkpointは参照、CSVはscalar追記、メモリ履歴はscalar化。学習/教師は削減しない|
|joint_monitor|旧Episode表記、旧ログ横軸の解釈、NaN/invalid行、未完了Episode|完成Episodeのみ実最終Stepで描く。有限値ごとの分母、valid Step数、累積Optimizer回数、混在stageをCSV記録。Validationは実施位置のみ|
|joint_control|KL超過で毎Step全段を半減し続ける|段別、100環境Stepのcooldown、倍率下限.05、KL<.005なら100Step間隔で×1.25回復（上限1）。状態はOptimizer groupへ保存|
|joint_run|Episode再開でCheckpoint/PNG再生成、plot出力先にconfigがない|last_closed_episodeを保存し二重close回避、再描画先へconfigもコピー|
|joint_ply|幅3プレビュー後、metric=Noneの推論でMPEGを呼んだ|最終ストリームをdeferred-qualityのNative経路で取得。正解PSNR/法線は不要|
|joint_trace|Root初期参照を二重コピー|同じ固定参照を共有し、値・推論・KLを維持。単体試験あり|
|joint_fixed_cache|LRUから消えた入力で固定42を再Forward|明示オプションのRun内厳密キャッシュ。学習中の基本/後段方策・最終Planはキャッシュしない|
|joint_saved_revision|新コードのsource guardにより稼働中旧Runを現作業木で再開できない|保存済みコードを新しい隔離bundleへexport。元Runは変更せず、guardを無効化しない。compressの兄弟構造も保持|

既存shared/half/Route10/False/Codec/Decoderは変更していない。新旧差分・退避はbefore.tar.gz/before_sha.json。固定観測のキャッシュは固定前処理サブネットの結果であって、保存済み旧Route10最適Planの代入ではない。未知入力では最初にForwardする。

## 3. 段階・数学・保存再開

正式horizonの0–10%は後段Residual＋Scorer、10–20%はCoreも、20–40%は基本Root/Selectorも、40–100%は基本6群と後段を共同更新。10000Stepでは解凍開始は1001/2001/4001。実updaterを0/999/1000/1999/2000/3999/4000/9999で試験。短縮horizonだけの確認ではない。Optimizerへの登録とrequires_grad/grad/更新は別監査。

基本は最終cost J(Y)−J(X)、後段はJ(Y)−J(A)、更新前EMAを用いたcost Advantage×実標本logπ。Scorerは実測二軸差のHuber/順位。Root/離散判断/連続配置の参照KLは同一条件で比較する。half条件付き期待RDを無条件に混ぜず、古いActor logπをPGへ再利用しない。Scalar損失減少、確率変化、実行動変化、BD-rateを区別する。

新journal形式はeventsのSHAと連続Stepを検証。Checkpoint未採用の孤立eventは残す。詳細データは消さず、CSV/メモリの重複だけを減らす。復元にはCheckpointに加えて同じRunのeventsが必要。Checkpoint単体配布では不十分。コード変更を隠して古いRunをresumeしない。

最新キャッシュ有効コードの2＋2対連続4で、model/Optimizer/Archive/専用・Torch・NumPy・Python RNGとEpisode完了位置はすべて一致（latest_resume_equivalence.json）。探索0での保存形式・段階・キャッシュ試験であり、学習効果の試験ではない。直後のRoot参照共有・event破損ガード等は単体回帰で確認し、全研究性能を再評価したとはしない。

## 4. パラメータ監査

|区分|総parameter|学習/Optimizerの上限|備考|
|---|---:|---:|---|
|固定観測42実インスタンス|625792|0|buffer4679は別。1条件で実Forward使用492621要素|
|編集管理8群|18270|17598|Root未使用decision576＋dual96を除外。各Step全要素に勾配が出るとは限らない|
|前処理合計|{prep}|17598|推論時の重複なし。学習参照は別|
|外部SOPA|{codec['SOPA']['parameters']}|0|CPU実クラスのnamed_parametersで確認|
|外部SR|{codec['SR']['parameters']}|0|同上|
|AE保存モデル（AE0で不使用）|{codec['AE_saved_inactive_AE0']['parameters']}|0|active総数へ加えない|

観測割合{param['observer_percent']:.3f}%。編集群内の学習可能割合{param['editing_trainable_percent']:.3f}%、観測込み前処理では{param['preprocessor_trainable_percent']:.3f}%。参照方策17644parameterは訓練専用で別集計。過去のstate要素数とParameter数を混ぜない。固定観測の祖先データ履歴はなお不完全。原子Add/Prune/Adjust確率の周辺化と高分散問題が未解決なので、証拠なく部分解凍はしなかった。

観測のForward使用数は全固定サブネット計算を数えたもので、最終Pruneへ因果的に寄与した数ではない。キャッシュhitでは実行ゼロと正直に記録する。学習可能な基本/後段の出力や確率を古いキャッシュへ置換しない。

## 5. 学習停滞・最小対照

4更新の重み固定、基本のみ学習、共同学習を同じ初期・seed・入力順・予算上限で比較した（ablation.json）。全方式の探索0 loot/david幅3で選択Planは同じ、平均J−0.0556088874、Regret0。学習による候補/選択改善を検出できていない。時間の制限からこれを長期収束の断定や−5%到達保証へ読み替えない。

4Step/8候補のScorer診断では軸MAE0.242587（教師gainの尺度）、探索での有害採択1、greedyの有害採択0、分類上の見逃し0（scorer_audit.json）。この集合では選択器が既に最良を選ぶ。Scorer誤差を減らすだけでは改善せず、生成候補の質・初段と後段の共同効果が必要。現在の有効PG/非ゼロ更新は確認済みだが、性能改善の証拠とは別。

次はGPU利用可能時に同じ初期/短期後の開発全9点と、候補事後最良/Network選択を比較する。固定Testや単一有利系列による設計選定はしない。指標のために初期性能を壊す、Keepへ誘導する、loss曲線を加工することはしていない。

## 6. 高速化の実測

### 同じ点・RNG・初期重み・Optimizerでの反復update

入力観測をLRUから外した状態を再現し、固定観測キャッシュだけを切替。初回prime後、CPU・Actual warm・同じ1条件を各3回測定。候補生成、SOPA/SR、Actual値、逆伝播、Optimizerを含むupdate、ログ/PNGは除く。各反復後は初期へ戻すため、学習改善を示す実験ではない。

|条件|平均秒|中央値|p95|新規Actual|Native要求|
|---|---:|---:|---:|---:|---:|
|固定観測を再Forward|{speed['uncached']['mean']:.4f}|{speed['uncached']['median']:.4f}|{speed['uncached']['p95']:.4f}|0|0|
|厳密キャッシュhit|{speed['cached']['mean']:.4f}|{speed['cached']['median']:.4f}|{speed['cached']['p95']:.4f}|0|0|

**この限定条件で{speed['reduction_percent']:.2f}%短縮。** Plan/bits/D1/D2/lossが同値、生勾配・Optimizer・更新後重みもbitwise一致（full_update_cache_equivalence.json）。今回のPlanはKeep結果の1条件であり、全系列・hybrid・cold・異なる編集候補へ一般化した50%達成ではない。実験用Optimizerに未使用要素が登録されてもgrad=Noneで更新されず、正式runnerは672を登録からも除く。

支配部分はfirst_secondsで、再Forward側約3.8秒、hit側約.28秒。Backwardは約.003秒で、ここを最適化しても効果は小さい。固定Encoder内部にも既存の重みversion付きcacheがあり、それを重複実装していない。追加cacheは固定42の観測/Prune候補生成・実現結果全体をRun内でmemoする。

キーは元PLY byte/path、q、旧grid byte、固定NN全state、Native/metric契約、context byte、recipe、関係コード、seed、近傍尺度。参照するgrid/prune/low/logits/復号/streamもSHA検証。観測が学習対象または重み更新済みならbypass。重み/context/旧grid変更の失効テストあり。

### I/Oのみと一般Stepの限界

io_benchmark.jsonは保存済みtelemetryを100/1000行にした保存処理単独の試験。1000行で旧約.189秒→journal約.00052秒。NN/Codecを含むStep全体の短縮率ではない。4点CPU試験のfast15.70秒/legacy10.33秒という別測定も残した（comparison.json）。初期化/実行負荷が揃わず、I/Oは元のseconds列に含まれないので、これを高速化成功とも設計悪化とも判定しない。

cold/cache missでは新規Actualが支配する。Report37の初回230秒をwarmの1.8秒と直接比べない。GPU/hybridは使用中のため同条件before/after計測なし。CPU利用時間・main RSS・NN群時間・Native要求・I/Oを追加記録したが、全workerのRSSやGPU同期内訳まで完全計測したとはしない。epoch PNG/Validationを含む全壁時計の50%短縮は未確認。

## 7. ログ・PNG・任意PLY

Episode番号、実完了Step、Episode内全/有効Step数、各損失の有限値分母、累積Optimizer呼出数を保存。横軸はTraining Step、縦軸はEpisode平均。100Stepなら100/200/300へ描く。Validationは実測位置の点のみ、解凍境界は到達したStepで表示し、未到達の境界で横軸を引き延ばさない。未完了Episode、NaN、invalid文字列を正常平均へ混ぜない。旧CSVは独立出力先へ再描画でき、元Runを変更しない。PNGは既存Agg/Pillow検証/atomic replaceを継承。

最新再開試験12PNGを検証、EpisodeはStep2/4で連続、再開時に0へ戻らない。scalarCSVとJSONイベントを併存させ、詳細candidate/gradient監査を消していない。

未登録実点群（loot1102を別ファイル入口で入力、幅3）から編集・符号化・復号まで成功、総7560bits（real_ply_result.json）。新しいPLY入口の試験で、未知/未学習系列の汎化試験ではない。正解Plan・GT法線・PSNRを選択に使っていない。研究サーバ上のcohort/依存weightsが必要という公開再現性の制約は残る。

## 8. 正式評価と教授97件

稼働中の既存Runの初期開発36条件の保存集計はD1−3.536262/D2−4.406932、旧Route10と一致した。既存revisionの結果を再利用したもので、今回改良版hybrid全18条件の新規確認ではない。固定−3.431876/−4.069209、開発−3.536262/−4.406932を保護。改良版の全9点BD-rate/学習後非劣化は未検証。

02_issue_plan.csvは97件の原文・locator・従来状態を保持し、今回のコード対応/証拠/残存条件を追記。コードの存在だけで解決済みに上げない。論文のRoute8学習節・78更新実験・別方式の結論は新設計/結果へ統一が必要。Voxel移送/Merge/Restore/合法性/core構造の正しい部分は維持できる。SLNE不使用、SOPAとdownsampleの区別、記号、参考文献、祖先履歴、AI規定、類似度検査、配布権利は設計変更では解消しない。

教授への回答：なぜ42固定か→既存知識保持と原子確率問題未解決。何を共同学習するか→基本判断6群＋追加Actor/Scorer、観測込み全重みではない。学習寄与は→実更新と有効性を区別、現4更新では未検出。なぜ高速か→不変サブネットの再計算と履歴の重複保存を削減、Codec精度/測定を省略しない。未知入力か→汎用入口は通ったが独立性は祖先履歴まで必要。

## 9. 推奨設定・残作業

無条件の10000更新ではなく、まず同horizon境界の単体確認＋加速した短期joint16–64更新と開発評価でDay5まで採否判断。正式候補は仮に2000Step（20Episode×100、joint1200Step）、Validation500Step間隔。firstLR1e−5、second1e−4、探索.45→.08、KL .1/.02は開始候補で未最適化。固定観測cacheを明示し、新しい空Runを使う。

CPU warm/cachedの1.8秒だけなら2000Step約1時間だが、cache miss/新規Actual/Validation/PNGを含めると数時間～1日へ増える。hybridの確実な所要時間は4–8Step pilot後に決める。−5%は目標、未達成。Day7までに正式候補が非劣化を示さなければ保護旧最良を主性能結果にする。

必須残項目：GPU空き枠でhybrid18条件、開発全9点の学習前後/固定対照、系列別結果と祖先分割、独立Test（選定後）、幅/編集種別を増やした速度同等性、公開再現環境/ライセンス。これらがないため正式長期はNO-GOのまま。

## 10. コマンドと保護

開始/再開/評価/plotはJOINT_READMEのReport38節。旧稼働Runは旧保存コードを隔離bundleへexportした。`report38_saved_bundle/myNet`から再開することで現在作業木のsource guardを無効化しない。exportだけを実行し、旧訓練の停止/再開は行っていない。

source snapshotとeventsをCheckpointと一緒に保持する。既存planning_input未コミット差分、Route10/half/shared/False、SparsePCGC/Decoder、既存Checkpoint/ログは保護。中断したのは今回作った診断Run2本だけ（cache参照先不足で重複符号化を避けるため）、そのログは残した。失敗した初期benchmark設定も保存し、速度証拠から除外した。
'''
(O/'Report38.md').write_text(text)
