# Report42：実測9点BD-rate共同学習の実装・再開検証と採用判定

2026-12-30。Report41の続報。一次・二次調査、Report36～41の確認済み事項は再利用し、BD経路の残作業とその後の追加指定に限定した。

## 1. 結論

**正式な長期訓練・改善モデルとしての採用はNO-GO。** 新しい独立経路の実装は進んだが、Where学習8曲線後の探索なし開発4フレーム平均は両軸とも初期より微小に悪化した。loot単独の約0.001 percentage point（以下pp）の改善は他フレームへ再現されていない。これを学習成功・−5%への到達見込みとは報告しない。旧Route10、half/shared/joint、False経路と既存最良モデルは置き換えていない。長期訓練は開始していない。

- 従来固定、新BD fixed、新BD where更新0のhybrid全18条件は一致。初期性能を意図的に落としていない。
- Where、Adapter、fuse_mlpを実際のPrune判断へ接続。実測BD主損失による勾配と実更新を確認。ただし、特徴層の性能寄与は別問題。
- 同一初期値・seed・9点収集周期のA/B/C各8曲線を完了。Actual上限は共通400件だが実消費は106/103/136件で、計算消費まで同一とは言わない。
- 検証付き固定Codecプレビュー再利用で、warm・観測固定の同条件2曲線を **34.684→17.094秒、32.756→15.941秒（50.72%、51.34%短縮）**。Plan/physical bits/復号/損失/生勾配/更新/Optimizer/RNGは一致。観測学習時やcold条件にも51%を一般化しない。
- Stage1の安全な停滞→Where移行を実点群10曲線で確認。Adapter/fusionへは、別々の更新位置における**連続2回**の安全な開発改善・編集変化・現在段階の有効更新を要求する最終仕様へ強化した。時間だけでは解凍しない。

実装の数学・限定範囲は [design_notes.md](design_notes.md)、実行入口は [BD_FORMAL_README.md](../../experiments/route12/BD_FORMAL_README.md)。コードが起動できることと、研究上の性能採用可否は分ける。

## 2. 変更ファイルと目的

|ファイル/関数|変更内容|
|---|---|
|`experiments/route12/bd_run.py:main/collect/deterministic`|v2の9点transaction、開発Validation、初期/最新/best/段階別保存、Optimizer/RNG/EMA/ゲート復元、source snapshot、CSV/PNG、推論入口|
|`bd_observer.py:PruneWhere.order/score`|固定文脈の条件付きPrune順位、実試行prefixとのID照合、専用RNG、学習特徴との接続|
|`bd_features.py:PruneFeatures`|現在Adapter/fusionをPrune入力へ接続。固定Add/Adjust/Amountを変更しない別枝。元pool正規化と標準化を正しい単位で適用|
|`bd_features.py:differentiable_pool_score/differentiable_standardize/feature_rms`|学習枝の平均・スケールを不当にdetachせず微分。定数poolのsqrt(0)由来NaNを防止。有限差分試験|
|`bd_prefix.py:FusionPrefix`|固定384ch prefix cacheと現在suffixを分離して再計算|
|`bd_control.py:StageGate`|両軸安全性、実勾配/更新、編集変化、連続開発確認、Stage1停滞解除と再開状態|
|`bd_inputs.py:GeometryReuse`|元点群のKDTree/axis orderのみを内容署名付きLRUで共有。学習特徴やPlanをcacheしない|
|`bd_preview.py:ContractPreview`|Codec/SR/geometryプレビューの検証receipt、backend/入力/特徴/ordered X2の内容hash照合|
|`bd42_tests.py`|回帰・制御・正規化微分・cache完全性・PNG・保存状態の検証|

既存 `bd_point.py / bd_objective.py / bd_tests.py`、ユーザーの未コミット `run.py / planning_input.py` は本作業開始時のhashと同一。`BD_README.md` の旧本文は `before/BD_README.md` へ保存し、新READMEへ案内した。beforeソース・Git状態/差分、最終の保護照合は本ディレクトリの証跡を参照。

## 3. 最終Networkと学習目的

入力→量子化→固定42の文脈・候補pool・Amount/Add/Adjust→条件付きPrune Where→基本6群のPlan判断→Overlay/多解像度特徴→追加最大2候補→Scorer→完成Plan→元Voxel集合へ一括適用→既存SparsePCGCの実符号化/復号。**最終Plan適用は一回だが、内部の候補生成・仮想配列・Native/SR評価は複数回残る。** CodecとDecoderは変更していない。

\[
J_{BD}=\frac{B_{D1}+B_{D2}}4+\frac{\max(B_{D1},B_{D2})}2,\qquad
L_{PG}=(J_{BD}-b_{s,\rm past})\sum_{q\in Q}\log p_\theta(a_q\mid h_q).
\]

主指標は実physical bitsと元GTに対する復号D1/D2から得るstrict Akima BD（単位%）。PCHIPも同じ9点で確認する。1曲線＝1 Episode＝9 Training Steps＝最大1 Optimizer更新。同じ重みで9点を収集し、その後のみ更新する。baselineは初期greedy9点、その後フレーム別の過去曲線EMA（0.9/0.1）。初期/Validationは訓練RNGを保存・復元。現在の行動や古いlog確率へ依存するbaselineを持ち込まない。

補助は基本KL0.10、追加KL0.02、観測pool KL0.01、Scorerの全曲線反実仮想BD教師Huber0.15。Rankingは有効項に含めていない。Scorerは非微分な採否をPGで微分したと称さず、D1/D2の反実仮想利得を回帰する。有限測定候補に制限された教師で、全行動空間の最良を保証しない。

Whereの探索は固定pool上のPlackett–Luce順位。実行器が**棄却も含めて試行したprefix**の確率を記録し、他操作・Amount・候補poolを固定した条件付き分布として扱う。元 `_joint_policy_log_prob` を無条件に最終報酬へ掛けていない。

|Stage|対象|学習可能要素数|
|---|---|---:|
|1|基本Root/Prune/Fine/Top/Local Actor/Selector＋追加Actor/Scorer|17,598|
|2|上記＋Where578|18,176|
|3|上記＋Adapter2,344|20,520|
|4|上記＋fuse_mlp57,920|78,440|

最大構成は704,910要素（固定42の625,792、編集18,270、現在Where584、Adapter2,344、融合57,920）。Root未使用672、Whereコピーの固定6を学習数へ含めない。外部Codecと学習用参照コピーは別計上。最大11.13%であり、全観測Encoderの共同学習ではない。Optimizerはfirst/second/observerのAdamW、weight decay0、モジュールclip1。Where Optimizerには固定6要素も登録されるが、その勾配/更新はなく、学習要素数へ水増ししない。

### 実更新の証拠

`report42_continuous2_fusion_v2` の実点群2更新：

|モジュール|主BD-PG非ゼロ要素（1/2更新）|実更新要素（1/2更新）|
|---|---:|---:|
|Where|322 / 322|322 / 322|
|Adapter|1,416 / 1,448|1,411 / 1,442|
|fusion|17,414 / 18,056|13,831 / 15,000|

登録された全78,440が毎回有効更新されるという証明ではない。基本6群と追加Actorにも主BD-PGがあり、Scorerには教師勾配がある。詳細は各 `curve_*.json` の `primary_pg_audit/gradient_audit/updates`。A/B/Cの最終Checkpoint差分・時間は `performance_and_weights.json`。Forward訪問・グラフ上の勾配present・非ゼロ・実更新・推論判断への影響を同一視しない。

## 4. 初期回帰と過去D2値の出所

hybrid：AE=0、SR=2、従来と同じ9幅、元GT/法線/physical main+side。従来固定・BD fixed・BD where更新0を同一プロセス/同一環境でForward比較し、pool順序、試行順序、候補順序、Prune集合、Plan、N0/N1、stream SHA、復号SHA、PSNRを照合。CPUとの横断比較ではない。

|対象|三方式共通 Akima D1 / D2 %|PCHIP D1 / D2 %|
|---|---:|---:|
|loot 1102|−3.489198 / −3.440811|−3.557525 / −3.443929|
|david 0054|−4.546397 / −4.611039|−4.506789 / −4.549280|

初回18条件試験後、集約helperの`equal`にpool以外の比較を連結できていない代入ミスを発見。**保存済み全項目を個別に再照合して全一致**を確認（`hybrid18_checked_aggregation.json`）。helperを修正し、検証付きpreviewを用いる最終18条件回帰も別出力 `report42_hybrid18_current` へ実施し、18/18の全比較が一致した。旧集約値だけを証拠としない。

### −3.4672 / −4.3397 は今回のlootとの退化比較ではない

出所は Report36§12.4 と、旧half Run `/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b/validation/006000/development/`。

- Checkpoint：`episode_0060.pth`、6000更新、seed247、halfで基本固定・追加学習。
- Checkpoint SHA256：`aa6e1b987728f820419ac90ea85a32da6dc2e35c283e9946bee423f375723bde`。
- 引用値は**基本編集のみAnchor、開発8iの4フレームの算術平均**。
- 旧36点を同じAkima/PCHIPコードで再集計し、D1 **−3.467181879%**、D2 **−4.339661779%**を再現。
- 現BD初期と旧half6000の基本編集state_dictは一致。現初期Forwardの全36条件も、旧Anchorのbits、N0/N1、D1/D2コストに一致。
- 同じ旧half6000の追加込み開発平均は −3.538303 / −4.413967%。ただし固定Validationは旧Route10より悪く、全条件で最良のモデルとは言わない。

今回のlootは**訓練loot1102単独・追加込み**。フレーム、構成、平均対象が異なる。数値の直接差を性能低下とは解釈しない。証跡 `d2_provenance.json` は原CSV/点別JSON/Checkpointまで追跡する。旧36点の新規再符号化・全stream再照合をしたとは主張せず、保存済み物理RDと現Forwardログによる照合である。

## 5. 学習結果と停滞の分析

A：単点J対照、B：固定観測BD、C：Where BD。いずれも初期ORIGINAL、seed247、loot1102、8曲線、9幅、Actual上限400。Aは**同じ9点収集・1曲線1更新**で点別J×点別log確率を平均する対照で、旧runnerの72逐次更新とは違う。全方式の探索なし初期開発loot1152は −3.291257 / −3.392328%。

|方式|開発loot・8更新後 D1 / D2 %|初期からの評価|
|---|---:|---|
|A 点J|−3.291257 / −3.392328|不変|
|B 固定観測BD|−3.291257 / −3.392328|不変|
|C Where BD|−3.292082 / −3.393258|−0.000825 / −0.000930pp|

Cの4更新時は −3.286911 / −3.391687%で悪化していた。8更新までの単調な学習改善ではない。8更新・1seedから長期収束の不可能性を断定もしない。Cの訓練lootを8更新後にgreedy評価しても初期BDと同値。探索中に良い値が出たことをgreedyの改善としない。

### 開発4フレーム・探索なし全9点

|フレーム|初期 D1 / D2 %|C8 D1 / D2 %|判定|
|---|---:|---:|---|
|longdress1301|−3.622381 / −3.891372|−3.621011 / −3.890195|両軸悪化|
|loot1152|−3.291257 / −3.392328|−3.292082 / −3.393258|両軸微小改善|
|redandblack1602|−3.526115 / −5.541641|同値|不変|
|soldier0687|−3.705296 / −4.802387|−3.705181 / −4.802322|両軸悪化|
|平均|**−3.536262 / −4.406932**|**−3.536097 / −4.406854**|両軸悪化|

統合BD目的は −3.753929705→−3.753786354%。**全4フレームの採用判定ではC8を拒否し、正式候補はinitialを保持する。** C Runの `best.pth` はpilotのloot一つで選定されたものであり、開発4フレームの正式bestへ読み替えない。初期全4平均は旧Route10の保存済み開発基準を同条件で再現した。`full_development.json`、各出力の9点bits/PSNR/共通区間/PCHIPを参照。

全4フレームの未評価分も保存ソースで追加評価した。A（単点J）とB（観測固定BD）の8曲線後は、いずれもD1 −3.536262357%、D2 −4.406931750%、J_BD −3.753929705%で初期と不変。Cの悪化をA/B未評価のまま比較したものではない（`full_development_AB.json`）。追加は欠けていた3フレーム×A/Bのみで、初期と既済みlootを再評価していない。

### 実編集との関係

Cの開発lootではq1/q1.25の2点でPrune集合、N1、stream、復号点群が変わった。bitsは同じ。q1のPSNRは微小悪化、q1.25は改善した。したがって単なる重み変化やGPU数値ノイズだけの報告ではないが、4フレームへの汎化は成立していない（`C_dev_learning_differences.json`）。全36点ではPlan変化は5点、物理出力変化は4点。longdress q1はPSNR約+0.0002dBでも+8bitsでBDが悪化、soldier q1はbits同じでPSNR低下。redandblack q2はPlanだけ変わり、Codec入力が等価でstream/復号/BDは不変だった。Planの変化そのものを圧縮改善としない（`full_development_point_deltas.json`）。

loot q1.75の固定pool16,684/試行prefix560では、8更新のlogit差std約5.54e−5、Spearman約0.999999964、採用境界gap1.50e−5→1.77e−5、Prune集合差0。Where7特徴は当該入力では2次元の変動しかなく、局所的には順位がほぼ保たれている。**LR1e−5で確率は変わるが、整数Planが毎回変わるわけではない。** 1e−6→1e−5にしても全4改善は得ておらず、1e−4へ根拠なく増やしていない。

既存候補の反実仮想BD診断（新規Actual0）では、元Native基準曲線がそのままKeepとなるケースも正確に補い、Cの48全ケースで平均regret0.004557pp、最大0.037890pp、二軸での誤採択9/見逃し11。Scorerも完全な事後最良ではない。最初の44ケースの限定集計も保存し、診断の補完に未測定の予測値は使わず、主RD曲線から点を落としていない。これは有限の候補・他8点を固定した事後診断で、理論的限界やNetwork単独性能ではない（`counterfactual_audit_complete.json`、旧限定版`counterfactual_audit_checked.json`）。

観測探索により別の点の品質悪化が曲線全体の報酬へ入り、全prefixへ同じAdvantageが掛かる。Cの探索曲線2は約−2.22/−1.95%まで悪化した。BDを主目的にしただけで分散・信用割当・探索とgreedy目的の差が消えるわけではない。追加提案はepsilon>0なら毎eligible幅で標本化する現設計であり、epsilon floorだけで全提案がgreedyへ近づくとは説明しない。

追加編集が有効な48訓練条件に限る操作採択は、A：Keep25/Merge11/Restore12、B：22/13/13、C：23/15/10。各方式96候補を生成し、Keepだけへ崩壊した結果ではない。ただし、これは探索下の操作統計で学習効果の証明ではない。ログの両軸改善候補数33/34/41は単点Jの診断であり、BD両軸改善候補数とは区別する（`action_statistics.json`）。両軸改善候補数は変化した基本Planを基準とするため、Cの41件をBの34件より絶対的に優れた候補生成と判断しない。

### Adapter/fusionの寄与を分離する診断

同じfusion2更新Checkpointを用い、訓練lootの実際のhybrid Native context・元入力bytesを再利用して、推論Stage2（学習済みWhereのみ）、Stage3（＋Adapter）、Stage4（＋fusion）を比較した。保存重みを置換せず、既存の段階切替で枝を有効/無効にした読み取り専用診断で、新規Actualは0。**9/9条件でPrune集合は同じ**、Whereのみとの差の最大logit変化は約2.38e−7だった。したがって、特徴層の主BD勾配と実更新は成立しても、2更新で編集判断を改善した証拠はない（`feature_causality.json`）。これはCPU上の観測Forwardに正規hybridのcontextを渡した層診断であり、CPU CodecのBDをhybrid結果に混ぜた試験ではない。

fusionまで有効な2更新モデルのgreedy訓練lootは−3.492595/−3.445462%、開発lootは−3.292082/−3.393258%だった。ただし、同モデルの特徴枝無効化でPruneが不変だった以上、この差をAdapter/fusionの効果へ帰属できない。全開発4での有効性も確立していない。

## 6. 段階、選定、保存・再開

Stage1は全基本6群/追加Actor/Scorerの実学習、開発両軸安全性、Plan停滞を2評価で確認し、8曲線以上ならWhereへ進める。実点群auto10では2/4/6/8の開発値は不変で、8でStage2、9/10でWhereも更新。10の開発は初期同値で、**Stage3には進まなかった**。

Stage2→3、3→4は最低期間だけで進めず、初期・段階入口に対する両軸非劣化、J_BD改善、Prune変化、現在段階の主PG勾配/実更新を**別の累積曲線位置の連続2回の開発Validation**で要求。同じ評価位置の再呼び出しは加算しない。悪化/無効評価は確認回数をリセットする。この最終ゲートの状態もCheckpointへ保存する。単発の微小改善では解凍しない。

bestはlossや探索曲線でなく、探索なし開発4平均のD1/D2両軸非劣化＋統合BD改善。各フレームも別保存するが、平均条件が全フレーム個別改善を保証するとはしない。独立Test・固定評価を選定/gate/調整へ使わない。

initial/latest/best/stageN_bestを分離。段階入口にもstageN_bestを保存する。初期化直後の0曲線境界にlatestを保存し、初期化中断時はinitialへの明示fallbackで再開可能にした。既存baselineを0曲線再開時に重複追加しない。完了境界以外のpartial曲線は再生成し、旧log確率を再利用しない。Optimizer全モーメント、専用/共通/Python/NumPy/Torch/CUDA RNG、EMA、履歴、ゲートを復元。source/config不一致は拒否する。

旧Report42中間revisionでは、実点群fusion2曲線の連続対1＋再開1が、重み/Optimizer/全RNG/EMA/BD/Planで一致。最終revisionでは初期化0境界および1境界を含む再検証を独立出力で実施。結果は `latest_resume_equality.json` の全13項目一致。0曲線再開でもinitial CheckpointのSHAを維持した。各revisionは `sources.json/source_snapshot` と `revision_ledger.json` に分離し、旧Checkpointのguardを解除して新ソースへ読み込んでいない。

## 7. 高速化、メモリ、時間予算

|測定|平均 / 中央値 / p95 秒・曲線|条件|
|---|---:|---|
|A 点J 8曲線|70.114 / 70.325 / 73.333|新規Actual計106、観測固定|
|B 固定BD 8曲線|69.598 / 70.475 / 72.538|新規Actual計103、観測固定|
|C Where BD 8曲線|120.843 / 121.067 / 131.710|新規Actual計136、観測は毎回再計算|
|固定BD・preview未再利用2曲線|33.720 / 33.720 / 34.588|physical warm/new Actual0|
|同一2曲線・preview検証再利用|16.517 / 16.517 / 17.036|同上、全更新まで一致|

後2行のp95は2サンプルの記述値であり、長期的なp95保証ではない。候補preview再利用のない旧cacheをcontent未照合で流用していない。cache契約には入力、Planを表すCodec署名、q、N0/N1・原点、backend/モデル、特徴・ordered配列hashを含める。learned logits/Planをcacheしない。重みが変わっても同一の完全なCodec入力になれば物理結果を再利用すること自体は正当であり、学習特徴・確率の固定化とは区別する。

Cでは観測を含む基本段が平均7.805秒/点（うち観測総時間5.299秒）、追加特徴1.872秒、候補Actual測定/検索3.501秒。タイマーは包含関係があり、単純和を全工程比率にしない。固定prefix再利用は有効だが、観測の全判断/整数実現処理を消した設計ではない。

GPU deviceを5秒周期で実測した最大値：A6,534MiB/B6,462MiB/C7,332MiB。sampling最大で、torchの真peakではない。主プロセスpeak RSSはA6,613MiB/B6,572MiB/C7,020MiB。9点の方策グラフはCPUに保持し、GPUはhybrid Codec/SR worker。fusion2曲線の主RSS最大約6,673MiB。CPU診断の速度をhybrid高速化率へ混ぜていない。GPU lock待機は別に記録し、曲線時間から除く。device利用率の5秒標本平均はA2.33/B1.72/C1.37%だが、待機を含む装置全体の粗い標本で、工程別GPU利用率やCPU使用率の計測とは称さない。

時間見積もりの機械計算は `time_estimates.json`。

|曲線数|Training Steps|学習のみ h|開発4・8曲線ごとを加算 h|余裕50%＋初期化20分 h|
|---:|---:|---:|---:|---:|
|32|288|1.07|1.85|3.11|
|64|576|2.15|3.70|5.89|
|128|1152|4.30|7.41|11.44|
|256|2304|8.59|14.81|22.55|
|512|4608|17.19|29.63|44.77|

固定warm16.5秒を観測学習の正式所要時間とはしない。Where実測約121秒/更新、開発4フレームValidationは別途測定し、8曲線ごとのValidationを加算した予算を用いる。cold/new Actual、別系列、GPU待機によって増えるため確約値ではない。

## 8. ログ、教授の指摘、残存課題

`curves.csv/history.json/curve_*.json` と `validation.csv/validation_history.json` を分離。Training Step=9×完了曲線、curve、Optimizer更新数を併記。最重要図 `validation_bd.png / validation_objective.png`、探索BDと最適化lossは別図。Agg/Pillow検証後atomic replace。段階境界は次段階1曲線目の終了位置ではなく、直前の実完了Stepに描く。途中値や無効BDを0で補完しない。点別legacy collectorのpg/loss/backward_seconds等を、実際のcurve最適化損失/Backward時間として使わない。

全97件の原文・分類を `02_issue_plan.csv` に継承し、Report42のコード/証跡/未完了を個別に追記。元分類はD50/E20/F8/G17/H2。論文、書誌、AI申告、類似度検査、権利問題をNetwork更新だけで解決済みにしていない。祖先42の全事前学習データは未復元で、開発や未登録名の入力を独立未知系列Testと称さない。

未登録PLY入口の実点群試験は完了。入力は既知の訓練lootを別名へコピーしたもので、ファイル名未登録への入口検証であり未知形状汎化ではない。教師PSNR・教師Planを使わず、整数編集PLYと実符号化/復号結果を新規出力へ保存。研究室の登録metadata/外部資産の初期ロード依存、絶対パス、第三者配布/ライセンス整備は残る。

### 次に進む条件

1. 既存最良は保持。C8/pilot bestを正式モデルへ昇格しない。
2. 承認後、まず32曲線までの上限付き追加検証。train3フレーム、開発4、horizonを先に固定し、best基準を事後変更しない。
3. D1/D2開発平均の両軸非劣化と統合BD改善が複数回再現されるまで長期延長しない。予測損失・探索の減少を採用理由にしない。
4. Adapter/fusionは接続・主BD更新の成立だけで採用せず、特徴枝無効化診断と実BDの寄与を確認する。
5. 全体を再初期化したり、正式評価データを見て過剰なLR探索を行わない。−5%への到達は現段階で未証明。Where段階で全4の安全性・改善が満たせなければ、表現能力を拡張するAdapterへ進めない設計上の停止点も残る。今回の指定通りゲートを弱めず、この制約を隠さない。

## 9. 実行コマンドと承認境界

**現時点で推奨できる正式長期訓練コマンドはない（NO-GO）。** 実装済みCLIによる、承認後の上限付き検証→再開→best評価の候補コマンドはREADMEに示した。128/256等への延長は性能条件確認とユーザー承認後に限定する。CLIの実装/構文確認と、当該長期設定のend-to-end実行を混同しない。今回、長期訓練を勝手に開始していない。

初期値の推奨は旧Route10正式最良 `route10_000016.pth`（`joint_run.ORIGINAL`）。これは新経路が自動で継承する。Where1e−5、Adapter1e−6、fusion1e−7、基本1e−5、追加1e−4、clip1は短期検証済み出発値で、最適値とは断定しない。

## 10. 最終検証と保護の確定

- `final_tests.log`：現版54試験合格。旧joint/shared/count metadataの回帰を含む。
- `report42_hybrid18_current/summary.json`：修正済み集約で18/18全一致。Codec previewの最終実装を使用。
- `latest_resume_equality.json`：最終ソースと一致するcurrent_cont2/current_split2で、0→1→2再開と連続2が全13項目一致。
- `fusion_preview_equivalence.json`：旧fusion2と新cache実装でモデル/観測/Optimizer/全主RNG/EMA/BD/生勾配/更新/Planが全一致。時間だけでなく学習計算も保存。
- `preview_pair.json`：観測固定の同条件warmペアで約51%短縮。sourceの描画・保存のみの小差は`revision_ledger.json`に記録。
- `plot_rebuild_check.json`：実ログを新規出力へ再描画し6PNGがdecode可能。Training Step9～90、段階境界72、Validation0/18/36/54/72/90。
- `protection_final.json`：旧joint12ソース、保護対象13Checkpoint、ユーザーのrun.py/planning_input.pyは全一致。追跡済みGit差分も作業前と同一。既存Runを停止・上書き・削除・Pushしていない。
- `revision_ledger.json`：各試験の保存ソースSHA/最終ソースとの差を明示。18条件helper実行中の最後のbd_run修正は初期化保存・0境界再開で、helperが呼ぶ行動/Codec数値処理は不変。この修正自体は現版の実点群再開試験で別途確認した。異なるrevisionを同一のソース全文とは表示しない。
- `02_issue_plan.csv`：全97件を保持。教授指摘の論文改稿/第三者再現/権利/追加実験は未完了のまま。

再現bundleは本作業専用の新規ディレクトリに置き、生成cacheを`.gitignore`で公開対象から除外した。サーバ上の既存データを削除する整理はしていない。

正式長期の**NO-GO**は実装の起動失敗ではなく、**同条件の探索なし開発4で学習改善・両軸非劣化の採用条件を満たしていないため**。承認後に限定的な追加研究を行う場合も、まず完了32曲線を上限とし、初期モデルを比較に残す。主な未解決事項は曲線単位PGの分散・信用割当、固定pool/低次元Where表現、ScorerのBD教師とgreedy選択、特徴層の実効的寄与。単に学習率や更新数を増やせば解消すると結論しない。
