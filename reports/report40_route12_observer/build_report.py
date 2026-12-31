from pathlib import Path
import json,csv,hashlib
O=Path(__file__).parent;layers=json.loads((O/'layers.json').read_text());trials=json.loads((O/'graph_trials.json').read_text());where=json.loads((O/'graph_where_trial.json').read_text())[0];latest=json.loads((O/'latest_training.json').read_text())
rows=[]
for r in layers:
 name=r['name'];prefix=name.split('.')[0]
 role={'encoder':'点座標/特徴から局所Attention・大域特徴を融合、64ch出力','point_transformer_feature_adapter':'64→32→8ch、幾何特徴の決定入力への融合','actuator':'56chの構造/幾何/方策入力と7次元候補特徴から原子Planの量・順位・配置を決定','structure_analyzer':'占有/構造特徴、学習重みなし','cost_attributor':'コスト帰属（当該経路の今回Forward未訪問）','cause_aggregator':'原因集約（同）','policy_module':'旧方策（同）','single_plan_student':'訓練時shadow補助、実行Plan生成と区別'}.get(prefix,'別モード用Network。今回の経路での訪問は別列')
 rows.append(dict(**r,role=role,greedy_shapes=trials[0]['calls'].get(name),sample_shapes=where['calls'].get(name),score_grad_nonzero=where['leaf_gradients'].get(name+'.weight',{}).get('nonzero'),note='未訪問は全入力で不要という証明ではない。recurse=Falseで重複計上なし'))
with (O/'all_layers.csv').open('w') as f:
 fields=list(rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
# Existing code hash manifest verifies no production changes in this analysis.
old=json.loads(Path('reports/report38_route12/final_source_hashes.json').read_text());checks={k:hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in old.items()};(O/'source_protection.json').write_text(json.dumps(checks,indent=2));assert all(checks.values())
text=rf'''# Report40：観測Networkを含む段階的共同学習の実現可能性

2026-12-29。結論：**観測固定がBD-rate停滞の原因だとは未証明。推奨はC（判断側の小規模適応→特徴融合末尾の条件付き解凍）で、全625,792要素の一括解凍は採用しない。** 独立CPUグラフ診断まで実施。新規Actual・GPU・Optimizer更新・長期訓練は未実施。正式採用はNO-GO、以下の診断を通過した実装だけを別Runで試す。

## 1. 資料・保護・更新状況

Report35/35-1は`reports/thesis_audit_20261228/`とphase2、Report36はphase3、Report37/38は各reportディレクトリを参照した。提供68ページ論文/教授18ページチェック報告の原文照合はphase2のreview_pages.txt、thesis_pages.txt、02_issue_matrix.csvを再利用。原本版・SHAはphase2/pdf_manifest.json。**Report39と明示されたファイルは今回の対象reports内では見つからず**、直近の`report38_route12/training_review_step4680.md`を補完資料とした。架空のReport39を参照したとはしない。

現Runは`/data/maejima/log/independent_experiments/route12_joint_formal`（Report37 revision）。取得時Step **{latest['step']}**、正式開発評価は4000まで。Report38の高速化は稼働Runへ適用していない。既存ソース/Checkpoint/ログ/プロセスは変更していない。新規成果は本ディレクトリのみ。jointの12ファイルはR38最終SHAと全一致（source_protection.json）。

## 2. 観測Networkの構造と実際の役割

厳密な全層は`structure.txt`、`layers.json`、**all_layers.csv（重複なし230個の重み保有モジュール）**へ保存。各層の型・入出力チャネル・重み形状/数、実Forwardの入出力形状、役割を記録した。未訪問層は構造上の次元のみを示し、実Forward次元を捏造しない。

|上位モジュール|parameter|役割・今回の訪問|
|---|---:|---|
|encoder|432096|PointTransformer。座標/初期特徴→局所Attention群→大域集約→fuse_mlp→64ch。greedyで訪問、stochasticは固定特徴cache hit|
|point_transformer_feature_adapter|2344|Conv1d 64→32→8、構造特徴への幾何残差。両Forwardで訪問|
|structure_analyzer|0|構造/占有計算（固定演算）|
|cost_attributor|20168|今回の経路では未訪問|
|cause_aggregator|584|同上|
|policy_module|20935|同上|
|actuator|58495|Add/Prune/Adjustの量・位置・移送/配置・競合解決。58173要素のモジュール訪問を確認|
|network_only_codec_policy|22122|別モード、未訪問|
|network_k_proposal_policy|28606|別モード、未訪問|
|single_plan_student|25489|stochastic訓練のshadowで訪問、今回scoreへの勾配なし|
|algorithmic_proposal_selector|6227|未訪問|
|full_cloud_amount_selector|8718|未訪問|
|合計|625792|buffer4679は別。未訪問≠全入力で未使用の証明|

観測は**単なる特徴抽出器ではなく、原子的な編集Planを生成するモデル**。`models/route6/model.py:forward`→`models/network.py`→`models/modules/voxel_edit_controller.py`が完成Add/Prune/Adjustを出す。`experiments/route12/planning_input.py:79–164`がfull Plan再現を検査した後、`compile_atomic(...,('Prune',))`でPruneだけを使用する。Prune後のCodec観測とcontextをRoot/Fine等が利用し、基本Planが後段Actorの状態/合法候補を変える。最終的には完成Planを一括適用するが内部判断は階層的。

**Forwardされた数と、最終Pruneに因果的に寄与した数は別。** Add/Adjustも先行競合、実行順、試行上限などを通じてPruneを変え得る（controller.py:6885付近、6950以降）。「使うのはPruneだからAdd/Adjustの確率を削除してよい」とは結論しない。

### 由来と固定理由

`models/route6/model.py:DEFAULT_CHECKPOINT`は`/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth`。保護コピー、SHA、入力はinput_manifest.json。厳密ロードは全Tensor一致を検査する。祖先履歴の既知部分はReport36§2/§5とphase3/checkpoint_lineage_metadata.jsonを再利用。

今回追加で42.pth.actor_critic_runtime.pthのmetadataのみ確認（ancestor_runtime_metadata.json）：Actual plan memory、objective/geometry baseline、candidate critic比較、matched pair等のruntimeが存在する。しかし**これだけでは学習データ全フレーム、Optimizer/LR、学習回数、42の選定規則を復元できない**。ファイル名42を42更新と断定しない。625792全てが事前学習で有効に学習されたとも断言できない。別モードの未使用層もstateに含まれる。

固定の理由は既存性能の維持、未解決の原子確率対応、過去の観測ヘッド勾配集中、計算量（Report36§5）。固定が最適という実証ではない。

## 3. 新しい独立診断（Codec評価なし）

R37のloot幅1.75の実入力/Native contextを再利用。`diagnose.py`と`diagnose_where.py`。原形状は訓練使用済みで独立汎化試験ではない。全parameterをrequires_grad=Trueにした場合の**log確率のJacobian疎通だけ**を調べ、架空のRD報酬や人工的な性能改善は与えていない。

|条件|Forward秒|生成Add/Prune/Adjust件数|Route12採用Prune削除数|debug credit|
|---|---:|---|---:|---|
|greedy seed42|{trials[0]['seconds']:.3f}|599/560/344|560|joint（logp0）|
|sample seed247|{trials[1]['seconds']:.3f}|246/3076/210|3076|amount_clean_where|
|sample seed248|{where['seconds']:.3f}|1834/300/311|300|where_sampled|

**同じ重みでも探索でPrune量は大幅に変わる。これを学習成果とは呼ばない。** 実際の候補品質・最終RDを測っていないため、3076削除が560削除より優れるともいえない。

- seed247：adapterに非ゼロ勾配1384要素、actuator5466要素。score勾配normはそれぞれ約5.65e−5/3621.86。
- seed248：adapter1384要素、actuator22319要素。score勾配normは約2.32e−4/149.22。Backward {where['backward_seconds']:.3f}秒、プロセスpeak RSS約{where['peak_rss_kib']/1024**2:.2f}GiB。
- **Encoderはrequires_grad=Trueでもgrad無し**。`models/network.py:1039–1080`のencoder_0grad=True、set_grad_enabled(False)、detachと既存特徴cacheが理由。model.trainの上書きもevalを保持（同:439）。単なるrequires_grad変更では特徴取得は学習されない。
- studentはForwardされても当該scoreに接続せず、cost/cause/policy等もこの実行では勾配なし。全要素をOptimizerへ足すと実効性のない学習割合を表示してしまう。
- 数値は単位scoreの勾配であり、実測RD Advantageを掛けたPG勾配・clip頻度・Optimizer更新とは異なる。**本診断ではOptimizer更新なし、RD/BD改善なし。**

## 4. 観測固定と停滞の因果分析

固定対照対部分解凍の同条件Actual学習比較がないため、固定が直接原因という因果は未確立。既存R38の有限候補Regret0は一部条件のScorer選択余地が小さいことを示すだけで、全候補空間の上限ではない。

追加で既存開発36点の初期と4000を再整理した（validation_point_deltas.csv、validation_series.csv。再符号化/BD再計算なし）。変化は**7/36点**。longdressは幅2で+8bits/D1−.0042dB/D2−.0022dB、幅3で−8bitsだがD1−.0141/D2−.0152dB。soldier幅2.25はbits同じでD1/D2とも−.0042dB。僅かなレート削減を品質低下が打ち消す条件がある。

|開発系列|4000−初期 D1 BD差pt|D2 BD差pt|
|---|---:|---:|
|longdress|+.063556|+.048135|
|loot|+.006078|+.004495|
|redandblack|0|0|
|soldier|+.007496|+.006714|

開発平均は−3.536262/−4.406932→−3.516980/−4.392096%。PCHIPもCSVに併記。ここは8i4フレームの開発評価で、MVUBや独立Testの結論に拡張しない。現在4940の訓練幅は1.75/2.25/3のみ。正式9点との幅分布の差、単点Jと品質区間積分BD-rateの差、探索率切替、更新後の候補/Scorer分布変化は観測固定以外の原因候補。

直近1000Stepのwidth別J/Regret/Keep/RootKLはlatest_training.json。幅1.75のKeep約52.6%、幅3のRegret約.00176。Root KL平均は幅別約.00036–.00069で、全StepでKL制約が支配するという証拠はない。異なる入力を混ぜた平均では学習率やMarginの因果を判定しない。

## 5. 数理的な先決条件

現在debugの`_joint_policy_log_prob`は常に全潜在行動の共同確率ではない。controller:5806はAmount-clean/Whereの50%分岐、:8290–8311はAmountのみかWhereのみを返す。学習モード・探索温度・prefix試行数・棄却候補・競合補正を含めた実際のbehaviorとの照合が必要。生のこの値を新しい最終報酬へ掛けるだけの全体解凍は採らない。

全潜在行動zが正確なpθ(z|X)から生成され、確定実現f(z)からYを得るなら、非微分可能な編集でも

$$\nabla_\theta E[J(Y)]=E[(J(Y)-b(X))\nabla_\theta\log p_\theta(z|X)]$$

が使える。最終に使わない操作も条件/競合へ関与するなら含める。全く独立な不要潜在行動のscoreを含めること自体は直ちにbiasではなく、主に分散を増す。逆に条件付き部分学習なら、他の行動の生成分布と文脈を固定し、**更新パラメータに依存する全確率項**を記録する必要がある。現在のsplit-creditがこの条件を満たすことは未証明。既存joint向けのobserver_every分岐をそのまま復活させない。

推奨の最初の観測適応は**既存固定pool・Amount・他操作の文脈を保ち、PruneのWhereだけを学習**。候補提案MLP2群のみを対象にし、探索温度・native係数・Normal探索の直接制御は当初固定する。解凍する場合はそれらのbehavior確率/KLも追加する。同じ候補ID/順序/合法性/実行器上で順位分布を定義し、試行prefix（棄却も含む）のPlackett–Luce logpを記録。選択後の幾何を完全Planに合成して最終J(Y)を測る。現greedyを更新0で完全再現できないなら進めない。shared actorが全操作共通なので、Prune以外のlogit/文脈は参照出力へ固定して隔離する必要がある（観測のPGだけを切ってもforward分布は固定されない）。

$$L_o=(J(Y)-b_o(X))\log p_o(z_o|X,c_{{fixed}})+\lambda_o KL(p_{{o,0}}||p_o)$$

基本は最終Jとの差、追加はJ(Y)−J(A)の既存信号を維持し、学習前の同一状態baselineを使う。基準J(X)・J(A)・J(Y)は厳密キーで共有。KLは同一入力/候補/温度/文脈上、referenceの同じ条件付き分布を用いる。離散prefixの分布変更で合法集合が変わる場合は共通集合の定義/正規化を記録する。決定論的argmaxに通常の連続KLを当てない。

JはD1/D2 mean/worst軸を維持するがBD-rateの微分ではない。全9点の曲線積分を改善したとは、Actual9点/両補間/共通品質区間で確認して初めて説明する。clipはmodule単位、observer別Optimizerとし、初期はLR1e−6（判断）、adapter3e−7、fuse_mlp1e−7を**pilot候補**とする。KL係数.01/.1は同一予算の小比較で選び、初期を守るため無限に強くしない。係数やLRの妥当性は未検証。

## 6. 案比較と推奨段階

|案|学習範囲|利点|問題/根拠|判断|
|---|---|---|---|---|
|A 固定|編集17598上限|厳密観測cache、初期性能継承|4000のBDは僅かに悪い。観測固定の責任は未確定|保護対照|
|B 出力/判断のみ|観測candidate_actorのMLP289＋proposal289から開始（native/探索の直接6要素は固定）|小変更で実際のWhere分布を変える。固定prefix再利用|共有操作をPrune条件付きに隔離する実装/確率照合が先。RD効果未測定|最初の試験|
|C 段階解凍|B→adapter2344→Encoder融合末尾57920|既存初期を維持し、判断と特徴表現を徐々に適応|各段に非劣化/勾配/候補変化のgate。後半だけに集中させず小headは早期併走|**暫定推奨**|
|D 有効全層|Encoder432096等、最大625792ではない|表現の適応範囲大|未使用層は増やさない。過去の分散、メモリ、cache無効化、再検証大|現期限では保留|

実装後の候補horizon2000（自動採用しない）：0–10%は現在の後段residual/Scorer、10–20%は後段core、20–40%はRoot/Selectorと観測Where578を低LRで併走、40%以降は編集全群＋観測Where。60%以降の**学習状態gate**でadapterを追加し、80%以降に非劣化とEncoder接続を確認できた場合だけfuse_mlpを追加。条件未達なら解凍せず、未訪問を形式的に学習済みにしない。100%までに有効試験期間が不足するなら次段階へ進めない。

|観測追加範囲|観測追加parameter|編集と合計上限|前処理644062内割合|
|---|---:|---:|---:|
|Where MLP2群|578|18176|2.82%|
|＋adapter|2922|20520|3.19%|
|＋fuse_mlp|60842|78440|12.18%|

この表は既存parameterの解凍上限で、直接6要素の探索/native制御は固定する。Prune以外の分布を保つため参照MLPを複製する実装を選ぶ場合は、その固定複製と訓練用参照を別集計する必要があり、実装後の総数は再監査する。割合の大きさを目的にしない。adapterは既存特徴の融合適応で、Encoder自体の特徴取得学習とは区別する。fuse_mlpはencoder内でも末尾だけ。全Encoderのend-to-end再学習と書かない。未使用層まで解凍して割合を上げない。

## 7. 高速化・計算予算

R38の固定観測cache（warm1.805秒、非cache5.274秒、限定1条件）を学習観測へ流用できない。**frozen prefixだけcache**し、trainable head/adapter以降は毎回Forward・Backward。現在のfeaturecacheはcoarse_fused（fuse_mlp後）なので、adapter/Where学習中は重み/入力/Codec/量子化キーを厳密にして再利用可能。fuse_mlp解凍時はこのcacheを使えず、`models/encoder/point_trans.py:172`の融合直前384chをcacheする追加分割が必要。共通固定prefix、mapping、poolだけをmemoし、最終Plan/確率は再計算する。

今回CPU診断の観測Forward6.3–8.8秒、Where scoreBackward約2.0秒、peak約3.71GiBは**観測単体**。基本/追加/Codec/ログを含むStepではなく、cold/warmも揃った速度比較ではない。計画上は観測解凍時の全Stepを10–30秒と仮置きし、32更新約5–16分、2000更新約5.6–16.7時間＋初期/Validation/新規Actualを確保する。これは計測で保証した所要時間ではなく、4–8Step pilotで置き換える見積り。全Encoder Dの所要時間/VRAMは未測定。

Codec worker常駐/同一入力結果のcache/原形状幾何の再利用は維持。CPU測定をhybrid同等としない。GPUは既存Run使用中のため新規利用せず、解凍版GPU高速性・Formal18条件は未確認。

## 8. 必要なコード変更と検証順序

今回は生産コードを編集せず、以下を別オプション/独立Runで実装する計画とする。

1. **確率契約**：`planning_input.Corpus.observation`の独立adapterに、Prune実行prefix・Amount・参照候補ID・全条件/棄却・使用logpを明示したtraceを返す。controllerの全操作split logpを盲目的に転用しない。実行器/合法性/整数処理は共有。
2. **観測optimizer/段階**：joint_run/joint_training相当の独立経路で学習観測を別管理。登録・非ゼロgrad・実更新・module KL/TV/marginを記録。キャッシュとRNG復元、observer versionによるinvalidations、参照初期重みを保存。既存staged_jointのobserver_every拒否は勝手に解除しない。
3. **特徴分割**：network.py:1039のencoder_0gradをsuffix単位に変更するadapterと、point_trans.pyのprefix/suffix分割。既存False/Route10へ影響させない。`set_grad_enabled(not frozen)`はouter no_gradを無条件に上書きしない設計へ。凍結BN統計/Dropoutを既存と一致させる。
4. **更新0回帰**：greedy logits/候補順/Prune/最終Plan/X2/N0N1/主side/bits/復号/D1D2の全18条件。最初にCPU1–2条件で接続、GPU枠でhybrid18条件。ここを学習で取り戻さない。
5. **最小対照**：A vs Bのみ同初期・同seed・同入力/量子化順・同探索・同Actual上限で8→必要なら16–32更新。固定εの対照と探索0推論で分離する。head更新・新規候補の質・oracle/Scorer誤棄却/Regret、同一条件J、保存再開とcold/warm時間を比較。Bが無効ならC/Dへ機械的に進めない。
6. **採否**：開発9点の初期比でD1/D2とも非劣化し、候補の生成または選択が改善した場合のみC次段へ。固定Validationを選定に反復利用しない。追加学習を続ける根拠がなければA/保護Route10へ戻す。独立Testは採用モデル確定後。

短期Actualを実施しなかった理由：返されるscoreが全behaviorの共同確率ではないことが新診断で確認され、現行経路へそのままRDを与えた試験は設計比較として不適切だから。今回は安全なグラフ診断で止め、数理契約を実装してから本比較へ進む。実測改善を得たとは報告しない。

## 9. 教授指摘・論文との関係

全97件の原文台帳はR38/02_issue_plan.csvを再利用し、解凍計画だけで解決へ変更しない。

|指摘/問題|今回分かったこと|未完の証拠/対応|
|---|---|---|
|C3/C4、No1/2/4/57：共同学習/損失|編集両段更新は既存証拠。観測は新traceが必要|実行behavior logp、Optimizer更新、Formal学習前後、式の統一|
|C5/No20/21：基本モデル由来・必要性|42 runtimeは存在、未訪問層を区別|祖先データ/LR/選定履歴。解凍では解決しない|
|No18/21/26：寄与|観測由来Pruneは確定、Add/Adjustとの依存は要分離|A/B・基本のみ/追加のみ・候補品質のActual比較|
|No15/22：時間|固定cacheの適用限界とprefix分割箇所が判明|hybrid cold/warm/新規Actualの同条件比較|
|C7/C8/C12/No19/23/27：独立性|今回入力は訓練loot。開発4系列は8i|未学習系列、祖先履歴、独立Test。パラメータ解凍で解決しない|
|VVN/SOPA/SLNE、新規性|R35-1の原本照合を維持|既存研究の引用、公平比較、AE0でSLNE不使用の正確な説明|
|公開/参考文献/AI/類似度/権利|新設計では解決しない|著者/配布環境の手続き|

**最終判断**：観測判断を学習する実装可能性とscore接続はある。しかし観測固定の因果、部分学習による候補品質/BD-rate改善、全有効層の共同最適化、高速性は未証明。−5%への到達可能性も今回の証拠からは判断できない。優先順位は『Prune条件付きbehaviorの正確化→更新0等価→A/B短期Actual→開発9点→必要な場合だけ特徴融合を解凍』。学習可能割合の数字を増やすための全層解凍は行わない。
'''
(O/'Report40.md').write_text(text)
print('Report40 and all_layers.csv written')
