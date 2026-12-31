# Report42 実装仕様（実測の結論はReport42.md）

## 主目的と勾配

9条件の物理符号量と編集前GTに対する復号品質から、各軸のstrict Akima BD-rate（単位：%）を計算する。

\[
J_{BD}=\frac{B_1+B_2}{4}+\frac{\max(B_1,B_2)}{2},\qquad
L_{PG}=(J_{BD}-b_{\mathrm{past},s})\sum_{q\in Q}\log\pi_\theta(a_q\mid h_q).
\]

同じ重みで9条件を最後まで収集してから1更新する。現在の曲線を構成する実際の標本行動のlog確率だけを使用する。baselineはフレーム別に初期greedy曲線→過去曲線のEMA（0.9/0.1）。初期greedyの計測で訓練RNGを進めない。古い曲線の点やlog確率を混ぜない。これは確率的な編集方策の期待BDに対する尤度比推定であり、Akimaや整数Voxel演算の通常の逆伝播でも、決定的argmaxの微分でもない。greedy性能は別の開発Validationで判断する。

BDが無効な場合は全9点を保存し、既定ではOptimizer更新前に停止する。明示的penaltyモードは制約違反の別コスト100を使用し、BDをNoneのまま記録する。無効値をBD=100%へ置き換える表示はしない。初期基準曲線が無効なら学習自体を開始しない。strictの規約は既存 `route8.rd.curves / route10.evaluation.pair` を維持する。PCHIPも全9点で確認する。共通品質範囲を恣意的に選び直さない。

補助は基本KL 0.10、追加Actor KL 0.02、観測pool KL 0.01、Scorer Huber 0.15。Scorer教師は、他の8点をそのままに1点をKeep/候補へ置換した全曲線BD利得。教師が定義できない反実仮想は回帰教師を供給しないが、主報酬の無効曲線を除外して学習成功とはしない。Rankingは本経路の有効損失ではない。Scorer採否は非微分なargmax/閾値であり、Scorerの更新は教師回帰による。

`--objective point-j` は、同じ9点収集・更新周期で \(9^{-1}\sum_q (J_q-b_{q,\mathrm{past}})\log\pi(a_q)\) を使う対照。旧runnerをそのまま72回逐次更新する実験とは異なる。補助教師・候補生成を共通にした目的関数の比較である。

## 観測の条件付きPrune方策

元42.pthは固定の文脈・候補pool・Amount・Add/Adjustを生成する。Pruneの順位にだけ、継承したActor/Proposal MLPと学習特徴の残差を適用する。他操作の出力を元モデルへ上書きしない。実行時の競合によって適用集合が変化することは、固定出力の保持とは別である。

\[
 z_\theta(c)=z_0(c)+g_\theta(\widetilde x_c)-g_0(x_c),\qquad
 g_\theta(x)=a_\theta(x)+2\operatorname{softsign}\left(\frac{b_\theta(x)-\overline{b_\theta}}2\right).
\]

初期には \(\widetilde x=x\)、継承重みも同じなので、`base + (current - reference)` によって微小logitも厳密に一致する。探索時は同じlegal pool上のGumbel順位（Plackett–Luce）を使う。確率は、実行器が試行したprefixの全項を記録する。棄却された試行も含み、未使用suffixは周辺化する。prefix IDと実行器のIDが異なれば停止する。枝選択Bernoulliはパラメータに依存せず、探索なしでは旧greedyアルゴリズムを使う。観測には独立Generatorを設け、基本・追加の乱数列を観測poolの大きさによってずらさない。

Adapter/fusionは固定prefix384chを再利用し、現在のsuffixを毎回再計算する。固定のPrune source mapで選択した入力へ、現在/固定Adapter特徴の差を元と同じgateで加える。固定Prune位置headの有界出力差を元の候補raw scoreへ反映し、**元と同じpool正規化・標準化の差分**をWhereの第0特徴へ加える。第1～6特徴、候補pool、Amountは固定する。初版のraw差分を標準化済み特徴へ直接足す接続は修正した。

現在の融合層やAdapterの出力を固定cacheから読まない。固定prefixのparameter/buffer versionと入力bytes/shape/dtypeをkeyにし、fuse_mlpをkeyから除いてsuffixを再計算する。BNのrunning統計はevalで固定する。学習可能なaffineパラメータには勾配を許す。原Encoderと現在suffixを二重に625,792として計上しない。

## パラメータと段階

|段階|学習する観測部分|編集＋観測の学習可能数|
|---|---|---:|
|1|なし|17,598|
|2|Where MLP 578|18,176|
|3|Where＋Adapter 2,344|20,520|
|4|Where＋Adapter＋融合57,920|78,440|

編集管理対象18,270のうちRoot未使用672を除く。固定42の625,792は別に保持し、現在Where584（うち固定・未使用コピー6）、Adapter2,344、fusion57,920を追加する最大構成は704,910パラメータ。最大学習可能割合は11.13%。外部SparsePCGCと、学習時のみの方策参照コピーは別扱い。全78440要素が毎曲線非ゼロ更新になるとは主張しない。

`auto`では段階入口と初期の両方に対するD1/D2非劣化、統合BD改善、最低2曲線、編集変化、実学習の累積証拠を要求する。Stage1は基本6群・追加Actor・Scorer、Stage2はWhere、Stage3はAdapterの証拠を個別に確認する。Scorerだけは主PGではなく教師損失の非ゼロ勾配を確認する。別モジュールの勾配だけで観測の解凍を許さない。Stage1では最終Plan、Stage2以降ではPrune集合の変化を要求する。移行時もOptimizerを作り直さず、既存モーメント・学習率を保持する。条件未達なら留まる。Stage4まで必ず到達すると約束するスケジュールではない。

## 選定と再開

開発用4フレームの登録IDだけを自動Validationへ許可し、訓練ID・独立Testは拒否する。短期A/B/Cでは共通の開発loot 1152だけを使った診断と、正式な開発全体を区別する。複数フレーム時の統合目的はフレーム別J_BDの平均。両軸非劣化は開発平均に対する条件であり、全フレーム個別の改善保証ではない。各フレームの結果を別保存する。

initial/latest/best/stageN_bestを分ける。bestは初期モデルを初期値とし、greedy開発の両軸非劣化＋統合BD改善の場合だけ更新する。探索曲線を選定に使わない。Validationは全NN重み・bufferの不変、モード、Python/NumPy/Torch/CUDA・専用RNGの復元を確認する。保存は曲線境界でatomic replace。未完曲線は再開時に最初から生成する。

ソースsnapshot、初期モデルhash、Native契約を保存し、ソース変更時のresumeを拒否する。A試験中の監査ログ修正後もAの生ログを保存した。旧revisionの評価は、保存コードを新規bundleへ検証コピーしてそのまま実行する。guardの無効化や旧checkpointの上書きはしない。修正差分は `A_vs_current_source.patch` 等へ記録する。

## 計測と表示の注意

1 curveを1 Episodeとして曲線平均を、実Training Step=9×完了曲線数の位置へ描く。環境評価数とOptimizer更新数を混同しない。主PGと補助込みの勾配、登録・非ゼロ・実更新を分離する。ScorerにBD-PGが直接流れないことも明記する。固定観測cache hit時に直前の別入力のpool traceを報告する不備を修正し、その場合は未計測Noneと記録する。

主方策の9条件分のグラフはCPUに保持する。hybridはCodec/SR workerのGPU実行を意味し、方策NetworkのGPU学習とは異なる。GPUメモリのnvidia-smi定期標本値をtorchの真のpeak allocationと呼ばない。速度比較ではworker初期化・GPU lock待機を曲線時間と分ける。キャッシュ条件の違うCPU旧実験との削減率は計算しない。

## Stage1の安全な停滞解除（Report42追加）

固定観測のA/Bを8曲線比較すると全編集群に更新があってもgreedy Planは不変で、Whereを含むCでは実編集と開発BDに小さな変化があった。この診断を根拠として、Stage1に限り、8曲線以上、対象全編集群の有効勾配・実更新、連続した2回の開発ValidationでD1/D2およびJ_BDが初期・入口に非劣化、greedy PlanとJ_BDが停滞、という条件でWhereへ進める。単なる時間経過による解凍ではない。停滞を改善と表示せずbestも更新しない。Stage2→3、3→4には従来の改善・Prune変化・当該モジュールの実効学習条件を維持する。未達ならその段階に留まる。

## 不変なCodecプレビューの再利用

`bd_preview.ContractPreview` はbackend/Codec契約、Python/Torch/NumPy/SciPy、依存ソースhash、元点群hash、量子化幅、Anchor全座標hash、N0/N1・原点、候補Codec署名、特徴JSONとordered X2のhashを照合して既存プレビューを読む。検証receiptのない旧cacheを外部再利用しない。現在のActor/Scorer/Where/Adapter/fusionの出力は毎回計算し、プレビューJSONに含めない。元点群KDTree・axis orderの再利用と、固定観測の再利用は別のcacheである。性能差はReport42の同条件ペア試験を参照すること。

## 保存ソースでの旧Run評価

ソースhash不一致時にguardを無効化しない。Report42の旧revision評価は `reports/report42_route12_bd/export_saved.py` で検証済みsnapshotを新規ディレクトリへ復元し、`runtime_entry_template.txt` の記録付きasset-root Adapterで実施した。継承Selectorのreceiptがモデルの内容に加え元の絶対パスも署名しているためで、元モデルや署名ファイルは変更していない。これは研究室パス依存の対処であり、第三者環境への完全な可搬性を証明しない。

## 点別ログの注意

`curve_*.json` のpointsに残る `policy_first/policy_second/pg/loss/backward_seconds/optimizer_seconds` 等は継承collectorの診断値で、実際に更新した総損失やBackward時間ではない。本経路が最適化する値はsummaryの `pg_loss/aux_loss/scorer_loss/optimization_loss` と `primary_pg_audit/gradient_audit`。`update_seconds` は9点収集から更新までを含むtransaction時間で、Optimizer単体時間ではない。

## 最終ゲート・再開の追補

Adapter/fusionへの移行には、同じ位置の再評価ではなく別の更新位置で連続2回の安全な開発改善を要求する。悪化・無効評価で確認回数をリセットし、確認数と位置を保存する。初期化直後の0曲線にもlatestを作り、0曲線再開でbaseline/初期Validationを重複追加しない。初期化中の中断ではinitialから再開する。最終revisionの実点群連続2対0→1→2再開は全重み・Optimizer・RNG・EMA・BD・Planで一致した。initialも再開によって書き換えない。

特徴枝の同Checkpoint上の読み取り専用診断では、Whereのみ/Adapter追加/fusion追加で訓練loot全9点のPrune集合は同一、logit差は最大約2.38e−7。特徴層の2更新での性能寄与は未証明であり、実更新数だけで次段階の成功を主張しない。
