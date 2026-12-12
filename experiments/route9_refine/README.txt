Route9独立比較経路（旧Route1～9とNativeは変更しない）

起動例（myNetから、出力先は新規ディレクトリを指定）:
 python -B -m experiments.route9_refine.run --root /data/maejima/log/independent_experiments/my_refine --variant paired --root-reward relative_pareto --updates 8 --evaluation-budget 64

variant:
 legacy: 元の共有ActorとREINFORCE。比較対照。
 frozen: 初期Rootを固定し、独立した後続Actorだけを学習。
 split: Root/後続を独立更新。RootはRoot時点のActual RDを学習。
 paired: 同じRootから独立した2本の後続をsampleする条件付き比較。
 candidate: pairedに空間代表集約、全編集親mask、異なる子配置候補を追加。

独立した比較フラグ:
 --reward-mode worst|joint
 --anchor-beta 0.1 --anchor-limit 0.005（0なら無効）
 --branches 1|2 --candidate-mode legacy|aggregate
 --curriculum-mode legacy|success（successは実測後続改善の平均とばらつきを監視）
 --root-reward relative_pareto（初期Rootの訓練時Actualに対する両指標改善）

初期重みは保護済みRoute9 step0（既に事前学習済み）を厳密ロードする。
旧モデルを再学習したことにせず、追加更新数を記録する。
Root/後続は各9,409学習パラメータ。frozenは後続のみ9,409、splitは18,818。
anchorは固定参照であり、教師ラベル・推論時の候補再選択には使わない。

学習目的:
 元の指標 c_m=ln(B/B_GT,m(q_m))、worst報酬=-max(c_D1,c_D2)。
 joint報酬=-0.5*(max(c_D1,c_D2)+(c_D1+c_D2)/2)。
 jointは両指標非悪化の数学的保証ではない。正式Validationで別に採用判定する。

RootはJ_root=E[R_root]を学習する。後続はRootに条件付けた完成品質を学習する。
これは元の共有Actorの完成Plan目的をそのまま不偏推定したものではなく、
Root能力を後続の偶発的失敗から分離する明示的な階層目的である。
2本の後続 i,j の各行動tには、
 0.5 * [R_i - R_j - (R_prefix,i,t - R_root)] * grad log pi(a_i,t|s_i,t)
を用いる。相手軌跡は同じRootに条件付けて独立にsampleされる。
prefixは現在行動より前に確定している。Root学習のbaselineは過去のdataset別EMA。
小離散空間で条件付き推定の不偏性を単体検算する。

relative_paretoのRoot報酬は -max_m(c_m(current)-c_m(initial_Root))。
参照は訓練入力に対する初期Networkの選択で、教師RDOの正解ラベルではない。
各更新で参照RootのActual評価を1回追加課金する。推論では参照評価を行わない。
Rootの判断条件層576パラメータは4入力のRoot Forwardでは未使用。
18,818はrequires_gradで数えた宣言数であり、全要素に非ゼロ勾配が出る意味ではない。

evaluation-budgetはキャッシュヒットを含む測定Plan判断の予算。
2軌跡で共有したRootは1回だけ課金。Stopも判断として計数する。
新規Native符号化回数は別記し、同一Actual関数値のcache再利用と区別する。
GT九点の準備・正式Validationは訓練Plan予算に含まず、時間・回数を別記する。

保存再開:
 同じrootと同じ学習設定を指定し、updates/evaluation-budgetの上限だけ増やす。
 model/optimizer/RNG/baseline/curriculumをcheckpointから復元する。
更新途中で中断されたStepは最後に完了したcheckpointから再sampleする。
評価点ごとに保存し、再開時は同じcheckpoint hashの完了点だけを再利用する。

正式評価:
 同一Validation4フレーム×9点、AE0/SR2、Original GT基準D1/D2、物理bits。
 strict-validなAkima/PCHIPだけを正式値として集計。
 既存初期NetworkよりD1またはD2が悪いモデルは正式採用しない。
 過去の別フレームTeacherの値とは直接優劣を断定しない。

Network単独推論（Teacher探索・MPEG品質再選択なし）:
 python -B -m experiments.route9_refine.inference --checkpoint NEW_CHECKPOINT --input INPUT.ply --voxel-size 2 --peak 1023 --output NEW_OUTPUT
 新入力のPrune/Native観測準備には既存Frameを使用する。
 最終decoder_inputsだけで従来のDecoderが復号でき、追加のPolicyはDecoderに不要。

集計:
 python -B -m experiments.route9_refine.summarize --root EXPERIMENT_SUITE_ROOT
 CSV/Excel・生の学習値とSMA4を縦並び図へ保存。
 SMAは可視化だけで使用し、測定値・採用条件は変更しない。

今回の有限実験は収束や-5%達成を保証しない。
試験モデルの改善と、既存モデルを維持したことを混同しない。

採用可能モデルの独立保存:
 python -B -m experiments.route9_refine.package --root EXPERIMENT_SUITE_ROOT
 重み一致を検査し、Native条件・保存再開状態を含む新規releaseを作成する。
既存checkpointや試験checkpointは上書きしない。

2026-12-09 局所被覆・Amount条件付きWhereの実験:
 python -B -m experiments.route9_refine.run --root NEW_RUN --variant frozen --from-pareto --candidate-mode coverage --branches 2 --decisions 2 --reward-mode joint --updates 16 --evaluation-budget 48

--from-pareto は独立保存済みのPareto 8更新モデルのRoot/Followをそれぞれ初期化し、
同モデルの正式Validationを採用基準にする。optimizerは新規。--variant frozenでRootを固定する。
--candidate-mode amount は同じ候補とFamily→Amount→Whereで局所被覆だけを外した対照。
--candidate-mode coverage は量子化GTのX2セルごとの点数・重心を固定観測として用いる。
一つの編集で変更する全X2を同時に反映し、その周囲のGT重心から近傍占有セルまでの箱距離を比較する。
距離は局所近似であり、Native SR復号のD1/D2の代用にはしない。
12次元の被覆・操作量特徴から零初期化の線形スコアを学習し、後続Actorのスコアに加える。
Family、Amount、Whereの各確率を正規化し、実行した具体候補のlog確率を合計して方策勾配へ渡す。
AmountはX2編集では対象セル数、細部編集では実X0差分数。実編集の予算は両方ともX0で課金する。
入力GTやNative観測で候補を作るが、推論ではCodec/MPEG値による候補採択を行わない。
--coverage-guide はSOPA観測とGT支持に基づく位置代表・Add配置を追加する比較オプション。
--small-count-moves は後続Countに±2%以内の細かな選択肢を用いる。RootのCount選択は変えない。
--greedy-frozen-root は固定Rootの訓練時選択も推論と同じにし、後続の状態分布を揃える。
--follow-reward relative_pareto は実行済みRootに対するD1/D2等品質レート差の悪い方を後続報酬に使う。
--dispersed-prune は同じX2セル数を離した位置から削除する候補を追加する。
--dispersed-scopes 4 16 は分散候補のX2セル数を指定する。既定は4と16。
訓練フレームのみの候補診断は python -B -m experiments.route9_refine.diagnose_coverage --output NEW_DIAGNOSTIC。
診断での候補間Actual比較はPolicy単独推論の結果には含めない。

--stratified-dispersion は後続1判断のfrozen経路で、分散Pruneとその他から各1候補をsampleする比較設定。
各群Gの方策確率P(G)を固定係数として掛け、群内条件付きsample aの実測から
 P(G)*(R(a)-R(root))*grad(log pi(a))
を足し合わせる。既定の独立2軌跡用baselineとは別の推定式である。
Family/Amount/Whereの共同確率と実際にsampleした条件付き確率の双方を保存する。
推論時は通常のFamily→Amount→Whereを用いる。推論に層別のActual比較を追加しない。
