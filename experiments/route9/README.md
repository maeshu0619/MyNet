# Route9：学習型階層提案を用いるActual RD自己探索

推論で `--checkpoint` を省略すると、固定・開発の9点評価で確認したActor64＋採点器64を使います。学習や既存Checkpointを指定する実験は従来の入口を使えます。 [最良モデルの推論と独立検証](../route9_best/README.md)

Route8 stableの良かった重みを出発点とし、固定32セルの候補Poolを、学習可能な疎な位置選択へ置き換えた独立経路です。Route1～8とNative Codecは変更していません。`train.py`への変更はRoute9専用の早期dispatchだけです。

**実装・勾配の検証と、性能目標の達成は別です。** 短期検証ではTeacher超えもD1/D2 BD-rate −5%も確認できていません。初期性能をわざと悪化させたり、表示損失を補正したりしません。探索中の損失は上下します。

## 起動・Step数

```bash
cd /home/maejima/MasterEx/myNet
python train.py --test_route 9
```

既定の保存先はRoute1と同じ日付別の
`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/` です（日本時間）。
`HHMMSS_route9.txt` に端末ログ、`HHMMSS_route9_epi_loss.png` にEpisode平均損失図を公開します。
run全体は同じ場所の `HHMMSS_route9/` に保存し、既存Route1と名前が衝突しないようにします。
`--log-root`（`--log_root`も可）で日付フォルダの親を指定できます。
従来の `--run-root /data/maejima/log/independent_experiments/...` も利用できます。
その場合も日付フォルダからsymlinkでログ・図を参照でき、再開先の実体は移動しません。

既定は **32 Episode × 128 optimizer Step**（最大4096更新、24時間上限）です。`fast`でも1 Stepは完成した1軌跡と1回のoptimizer更新で、最大4判断を含みます。途中の行動時間をStep時間と取り違えないよう、両方を表示・保存します。`--episodes 8 --steps-per-episode 16`は従来どおり最大128更新です。

```bash
python train.py --test_route 9 \
  --run-root /data/maejima/log/independent_experiments/route9_fast_new \
  --episodes 8 --steps-per-episode 16 \
  --native-backend auto
```

`--max-updates`はEpisode設定より優先します。`--validation-every 256`は256更新ごとの正式全9点Validationです。開始時の全4フレームValidationは既定で延期し、最初の検証時に初期checkpointと現在checkpointをともに評価します。初期性能を省略して改善を演出しません。終了時にも検証します。

新しいrun-rootでは`--execution fast`が既定です。旧settingsにexecutionがなければ旧CPU経路のまま再開します。既存runの設定を黙って変更しません。新しい高速経路へ旧重みを移す場合は、新規run-rootに`--checkpoint <旧checkpoint>`を指定します。この場合は**重みだけを継承し、optimizerは新規**です。同じ高速run-rootの再開ではoptimizer・乱数・探索管理・未完了軌跡を復元します。

`--execution streaming`は一行動を表示上のStepとする比較用設定です。optimizer更新時間を短縮したという意味ではなく、今回の10秒目標の判定には用いません。通常は`fast`を使用してください。

```bash
# 既存の高速runを同じ設定で延長する。
python train.py --test_route 9 \
  --run-root /data/maejima/log/independent_experiments/route9_fast_new \
  --max-updates 512 --actual-budget 2048 --hours 24
```

4096更新は収束・教師超えを保証しません。長期化は固定Validationの両指標と後続編集の寄与で判断します。改善しない場合、更新数だけを増やしません。

## 構成

```mermaid
flowchart LR
 GT[入力GT・Voxel Size] --> F[凍結42.pth PruneとNative観測]
 F --> P[共有Editing Policy]
 P --> R[Root Count・開始状態]
 R --> S[現在のX0/X1/X2と構造更新]
 S --> P
 P --> H[Family → 疎な階層位置 → Amount]
 H --> L[合法Add/Prune合成・Count実現]
 L --> C[実Native符号化・SR復号]
 C --> Q[元GT基準MPEG D1/D2・物理bits]
 Q --> G[Actual RD報酬とscore-function勾配]
 G --> P
```

- 学習対象は**単一の共有Actor 9,409パラメータ**です。旧8,833＋零初期化12→48の判断条件層576です。新Critic・大型Encoder・Teacherラベル損失は追加しません。42.pthとNative重みは固定です。
- 入力は構造context 68次元、Count/action 11次元、密度・SR 12次元、局所占有41次元、新しい判断条件12次元です。共有MLPは `(68+11)→48→48→1`（SiLU）で、SR・局所占有・判断条件をそれぞれ48次元へ線形射影して最初の隠れ層に加えます。旧D1/D2 dual層96パラメータは固定のままで、学習パラメータ数に含めません。
- 初期Root Forward・行動確率は、同じTemperature/epsilonで旧stable/v1と厳密一致します。実際の訓練では初期探索幅を広げるので、訓練中の確率まで旧設定と同じとはしません。
- 後続FamilyはStop / Count / X2 Add / X2 Prune / Swap / FineAdd / FinePrune。Swapは合法Add＋Pruneへ展開します。Adjustは使いません。
- 位置は固定hash32セルではなく、全合法X2 leafを疎な階層で扱います。各階層で最大8領域の局所構造・座標・Native特徴を共有Actorが評価し、選んだ位置だけ編集候補を作ります。Native確率は入力GTの観測であり、編集後のActual gainではありません。
- 選んだ中心の近傍から1/4/16/64セルのAdd/Prune範囲、同一X3内Swap、Fine編集を提案し、Amountも共有Actorで選択します。別途Family原型を各1件、座標を持たないCount表を最大28件作ります。`materialized_templates` は選択Familyの最終位置での候補数で、全候補の合計ではありません。全Voxelの各完成Planを列挙・実圧縮しません。
- 位置の抽象問い合わせは現在の占有と候補領域を表現します。完成Templateでは実際の編集前後mask・ΔN0/N1/N2・実編集数を渡します。抽象位置特徴を編集後Contextの実測とは呼びません。
- 構造/Fine編集予算は実X0 Add＋Pruneの累積で既定1024。Countは別の全体SR保存数Macroで、元Prune N0/N1比0.8～1.25とNative合法範囲を守ります。Countも実Add/Prune数を記録し、微小編集予算と混同しません。
- Count候補は現在状態に対する±0.25/0.5/1/2/4/6%と共同補正です。X2 Prune後のCount品質回復も次の判断として選択できます。
- Countの数値範囲が合法でも、既存X0実現器が具体的な整数集合を作れない場合があります。その場合はinvalidとして終了し、Codecには渡しません。訓練では旧v1同様にprefix報酬−0.1の失敗ペナルティ、推論では直前の合法streamを保持します。成功したActual gainとして記録しません。未選択候補のlog probabilityを学習することとは区別します。
- 整数座標索引・合法性計算は固定処理ですが、Family・位置・範囲の選択は学習されます。固定の良否順位や過去の最良Planを推論へ持ち込みません。

## 3段階の探索

| 段階 | 既定の探索 | 移行条件 |
|---|---|---|
| 1 広域探索 | T=2.5、混合率0.30 | 最低16更新、直近窓で4種類以上のFamily経験 |
| 2 改善学習 | T=2.0、混合率0.225 | 最低32更新、直近16更新で有効な後続改善4件以上・後続全体で改善したPlan4件以上・平均の後続寄与が正、報酬が前窓より改善 |
| 3 性能最適化 | 初期T=1.7、混合率0.15、局所Count幅0.01 | Actual改善が続くと徐々に集中。発見が消えると探索を戻す |

全段階で未発見の合法位置へ正の確率を残します。Phase3の混合率下限は0.05です。行動Familyの実行割合は固定しません。良い位置はNNの確率上昇によって集中し、過去の最良位置リストを再生する方式ではありません。

Phase1→2は被覆を確認する移行で、性能改善を意味しません。Phase3は実測の兆候がなければ有効になりません。単なる経過Stepによる探索の打切りは行いません。

## 確率・損失・勾配

位置分布は、NNの階層分布と全合法leaf一様分布の混合です。

\[
\pi(\ell|s)=(1-\epsilon)\prod_d\pi_d(c_d|s,c_{<d})+\epsilon/N_{\rm legal}.
\]

一様探索でsampleした位置にも、この**周辺化した混合確率**のlog probabilityを用います。混合成分だけの確率を用いる誤りを避けています。Root・Family・Amountも実際の混合分布からsampleします。記録する確率は内部判断列のjoint probabilityです。同一完成Planに至る全経路の周辺確率とは呼びません。

\[
R=-\max_{m\in\{D1,D2\}}\log\frac{B_{\mathrm{edited}}}{B_{\mathrm{GT}}(q_m)},\qquad
L_{\pi}=-\sum_t\bigl[R_{\mathrm{final}}-R_{\mathrm{prefix},t}-b_{\mathrm{past}}(s_t)\bigr]\log\pi(a_t|s_t).
\]

GT全9点のPCHIP補間を用い、範囲外は外挿せず旧v1と同じ明示的な端点＋範囲違反ペナルティです。`B`はsideを含む物理bits、`q`はOriginal GTに対する実復号MPEG PSNRです。Actual Codecと整数編集は通常微分せず、score-function勾配を使います。

prefixは現在行動の前に確定しており、baselineは**以前の標本だけ**で更新した状態別EMAです。現在報酬でbaselineを更新してから同じ行動のActorへ差し引きません。過去の教師行動をon-policy標本として扱いません。Rootには最終報酬、後続にはprefixとの差を反映します。

探索はepsilonで確保し、候補数依存の正則化支配を避けるため `--beta 0` が既定です。global clip=5、Adam lr=1e-4。任意の一更新Root KL制限0.0005を設けますが、**初期方策への恒久的なKL制約ではありません**。このKLはsampleしたRoot状態での経験的制限であり、全入力での保証ではありません。

Root/Family/Where/AmountのPGノルム、正則化ノルムと方向、clip前後、提案条件層の勾配、共有本体・構造層・条件層の実更新量、Root KLを保存します。新しい行動を実行しなかったStepで、その位置/Amountの勾配が0になることは正常です。

## データ・評価・保存

既定Trainは過去にTrainと宣言された24フレーム（8i 16・MVUB 6・UVG 2）、固定Validationは8i 4フレームです。GTの9点RDが成立する準備済みcacheを再利用します。各source hash・分割・除外理由は `protocol.json` に保存します。新しい未知Testは自動選定しません。既存Testを使う設計調整は行いません。

データセットをround-robinし、各データセットのframe×voxel直積を固定seedでshuffleします。9条件は `1 / 1.25 / 1.5 / 1.75 / 2 / 2.25 / 2.5 / 3 / 4`。元データの原点・物理座標・side形式は旧Route8/Nativeを再利用します。GTとMINEのbpp分母は元GT点数です。

通常Validationは全4フレーム×9点でRootのみと後続編集後を比較し、Akima主・PCHIP補助を記録します。全固定Validationの両指標がstrict-validで、両指標とも開始時の基準平均を悪化させない場合だけ、worst D1/D2 Akimaの最良checkpointを選びます。`reference_validation.json` に基準を保存します。各フレームの改善を保証する規則ではありません。無効曲線を改善として扱いません。MVUB/UVGの未知データ汎化と独立Test性能は別途確認が必要です。

通常出力は `/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/HHMMSS_route9/` へ新規作成します。

- `steps/000001/checkpoint.pth`：Network、optimizer、乱数、探索段階、baseline、設定、分割。
- `steps/000001/measurement.json`：生の報酬・勾配・操作座標・Family確率・所要時間。
- `last.json`：再開先。`best_validation.json`：正式全フレームValidationで選んだ最良重み。
- `actual/`：新しいstream・復号点群・MPEG測定。旧cacheは読み取りのみ。
- `report/`：CSV、Excel、raw/SMA8の曲線、全9点RD、Validation集計。

旧観測cacheのActual関数値は再利用しますが、行動は毎回**現在Policy**でsampleします。学習で変化する特徴・勾配付きTensorを過去Stepから流用しません。

## 短時間確認・推論

### 訓練中のログ・プロット

通常の `python train.py --test_route 9 --episodes 8 --steps-per-episode 16` で、
`Epi1/Step1:所要秒数s [Update 1]` の形式で所要時間、Actual圧縮損失、RD損失、Actor損失、
D1/D2 PSNR、Root/最終報酬、後続寄与、Add/Prune数、勾配、実更新量を表示します。
Step開始時にもEpisode・Stepを表示します。新しいログの先頭の秒数はデータ準備を含む経過時間で、
`Compute` は軌跡とoptimizerの計算時間、`Prepare` はデータ準備時間です。
描画・ログ保存時間は別です。旧記録に実経過時間がなければ保存済みの計算時間を使用します。
`NextPhase/T/eps` は更新後の「次の標本に使う探索設定」です。

各runの `monitor/` に次を保存します。元の `steps/`、checkpoint、既存 `report/` は変更しません。

|ファイル|内容|
|---|---|
|`console.log`|起動・GPU待ち・前処理・全Step・Validation・例外の端末出力|
|`training.log` / `training.csv`|更新ごとの読めるログ／生の数値。Rootと後続のFamily確率、使用した探索設定も保存|
|`episodes.csv`|Episode平均。途中のEpisodeはcomplete=false|
|`episode_losses.png`|横軸Episode、縦軸は各EpisodeのActual圧縮損失・RD損失・Actor損失の平均。完了Episodeだけを描画|
|`losses.png`|Actual圧縮損失・RD/Actor損失・報酬・後続寄与のraw/SMA8|
|`operations.png`|実X0操作数、Family実行数、後続Family確率|
|`gradients.png`|Root/Family/Where/Amount勾配、clip前後、実パラメータ更新、Root KL|
|`validation.png` / `validation.csv`|測定済み全9点・全固定ValidationのD1/D2。部分評価は正式曲線へ描かない|
|`timing.png` / `quality_exploration.png`|Step/準備時間・Actual回数／訓練PSNR・探索制御|
|`status.json`|現在の処理段階、完了更新数、非ゼロ勾配・実更新回数、両Validation指標の改善判定|

CSV/テキストは各更新、PNGは**毎Episode終了時**に必ず更新します。
EpisodeのStep数を変えても、その終了タイミングに追従します。平均損失のEpisode完了ログも表示・保存します。
最初・16更新ごと・Validation後・訓練終了時にも更新します。
`--plot-every 1` なら各更新に描画できますが、描画時間が追加されます。
`--no-live-plots` はPNGの自動更新だけを止め、数値ログは保存します。
各図の項目は縦1列に配置し、Episode・Stepの横軸幅を確保します。
描画は方策の乱数状態を保存・復元し、損失・勾配・optimizerを変更しません。
正のパラメータ更新量だけでRD性能改善とは判定しません。

既存runから図だけを生成する場合は次を使います。訓練・Native Codec・MPEGは実行しません。

```bash
python train.py --test_route 9 --stage monitor --run-root /data/.../route9_existing_run
```

保存済み全9点Validationと学習済みActorの対応確認は、次の読み取り再生でも行えます。
`audit_saved` はcheckpointからgreedy行動を再生成し、保存されたActual関数値・物理stream bits・BD-rateを照合します。
cacheが不足した場合は停止し、Native符号化やMPEG測定を自動実行しません。独立Testの代わりではありません。

```bash
python -B -m experiments.route9.audit_saved --run-root /data/.../route9_existing_run --output /data/.../new_audit
```

```bash
# 小規模動作検証。2点診断はBD-rateではなく、最良モデルの選定に使わない。
python train.py --test_route 9 --max-updates 3 --actual-budget 16 \
  --validation-mode diagnostic --validation-frames 1 --diagnostic-voxels 2 3

# 未知点群でNN単独推論。MPEG品質やTeacher探索で候補を再選択しない。
python train.py --test_route 9 --stage infer \
  --checkpoint /data/.../steps/000128/checkpoint.pth \
  --input /data/.../unknown.ply --output /data/.../new_inference \
  --voxel-size 2 --peak 1023

# 高速runの同じNative条件でValidationだけを実行する。
python train.py --test_route 9 --stage validate --run-root /data/.../route9_my_long_run

# 測定済み結果から表と図を更新する。Actualは実行しない。
python train.py --test_route 9 --stage report --run-root /data/.../route9_my_long_run

python -B -m unittest experiments.route9.tests experiments.route9.tests_speed
```

推論にも次の判断のNative状態観測が必要なため、中間の実符号化・復号を利用します。35候補RDOを行わないNN選択方式ですが、NNのforward時間だけを「全推論時間」とは表示しません。

## 計算時間の考え方

高速経路ではCPUのSOPAとGPUのSRを常駐workerで実行します。`--native-backend auto`は利用可能なGPUメモリを確認します。GPUが不足する場合は、黙って数十秒のCPU経路へ変更せずエラーを表示します。CPU比較は`--native-backend cpu`で明示できます。`--native-backend cuda`はSOPAもGPUへ移しますが、今回の測定ではhybridより遅い結果でした。

Native本体や重みを編集せず、Route9専用worker内で次を実行します。

- 同一条件のSOPA encoder/decoderが重複するCNNを共有し、実際の算術streamを復号・照合する。
- X2占有集合・特徴・strideと、行順を含む最粗headerが一致するSOPA観測を再利用する。GTのCDFを編集後のCDFと偽って使い回さない。
- 終了したSparse coordinate managerを解放し、SRへ持ち越さない。
- frozen SRの同じ演算を省メモリ化し、Native自己検証を通してから利用する。
- 整数階層index、固定Native観測、GT/法線のMPEG入力を再利用する。復号PLYの全byteと品質条件が同じ場合だけMPEGの関数値も再利用する。学習特徴・計算グラフはcacheしない。
- MPEGは2 threadが既定。比較した入力では1 threadとD1/D2 MSE・PSNRが一致した。`--metric-threads 1`で対照実行できる。

初回のモデルロード、各GTの全9点Baseline、凍結Prune観測は別の前処理です。初回の全待ち時間は10秒未満ではなく、進捗と時間を表示します。各入力・各条件のActual結果は新経路専用の内容hash cacheへ保存します。CPU/GPUの数値差を無視せず、同じNative backendでGTとMINEを再測定します。新checkpointの推論も保存されたNative実行条件を照合します。

`auto`にはGPU空き6 GiB以上が必要です。Route9のGPU workerはファイルlockで直列化し、GPU待ちとworker起動を表示します。他の利用者のprocessを停止したり、占有を解除したりしません。共有GPUの負荷で所要時間は変動します。

GPUメモリ上限は`--native-memory-mib`で指定できます。低メモリのhybrid SR分割処理は実験的な比較経路です。小入力で復号座標は一致しましたが、内部logitに最大約9.54e-7の差があり、全入力でbitexactとは主張しません。既定では十分なメモリを確保した非分割処理を使用します。

**10秒未満の合格判定は完成軌跡＋optimizer更新で行います。** 行動単体、cache hit、Stopの時間だけで達成とは報告しません。現在の実測結果と未達条件は `/data/maejima/log/independent_experiments/route9_speed_20261207/` に保存しています。

合法Swapの境界検査を4096セルずつvector化し、巨大な全Voxel×全候補Tensorは作りません。実データで候補集合・順序・選択・log probability・勾配が逐次版と一致することを検証しています。編集後の構造は再計算します。最終的な速度・精度・収束は長期ログと固定Validationで確認してください。

−5%達成には、後続編集で実際に両品質の同品質レートを改善するPlanを継続して発見し、全9点へ汎化させる必要があります。正しい勾配・探索被覆・候補数削減だけを性能合格とはしません。
