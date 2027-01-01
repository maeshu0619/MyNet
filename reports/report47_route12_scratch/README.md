# Route12：前処理の未学習初期化を分離した診断経路

入口は`reports/report47_route12_scratch/train.py`。旧Route12およびReport44–46の重み・実装・Runを変更しない。**既存約−4%モデルの代替としての正式採用はNO-GO**。未学習からのCPU greedy改善は実測したが、目標性能・長期収束は未証明。数値は[Report47.md](Report47.md)、追加研究用64曲線と保存再開・評価・推論の構文は[COMMANDS.md](COMMANDS.md)を参照する。長期訓練を自動開始していない。

## 初期化の契約

- 観測Networkは`Network(configuration(...), None)`から新規生成し、42.pthをロードしない。BN統計値も未学習の初期値。
- Root、Prune、Fine、Top、Local Actor、Selector、追加Actor、Scorerは既存の各クラスのコンストラクタから新規生成する。
- Selectorの学習済みscale・offset、Topの校正済みgate、旧参照モデルを引き継がない。constructorのscale、offset=0、公開アルゴリズムの既定gateを用いる。
- Codec・固定prior・候補生成規則・合法性・データ分割とarchitectureの設定は継承する。したがって「固定アルゴリズムを含まない全てをゼロから発明したモデル」という意味ではない。
- 互換性のため従来Corpusは旧資産の照合・保護コピー・一時モデル生成を行うが、一時的な学習済みモデルはForward前に全て置き換える。`FreshModels`・`fresh_observer`の中でCheckpoint読込がないこと、祖先重みを変更しても初期モデルが同じになることを試験する。旧資産への環境依存がなくなったとは主張しない。
- 参照KLと観測探索の基準は、このRunの未学習初期方策。過去bestを教師、初期値、途中置換に使わない。
- 前処理総644062要素／最大508102要素の学習範囲を維持する。未使用層と別モードは従来と同じ扱い。

## 学習と選定

実測9点BD目的、信用割当、PG、Scorerの実測教師、既存の探索減衰、日時別ログ、Episode別PNG、AdamW/RNG/参照分布の保存再開を継承する。Architectureの変更、新しい正解Plan、目標BDへの損失補正を加えない。学習率はReport46の既存値であり、未学習モデルに適した値と実証されたわけではない。

`best.pth`はRun内の初期候補より改善したモデルを記録する。改善しなければ初期値のままである。その場合、初期値をbestから外して改善を演出しない。旧学習済みモデルより良い正式モデルへの採用には、同じhybrid契約・開発4フレーム・全9点でのD1/D2非劣化と改善を別途確認する。

PG Lossは実測BD-rateではなく、単調な減少や中間Stepでの収束は保証しない。学習可能数・勾配・更新だけでも完成としない。未知系列への汎化は独立した評価が必要。

## 構文と実行範囲

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report47_route12_scratch/train.py

# 設定表示のみ。新規Run・Codec・訓練は開始しない。
$PY -B "$ENTRY" --dry-run --cpu-diagnostic --diagnostic \
  --series loot --curves 1 --horizon-curves 8 --validation-every 0 --budget 160

# CPU診断。正式hybrid性能や汎化の証明には用いない。
$PY -B "$ENTRY" --cpu-diagnostic --diagnostic --series loot \
  --curves 1 --horizon-curves 8 --validation-every 0 --checkpoint-every 1 --budget 160

# 当該入口で作成した同一Runの復元。別revisionのCheckpointは拒否する。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS
$PY -B "$ENTRY" --run-root "$RUN" --resume --curves 1

# 同じRunの探索なし評価。出力先は新しいディレクトリ。
$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate --cpu-diagnostic \
  --checkpoint "$RUN/latest.pth" --series loot --output /absolute/NEW_evaluation --budget 160
```

保存先はJST実日時の`/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/`。`fresh_initialization.json`に初期stateのハッシュ、seed、由来を保存し、resume時に一致を検証する。`provenance.json`の初期編集Checkpointは`null`、`sources.json`の初期化方式は`scratch-v1/seed=...`。ログ・PNG名はReport46と同じ。

`submission.json`のschemaは継承したファイル形式名であり、初期化方式は上記receiptで区別する。既存メソッドの出力名`prune42*`や決定論的なreservoir用seed42は互換名・標本化設定であり、この経路が42.pthを初期重みに使用する意味ではない。

上記は診断・復元・評価の構文である。[COMMANDS.md](COMMANDS.md)の64曲線は構文確認した追加研究用の計画で、目標性能に到達した正式訓練設定という意味ではない。既存horizon8のRunをhorizon64へ途中変更することはできない。

## 操作量の探索幅を修正する独立入口

`broad_amount.py`は、未学習初期NoOpの近傍へ確率を押し込めていた固定二次priorだけを外す。同じ16種類の合法bin、同じNetwork、主目的、実際のlog確率、KLを使う。現在と参照の両方で同じ変更を適用する。greedy更新0の9点で、候補・Prune集合・Plan・符号列・復号点群・bits・PSNRの一致を確認（`broad_initial_equivalence.json`）。探索/固定対照の初期値も一致する。

この入口のRunは同じ`broad_amount.py`で再開・評価する。`train.py`等でsource guardを無視して開かない。新規結果は既存の狭いAmount探索の結果と別ラベルで保存する。16binの支持と勾配の試験は`broad_amount_tests.py`、実際に有効な行動を学んだかはgreedy評価で判定する。

## 損失過程の所在

操作量の探索幅を修正した8曲線Runは`/data/maejima/log/20270101/MyNet_train/165701/`。従来の狭い操作量の対照は`133948/`。

- 総最適化Loss：`Loss.png`。元データは`Episode_metrics.csv`と`history.json`。
- 構成Loss：`Loss_components.png`。
- 探索中の実測BD：`Training_BD.png`, `Training_BD_Objective.png`。
- 開発性能：`Validation_BD.png`, `Validation_BD_Objective.png`。このCPU診断Runは自動Validationを無効にしており、別実行の開発評価はReport47記載の出力先に保存する。未実施区間のBD値を補完しない。
- 曲線ごとの生データ・勾配・更新：`curve_000001.json`等、`Module_updates.csv`、`Action_counts.csv`。

1曲線=9 Training Steps、9点収集後に共同更新を最大1回。横軸は実完了Stepで9、18…、PNGはEpisode終了時に更新する。PG LossはBD-rateとは異なり、単調減少を保証しない。診断で`validation_every=0`のRunの`best.pth`は初期のままであり、学習後候補は`curve_000002.pth`等の固定Checkpointから明示して評価する。

## 計算結果を変えないCPU高速化

`fast_cpu.py`はCodecのOpenMP8/BLAS1を明示し、`cached_cpu.py`はさらに固定SRの完全入力キャッシュを使う。Network・508102要素・BD目的・学習率は`broad_amount.py`と同じ。旧Codecファイルや既存Runは編集しない。学習するEncoder/Adapter/Headの出力は再計算する。

SRキャッシュのキーは入力の座標**順序**、特徴、dtype/shape、stride、N0/N1、origin、voxel、profileと固定モデルを含む。異なる入力の品質を流用しない。上限128件はartifactのpathのみを保持する。キャッシュのsource hashをRun manifestに記録し、既存Runの入口変更は拒否する。OpenMP/BLAS条件が異なるNative物理キャッシュの契約を付け替えない。

同一入力のSR再利用ではq1の58.58→0.76秒、q1.75の21.10→0.34秒を確認し、符号列・復号・SR logits・SOPA context等は厳密一致した。ただしcoldな新規候補には同じ短縮は得られず、**訓練全体50%以上短縮は未実証**。他ユーザーのGPUが使用中のためhybrid新revisionの検証も未実施。速度と性能の全要件を満たした正式モデルとして扱わない。

`runtime_equivalence.json`は新runtimeの実点群1曲線について、標本化行動・BD/Loss・勾配hash・モデル/Optimizer/RNGの厳密一致を確認。`cached_cpu_restored_state_audit.json`は同入口の15状態復元一致を記録する。1曲線全体は502.34秒（新Actual23）、対照496.31秒（新Actual10）でキャッシュ条件が違うため、公平な全体短縮率には使わない。

今回のCPU開発候補は`165701/curve_000004.pth`、開発4平均D1−0.493188%/D2−0.637674%。8曲線後は少し悪化したため4曲線を候補とした（`development_selection.json`）。自動Validationなしの診断Run内`best.pth`を後から書き換えない。開発推移の図と再集計データは`results_final/`へ保存した。
