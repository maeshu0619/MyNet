# Report48：未学習BD-PG＋実測elite自己学習

正式な既存モデル置換の可否は `Report48.md` を参照する。実行可能であること、優良行動の尤度が上がること、従来bestへ到達することは別の判定である。旧モデルへの隠れた誘導や、単調下降するグラフを作る処理はない。

## 入口と保護

- `train_final.py`：新規CPUコンストラクタで初期化した観測NetworkをCUDAへ移し、hybrid物理Codecを使う独立経路。508102/644062要素。旧Report47以前のソースは変更しない。
- `train_batched.py`：同じ構造と主PGのまま、Actor/Scorer教師学習の状態を当該Runのbounded bank全体でまとめる。単一状態での補正が他条件の順位を悪化させたための最小修正。32教師roundsを検証し、旧Runの入口は変更しない。
- `train_guarded.py`：CPU8/BLAS1診断。CUDA版との数値を混ぜない。CUDA版は `--cpu-diagnostic` を受け付けない。
- `train.py` / `train_exact.py` / `train_gpu_observer.py` は異なる試作revisionを保持する再現用入口。新規正式候補には使わない。保存済みRunを別入口でresumeしない。
- 新RunはJST実日時の `/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/`。`--log-root`で根を指定でき、開始時に実パスを表示する。resumeは同じRun。
- Codecのみ事前学習済み・固定。前処理は旧重み・旧統計・旧Planを教師にしない。互換Corpusの資産照合・一時生成依存は残るが、旧前処理stateは最初のForward前に全置換する（Report47のpoison試験参照）。完全な外部資産不要パッケージとは主張しない。
- KLは**同じ新規Runの未学習初期方策**への正則化。参照分布と初期境界を温度の基準に使うことを明示する。旧bestへの蒸留・パラメータ一致損失・途中置換は行わない。

## 目的と追加学習

主目的は既存の実測9点 `J_BD=(B1+B2)/4+max(B1,B2)/2`。元GTに対する物理bits/D1/D2からstrict Akimaを計算しPCHIPも保存する。曲線内は同じ更新前方策。条件別反実仮想PGと追加Actor条件付き平均化を維持する。古いlog確率をPGへ再利用しない。

新しい自己学習bankはRunごとに空から始まる。**当該Runが実際に生成し、実測した行動だけ**を保存する。旧Runからの `--reuse-run` はCodec入力・重み・設定・品質契約が一致した物理測定の再利用であり、bankの事前充填ではない。

`elite.py`は直前までの同一訓練フレーム上位25%および自己初期値より良い曲線を選ぶ。観測の反実仮想信用が改善方向であり、実際に観測探索した事例だけを観測教師にする。bank上限32は上位半分＋最近半分。全基本6群は主BD-PGを維持する。

- 観測：入力・条件・候補pool順序・Amount潜在値・棄却を含むWhere試行prefixを保存し、現在のEncoder/Adapter/Headで再Forwardする。pool・合法性・実編集結果が再現しなければ教師更新を棄却する。`exact_likelihood.py`は記録された**実際の**温度のAmount categorical/Normal＋Where PL prefix尤度を使う。教師内の決定数による正規化はこの教師損失だけに適用し、主PGは割らない。
- `guarded_replay.py`：現在勾配のsignによる補助SGD、最大12回の半減探索。実際の教師尤度が上がる場合だけ受理する。不採用時に戻す先は**その更新直前の同じパラメータ**。過去bestや固定教師の重みをコピーしない。全試行を記録する。
- 追加Actor：現在の分布を再Forwardし、実測D1/D2双方を改善した候補の条件付き行動をNLLで学ぶ。候補の固定幾何/Codec特徴を教師状態として再利用するが、Encoder特徴の固定cacheには使わない。
- Scorer：候補を当該9点曲線へ挿し替えた実測BDの両軸利得をHuber・符号・Keepを含む順位で学ぶ。主PGと区別する。
- `final_replay.py`：有効なActor教師がないbatchでゼロActor勾配を作らず、Adamの過去momentumだけによる移動を防ぐ。`--learn first/second/none` の比較範囲も尊重する。

検証では単一状態版は1曲線後に観測教師1回＋Actor/Scorer教師16回、集約batch版は後者32回を明示指定する。CLIの教師回数defaultは4のままであり、推奨候補の回数はコマンドへ必ず明示する。教師更新のActual追加は0。全ての良い行動の確率が毎回上昇する保証、全体BDの単調下降、−4%/−5%到達の保証ではない。

## GPUと再現性

`gpu_noise.py`はAmountノイズだけを元の独立CPU per-q RNGで生成してCUDAへ移す。尤度・Encoder勾配はCUDA。CUDAだけ別seedで抽選する試作版との結果を同一軌跡として混ぜない。3seedのAmount indices/連続標本/RNG消費は一致、尤度/勾配は1e-6で照合した（`noise_test.json`）。TF32無効、cuDNN deterministic。

学習対象の特徴は毎回再計算する。Codec物理cache・固定SR再利用は契約が一致する場合のみ。ObserverのBNは平均0/分散1の未学習constructor統計をevalで保持し、affineは登録範囲を学習する。これは事前学習統計ではないが、未学習BN運用の最適性は未証明。

## 設定とログ

検証設定：基本LR1e-5、追加Actor1e-4、Scorer1e-3、観測Head/Adapter/Encoder各1e-6、AdamW WD0、群別clip1。観測教師sign-SGDは観測LR×10を起点に半減。主PGと教師Optimizerを混同しない。

ε0.60→0.08（予定horizon中点まで既存cosine）、温度倍率1、Amount sigma倍率1、学習率は25%地点以降cosineで初期の20%まで。全508102要素の登録を最後まで維持する。高探索率を意図的な悪い初期性能の演出には使わない。

1曲線=9 Training Steps。`Episode_metrics.csv`、`curves.csv`、`history.json`、`Module_updates.csv`、`Elite_replay.csv`を保存。`Loss.png`は曲線で実計算した主PG＋従来補助の最適化Loss。追加教師roundsは `Elite_replay.png/csv` に分離し、異種Lossを架空の9点Lossへ複製しない。横軸は実累積Training Step、Episode終了時だけ更新。`Training_BD*` と探索なし `Validation_BD*` を区別する。

`initial/latest/best/curve_*.pth` はモデル、first/second/observer Optimizer、全RNG、初期参照、段階、履歴、bank index/hash/cursorを保存する。bankファイルもresumeに必要。推論/evaluateではbankを読まず、教師データなしで実行する。

bestは探索なし開発4フレームで初期比D1/D2双方非劣化かつJ改善の場合のみ。診断でValidationを無効にしたRunの `best.pth` は初期値のままであり、学習後bestと呼ばない。独立Testは未使用。

CLI実行例と未検証範囲は `COMMANDS.md`。Report47の論文/原本照合と全97件は `02_issue_plan.csv` で引き継ぐ。本文改稿・権利・独立評価をコード試験だけで完了にしない。
