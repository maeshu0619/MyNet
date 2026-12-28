# 2026-12-28追加：前半探索と固定Actual監視

候補生成そのものを確率的に実行する追加対照は[`--broad-rd-policy`](BROAD_README.md)です。後段のみの短期試験で、正式採用版ではありません。

最新の独立試験は`--half-rd-policy`です。[開始・再開・設計・検証範囲](HALF_README.md)。半分のStepで探索率を下限へ移しますが、損失の単調低下や正式BD-rateの改善を保証するものではありません。従来経路は以下に保持します。

# 2026-12-28追加：条件付き実測RDの独立学習試験

`--counterfactual-policy`の[実行方法と制約](COUNTERFACTUAL_README.md)。訓練2系列の全9点で局所的な学習改善を確認したが、別seedの安定性・正式Validationは未達で、既存最良モデルを置き換えない。従来の実行方法は以下に保持する。

# 最新の独立試験経路

学習・推論の後段2候補処理を共有する`--shared-policy`を追加しました。[専用README](SHARED_README.md)に開始・再開・評価・PNG再生成と検証範囲を記載しています。**学習による安定したBD-rate改善は未実証で、正式採用版ではありません。** 以下の旧`--integrated-plan`経路は維持しています。

# Route12：統合Planの研究用試験版

`--integrated-plan`は、旧Route10の第1段・第2段の重みと判断アルゴリズムを継承し、元の量子化点群に対する完成Planを合成します。最終出力は一回のPlan適用で生成します。内部の条件付き判断は複数回あり、旧第1段の特徴計算用RootプレビューとNative/SRプレビューも残ります。

loot・davidの全9点（18条件）で更新0の候補・特徴・編集結果・stream・復号結果が旧Route10と一致しました。4更新の共同学習は両段階の重みを更新しましたが、両系列での非劣化は未達です。**正式モデルは置き換えていません。長期学習の改善は未保証です。** 詳細は[統合Planレポート](../../reports/20261223_route12_integrated_plans.md)を参照してください。

## 統合Plan版の開始・再開・評価

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --integrated-plan --episodes 1 --steps-per-episode 4 --series loot david --train-widths 1.75 3 --observer-every 1 --observer-lr-scale 1 --budget 40
```

起動時に表示される保存先を`RUN`へ設定します。再開時のEpisode数は累積目標です。学習設定と探索日程は保存設定を引き継ぎます。

```bash
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実際に表示されたディレクトリ
python -B train.py --test_route 12 --integrated-plan --resume --run-root "$RUN" --episodes 2 --budget 80
python -B train.py --test_route 12 --integrated-plan --mode plot --run-root "$RUN"
python -B train.py --test_route 12 --integrated-plan --mode evaluate --run-root "$RUN" --group train --series loot david --output "$RUN/evaluation_train" --budget 120
python -B train.py --test_route 12 --integrated-plan --mode infer --run-root "$RUN" --group train --series loot --width 3 --output "$RUN/inference_loot3" --budget 120
```

固定・開発評価は上の評価コマンドの`--group train --series loot david`を、それぞれ`--group fixed`、`--group development`へ変更し、異なる`--output`を指定します。各登録フレームの全9点を評価します。測定上限`--budget`は累積Actual件数であり、必要数はキャッシュに依存します。

初段LRの既定値は`--first-lr 0.0000005`、後段は`--second-lr 0.00005`です。旧初段の特徴Encoderは継承した凍結設定を維持し、編集判断ヘッドを学習します。`--observer-every 1`は各更新で初段Prune行動も標本化する検証設定です。通常の既定値は16更新ごとです。

ユーザー自身による長期試験を行う場合は、開始コマンドの`--episodes`と`--steps-per-episode`を変更します（例：`--episodes 16 --steps-per-episode 100 --budget 10000`）。今回この規模の学習は実施していません。正式評価の4指標が改善するまでは試験モデルとして扱ってください。`best.pth`は固定・開発の4指標で採用基準を満たした場合にだけ保存され、単なる最小訓練損失では選びません。

日付別ログは`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`です。txt/JSONL・Step CSV・Episode CSV・縦並びPNG・全体損失PNGを保存し、Episode終了時に図を更新します。評価・図の再生成ではOptimizerを更新しません。

## 以前の第2段単独版（比較用）

**`--integrated-plan`を付けない場合は、以下の以前の第2段単独版です。** 保存済み実験との互換性のため既定経路は変更していません。

**旧Route10の性能再現は未達です。正式モデルの置換や長期訓練は推奨しません。**

未編集の量子化点群から旧Route10第2段のActor・採点器を実行し、完成Planを一度生成・選択・適用します。第1段の固定Networkは実行しません。両Networkは学習対象です。

Actual対照では、Amount拡張・Restore追加・細幅への適用でも旧性能に届きませんでした。8更新後のBD-rateも更新前と同値です。[実測レポート](../../reports/20261223_route12_actual_ablation.md)を参照してください。

## 動作確認した短期訓練

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 12 --episodes 2 --steps-per-episode 4 --max-updates 4 --expanded --amounts 1 2 4 8 16 32 --train-widths 3 --budget 16
```

`--max-updates 4`は予定8更新の設定を変えず4更新で停止します。表示された実行ディレクトリを指定すると残りを再開できます。

```bash
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/表示された実行ディレクトリ
python -B train.py --test_route 12 --resume --run-root "$RUN" --episodes 2 --budget 24
python -B train.py --test_route 12 --mode plot --run-root "$RUN"
python -B train.py --test_route 12 --mode evaluate --run-root "$RUN" --group train --series loot david --output "$RUN/evaluation" --budget 24
```

同一モデル・同一出力先の評価は再利用します。別モデルの比較には別の`--output`を指定してください。起動中のNative workerがある場合はロックを待ちます。

## 比較用オプション

- 指定なし：旧候補生成、Amount 1・2・4、幅1.75未満はKeep。
- `--expanded`：X2～X7の広い移送と、入力表面近傍の空きX2へのRestore。
- `--amounts 1 2 4 8 16 32 64`：合法な範囲で操作量を選択。指定量の実現は保証しません。
- `--restore-radius 1.5`：空きX2中心の入力への距離上限。3格子が最適だと確認されたわけではありません。
- `--min-width 1`：評価時に細幅も編集対象にする独立対照。既存run再開では保存設定を優先します。
- `--reuse-run PATH`：同じNative契約・入力の測定とプレビューを再利用。
- `--mode inspect --group train --series loot david`：CPUで候補を検査。

今回追加したCountは`python -B -m experiments.route12.count_study --root 新規保存先`による**診断専用**です。推論Networkへは統合していません。診断用の事後最良と、Network自身の選択結果は別々に保存します。

ログは日付別`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`から確認できます。実行フォルダにtxt/JSONL、Step/Episode CSV、Episode終了時のPNG、latest/episode Checkpointを保存します。4＋4再開と連続8更新で重み・Optimizer・RNG・Archiveの一致を確認しました。
