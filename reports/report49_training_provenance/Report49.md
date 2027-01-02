# Report49：学習資産の調査・履歴復元・ログ保存の現状

2027-01-02。今回行った作業、判断に用いた証拠、実装済み機能と未実装機能を整理する。詳細な重みの来歴・設計差・復元条件は [TRAINING_PROVENANCE.md](TRAINING_PROVENANCE.md) に集約している。

## 1. 結論

**過去の履歴を復元して比較図へ保存することは実施済み。一方、過去ログを新しい再訓練Runへ自動で取り込み、一続きの履歴として追記する機能は未実装。今回、再訓練は開始していない。**

同じRunを`--resume`する既存機能は、Checkpoint・Optimizer・RNG・履歴を復元して累積Stepを継続する。これと、過去の重みだけを初期値にして新しいOptimizerで始める再訓練は別である。後者の実RunログはStep0から始め、過去との比較は分析用データ・図として関連付ける。

別のモデル・指標・推定値を区別できない形でつなぎ、同じ条件の連続実測訓練に見せる加工は行っていない。過去のLossと現在のBD目的値には意味・尺度の違いがあるため、同じLoss列には混ぜない。

## 2. 今回行った作業

1. 未学習方式の追加開発・実験を中断した。自分の残存評価プロセスのみを停止し、完了済み重みを保護した。中断した評価は1/9点の部分記録として残した。
2. Report36〜48の調査結果を再利用し、元のCheckpoint、学習CSV、実行ログ、Gitの保存実装を限定的に照合した。
3. 観測モデルの元Runから338個の重みと338 Episodeの記録を発見した。0番も既に100更新後であり、未学習初期値とは判定しなかった。
4. Route10の0・8・16更新の保存物を特定し、16更新の元ファイルと研究用コピーのSHA一致を確認した。
5. 目標性能の直接の重みを特定した。Run195607の`curve_000008.pth`と`best.pth`が同じSHAだった。
6. 保存済みRD点から現在のBD目的関数を再計算し、元Lossとは別のCSVと比較図を生成した。
7. 既存の再訓練CLIをdry-runで確認した。新規訓練・再圧縮・実運用コードの変更は行っていない。

これは調査手順と検証結果の概要であり、内部の推論過程の逐語記録ではない。

## 3. 主な検証結果

|項目|結果|
|---|---|
|Checkpoint一覧|349件。観測の0〜337番を含む|
|観測の学習記録|338 Episode、33800完了環境Step|
|選択された42番の対応|Episode43、4300環境Step。元Loss39.679153|
|観測Encoderの継承|0→42で250 state Tensor全て一致。上流重みとの一致・入力ch変換も確認|
|現在目的での再計算|48フレーム曲線、864行のbaseline/edited RD点|
|無効曲線|ricardoの3曲線。正式4系列平均を欠測のまま保持|
|物理記録照合|472記録でstream/decodedが存在し、保存bitsとファイルサイズ×8が一致|
|追加Actual・訓練更新|いずれも0|
|保護確認|対象コード・完了済みCheckpoint・履歴のhash差分0|

目標値の直接の重み：

`/data/maejima/log/20261231/MyNet_train/195607/curve_000008.pth`

SHA256：`25681d653689a83ca901146ed10586f34f03fa6dbc0d9e14bc0e028b1296969e`

|Run195607の開発評価|D1 BD-rate %|D2 BD-rate %|BD目的値 pp|
|---|---:|---:|---:|
|初期|−3.536262|−4.406932|−3.753930|
|8曲線|−3.543678|−4.439479|−3.767628|
|16曲線|−3.536526|−4.436006|−3.761396|
|24曲線|−3.536224|−4.433387|−3.760515|
|32曲線|−3.517404|−4.379558|−3.732943|

8以降の悪化も残している。単調下降・安定収束が実証されたという結果ではない。観測の元Lossが54→39等へ低下した履歴を、このBD値へ換算・接続することもしていない。

## 4. ログとプロットは何が保存できるか

|機能|現状|
|---|---|
|元ログ・元Checkpointの保存|実施済み。元ファイルを変更していない|
|過去RD点から現在のBD目的値を再計算|実施済み|
|過去と現在を同じ図で比較|実施済み。Runと各RunのStep原点を保持|
|最適化LossとBD指標を分けて保存|実施済み|
|同じRunのCheckpointから再開・履歴追記|既存機能あり。累積Stepを継続|
|新Runへ過去ログを自動で先頭挿入|未実装|
|重みのみ初期化＋最新CEM/集約Scorerの移植|調査・最小変更案まで。未実装・未検証|
|固定参照を全く持たない方式|未実装・未検証。既存入口には初期方策KL等が残る|
|大幅なBD改善・収束の保証|未実証|

実Runの`history.json`は再開位置の判定にも使われる。異なる過去の記録をそのまま先頭に入れると、学習済み曲線数を誤認して更新を飛ばす等の不具合につながる。統合表示は実Runログを改変せず、分析用CSVで行う。

将来、親重みからの累積表示を追加する場合は、親CheckpointのSHA・親履歴の終端・新Runのlocal Step・指標の種類を保持する。親がcurve8なら、同じ旧Runのcurve9〜32をその再訓練の過去として取り込まない。

## 5. 保存先

### 今回の調査・復元結果

`/home/maejima/MasterEx/myNet/reports/report49_training_provenance/`

- `TRAINING_PROVENANCE.md`：来歴、復元条件、制約、移植案、既存CLI。
- `data_v2/checkpoint_inventory.csv`：発見した重みの一覧・SHA。
- `data_v2/observation_history.csv`：観測モデルの元学習記録との対応。
- `data_v2/route10_training.csv`：Route10の元訓練記録。
- `data_v2/rd_points.csv` / `bd_by_frame.csv` / `bd_history.csv`：保存実測値からの再計算。
- `plots_v2/bd_metrics.csv`：BD指標の長形式データ。
- `plots_v2/loss_and_auxiliary_metrics.csv`：最適化Loss等の別データ。
- `verification.json`：検証結果。

使用する図：

- [観測の元学習履歴](data_v2/Observation_history.png)
- [過去・現在のBD比較](data_v2/BD_history.png)
- [開発D1/D2・BD目的値](plots_v2/Validation_BD_history.png)
- [開発BD目的値の詳細](plots_v2/Development_objective_detail.png)

`data`と`plots`は途中版として保存し、最終参照先は`data_v2`と`plots_v2`にしている。

### 元の事前学習・開発ログ

観測：

`/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/`

主なファイルは`174041.txt`、`174041_epi_metrics.csv`、`174041_checkpoint_metrics_epi.csv`。重みは別ディレクトリ`/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/`。

Route10：

`/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified/`

主なファイルは`training.csv`、`episodes.csv`、`validation.csv`、`step_loss.png`、`epi_loss.png`。

目標値を得た共同学習：

`/data/maejima/log/20261231/MyNet_train/195607/`

主なファイルは`history.json`、`Episode_metrics.csv`、`validation_history.json`、`Loss.png`、`Validation_BD.png`、`Validation_BD_Objective.png`。

### 今後の新規訓練ログ

既定は次の形式。日時は開始時の実JSTで自動生成される。

`/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/`

`--log-root`または`ROUTE12_LOG_ROOT`で根を変更できる。実際の保存先は開始時に表示される。`--resume --run-root <既存Run>`は同じディレクトリへ継続する。

各Runには`console.log`、`execution_history.jsonl`、`history.json`、`Episode_metrics.csv`、`validation_history.json`、`Loss.png`、`Loss_components.png`、`Training_BD*.png`、`Validation_BD*.png`、Checkpoint等を保存する。CEM入口では`Elite_replay.csv/png`も保存する。全体最適化Lossの図は **Loss.png**、性能判定に使う図は **Validation_BD.png / Validation_BD_Objective.png**。

## 6. 次に必要な作業

初期値A（Route10 step16＋基本bundle＋42）またはB（Run195607 curve8のmodel/observerのみ）を選び、初期化とCEM学習runtimeを分離する。旧Optimizer、RNG、入力別行動memory、Replayを移さず、現在Networkへ重みだけを読み込む。その後に更新0の同等性、短期更新、保存復元、開発36条件を確認する。

今回はその移植や再訓練を実施していない。前回提示したR46の4曲線コマンドは既存経路の試験用で、最新CEM移植版・完全参照なし版の完成を意味しない。正式コマンドの条件と未実装範囲は`TRAINING_PROVENANCE.md` §8〜10を参照する。
