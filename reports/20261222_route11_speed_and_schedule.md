# Route11の処理時間・探索日程・ログの修正

対象は800更新の訓練 `231527_route11_4n8lu_n1` と旧Route10。既存Checkpoint、旧実験、Codecの保護ハッシュは変更前後で一致した。[退避・照合記録](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/protected.sha256)

速度差の主因は測定処理の増加だった。旧Route10は第1段の固定編集結果を読み取り再利用し、第2段の探索を学習していた。旧Route11は第1段も確率的に編集するため、Prune観測、Root、第1段の採択編集、第2段候補で新しいNative入力を作る。800更新では1934件、平均2.42件の新規Actualを実行した。訓練幅も旧Route10の3.0から1.75・2.25・3.0へ広がり、幅1.75は平均17.77秒、幅3.0は平均9.97秒だった。今回の短期計測で逆伝播とOptimizerは主に0.004～0.015秒。時間増を固定解除による勾配計算だけでは説明できない。

今回の主な修正は次の通り。

- 第2段の訓練候補はActual符号化・復号を一度行い、その物理bitsと復号座標から採点特徴も計算する。従来は先にSOPA確定長と直接SRを呼び、その後に同じ候補をActual評価していた。確認した6候補で、bits・レート特徴・幾何特徴が完全一致した。[特徴照合](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/features_equality.json)
- 第1段の中間状態はNative符号化とSR観測を維持し、MPEG品質測定を学習信号に使う第1段の最終出力まで遅延する。第2段の教師もOriginal GTと実復号点群から測る。中間入力10件を従来の完全測定経路と比較し、主stream・side情報・復号PLY・D1/D2が一致した。[品質照合](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/deferred_equivalence.json)
- 観測環境を3形状分保持し、同じ入力を取り出し直す処理を減らした。42.pthの原子的編集の実現を整数配列で行うようにした。265708点・546操作の対照では0.448秒から0.034秒へ短縮し、整数集合と依存関係の監査結果が一致した。この値は編集実現部分だけの時間。[実現処理の照合](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/realization_check.json)
- Stepごとに第1段、候補Actual、特徴、Native要求、Optimizerの時間を個別に記録する。固定・キャッシュ・新規Actualを混ぜて速度を説明しない。
- 第1段が変わった後の順位Replayを、同じ編集済みAnchorに属する経験へ限定した。別のAnchorのRD利得を同じ状態の順位教師として比較していた問題を修正した。
- Rootには初期方策に対するKL制約を追加した。初期の良好なCount判断からのドリフトを抑えるための補助項で、長期性能への有効性は未検証。

| 短期試験 | 更新 | 平均秒／Step | 新規Actual | 読み方 |
|---|---:|---:|---:|---|
| 旧訓練経路 | 6 | 8.48 | 10 | 新規測定とプレビュー起動を含む |
| 修正した特徴共有経路 | 6 | 2.60 | 0 | 同じ6行動とRDを再現、測定済みNativeを再利用 |
| 両方式ともキャッシュ利用の共通3条件 | 3 | 旧2.88 → 新2.23 | 0 | 同条件で確認できた速度改善 |
| 新規探索・Phase 1～4 | 8 | 9.85 | 19 | 細幅1.75を含まない初回の試験 |
| 最新コードの最終試験 | 4 | 6.91 | 6 | 幅1.75と3.0、2.78～11.97秒 |

旧経路6件と共有経路6件の平均値にはキャッシュ利用差があるため、その比を高速化率として扱わない。最終試験も過去に測定した中間入力を一部再利用している。初回の42.pth観測を含めた別試験では幅1.75で30秒超のStepがあった。全Step10秒未満や、旧Route10と同じ平均時間はまだ確認できていない。

4更新の最終試験では、同じ条件を用いた直前の試験とNetworkの全重みが一致した。[重み照合](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/final_model_check.json)　8更新の中断再開も連続実行と重み・Optimizer・Torch／NumPy／Python乱数・Archiveが一致した。[保存再開](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/resume_check.json)　単体・回帰テスト23件が合格した。[テスト結果](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/tests_final.log)

探索日程は新規runで旧Route10の4段階を使う。探索率は0.45→0.26→0.15→0.08、Temperatureは1.35→1.10→0.90→0.80。訓練予定長の20%、50%、80%で移行する。800更新で日程10000 Stepを設定した以前の訓練は全更新がPhase 1で終了した。今回は新規runの予定Episode数×Step数を既定の日程とし、起動時にPhase境界を表示する。8更新の短期Actualで全4段階への移行を確認した。後半は同じAnchorから見つけた成功Sourceの周辺も探索する。

方策勾配を含む最適化損失は正負に変動する。探索が広いことから初期損失の高さや単調低下を保証できず、今回も人為的な損失の加算や初期行動の悪化は行っていない。実測RD損失と定期Validationで判断する。今回の短期試験で、旧Route10のBD-rateを超えたという根拠はまだない。RootのKL制約とReplay修正を含む新版の長期収束・全9点BD-rateは未検証。正式採用は固定・開発の全4指標で判定する。

日付別保存先は `/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`。実験フォルダ内のtxt、JSONL、Step CSV、Episode CSVと、日付フォルダ直下の時刻付きリンクを作る。端末はEpisode・Step・所要秒数・Actual件数・ETAを簡潔に表示する。100 Stepを1 Episodeにすれば、100 StepごとにEpisode平均の縦並びプロットを更新する。今回の短期試験では4 StepをEpisodeとして図を生成し、保存再開後も更新した。

変更対象はRoute11の `inherited_input.py`、`inherited_policy.py`、`inherited_training.py`、`inherited_run.py` とREADME。追加は `runtime.py`、`realization.py`、関連テスト。Route10、Native、Decoderの実装は変更していない。以前のrunを再開する場合は保存済み設定を引き継ぐため、新設定の比較は新規runから開始する。

推奨の新規訓練は次のコマンド。1600更新のPhase 2・3・4は更新321・801・1281で開始する。Validationは8 Episodeごとに固定・開発の計72点を測り、その所要時間は訓練Stepとは別にかかる。

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
python -B train.py --test_route 11 --episodes 16 --steps-per-episode 100 --validate-every 8
```

再開は起動時に表示される実行ディレクトリを指定する。

```bash
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実行フォルダ名
python -B train.py --test_route 11 --resume --run-root "$RUN" --episodes 32
python -B train.py --test_route 11 --mode plot --run-root "$RUN"
```

再開後も初回の1600更新の日程を維持する。最初から3200更新で4段階を進めたい場合は、新規開始のEpisode数を32にする。[詳細な実行手順](/home/maejima/MasterEx/myNet/experiments/route11/README.md)

最終コードの追加確認でも、4更新から再開した8更新と連続8更新で重み・Optimizer・各乱数・Archiveが一致した。[最終保存再開](/data/maejima/log/independent_experiments/route11_speed_20261222.2q097f/final_resume_check.json)　再開後の新しい観測生成を含む更新5は17.84秒、更新7は17.18秒で、10秒超の残存例。符号付き最適化損失は更新8で−605.70となったが、同更新の実測RD損失は−0.01737であり、損失値の絶対値から性能改善を推定できない。
