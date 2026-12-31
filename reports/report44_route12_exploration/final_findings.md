## 12. 提出用の最終仕様

Network/編集規則/物理評価/BD-PG/RBは変更しない。正式入口は `formal.py`、学習対象は全期間 `observer-stage full / learn joint` の508,102/644,062要素。途中の恣意的な固定・重み置換・目標値へのLoss補正はない。

追加コードは `formal_runtime.py::install`（補助由来勾配の独立監査・実sigma/登録数/操作数）、`formal_monitor.py::render`（Episode単位のCSV/9種PNG）、`formal.py::main`（日付Run予約・console・設定復元）、`replot_history.py`、`export_submission.py`。既存False/Route10/Route12のソース・Checkpointへ変更を加えていない。副作用は当該Pythonプロセス内に限定する。

有効な固定範囲はRoot未使用672＋観測別モード135,288。外部SparsePCGC/初期参照コピー/bufferを学習率の分母へ混ぜない。登録508,102と、各曲線で実際に非ゼロ勾配・更新を受けた要素数は別に保存する。観測探索コインが立たない曲線で観測PGが0になることを隠さない。ScorerはBD利得の教師学習で、ScorerのPG非ゼロとは説明しない。

最適化は3 AdamW/WD0、モジュール別clip1、基本1e-5、追加1e-4、観測head1e-5、Adapter/Encoder各1e-6。主目的は実測9点のD1/D2平均＋悪い軸のBD。KL0.10/0.02/0.01、Huber0.15、Ranking0.04は補助。原子的な整数Voxel/Codecへ通常の逆伝播を行っているとは主張しない。

## 13. 探索設定の最終判断と学習効果

当面の基準は **epsilon初期0.26、floor0.08、base温度1、Amount sigma倍率1**。32曲線horizonを維持し、最初の16曲線でcosine減衰、curve17以降はfloor。base温度は1→0.7230769、連続Amount標準偏差は0.04→0.0226923。パラメータは引き続き学習する。

8曲線のgreedy開発4平均は、0.26が−3.543678/−4.439479%、0.45が−3.531192/−4.429633%、0.60が−3.436119/−4.254791%。初期−3.536262/−4.406932%に対し、0.26だけがこの試験で両軸非劣化を満たした。0.26の改善はD1 0.007416pp、D2 0.032547ppと小さい。8曲線の系列別ではlongdressのD1、lootの両軸が悪化し、redandblack/soldierが両軸改善している。平均だけで全系列改善とは呼ばない。

0.26を16曲線へ延長すると−3.536526/−4.436006%で、初期両軸は維持したが8曲線を上回らない。事前の32研究拡張ゲートを満たさないため、Codexから32以上へ自動延長しない。提出後の利用者による最初の訓練設定は32曲線/288 Training Steps/Validation8曲線ごとを上限付き候補として提示するが、改善を保証しない。Loss/最新重みへ収束を演出せず、greedy開発に基づくbestを保存する。

探索回数は9→21→31/72点へ増え、候補の新規IDも増えたが、各joint条件の現在Anchor比の両軸改善候補数は47/96で同じだった。Scorerの同一入力でのgreedy採択/順位正答数は初期Scorerから変わらず、候補生成側の変化と採点側の獲得を同一視できない。高epsilonの8曲線結果を長期能力の否定とは扱わないが、期限内の追加計算は両軸改善の証拠がある0.26へ優先配分した。

温度1.35とsigma1.5は固定重み3曲線の多様性診断に限定。温度変更でPrune集合7/7探索点・最終Plan13/27点、sigma変更でPrune連続量7/7・Prune集合5/27・最終Plan5/27点が変わった。初期greedy27点は完全一致。固定対照の改善・悪化をNetwork学習とは数えない。幅設定の長期優位も結論しない。

## 14. 保存・図・検証

新規Runは設定可能なLOG_ROOT配下の `YYYYMMDD/MyNet_train/HHMMSS` をJST実時刻で作成する。resumeは同じ絶対Runを使い、設定/Backend/source guardを保つ。別Runは混在させない。参照分布の継承キーは絶対入力パスを含むため、Runの移動による無条件再開はサポートしない。

`initial/latest/best/curve_*.pth`、Optimizer/RNG/EMA/観測参照/履歴を保存する。bestは探索なし開発D1/D2双方の初期非劣化とJ改善で選び、探索中Lossで更新しない。保存済み実測値を用いた選定規則の再生では8曲線を採用、16・0.45・0.60を不採用とした（`best_selection_replay.json`）。これは新規の訓練中Validation実行と区別する。

指定9 PNGは新規RunのEpisode完了時に原子的に更新する。横軸は実完了Training Step。全曲線Lossは1観測/Episodeであり、9個の架空PG Lossを作らない。`Episode_metrics.csv`、`Action_counts.csv`、`Module_updates.csv` と完全JSONから再描画できる。旧Runは別出力の `replot_history.py` で再描画し、元ログを破壊しない。

最新版の連続2対保存再開2の比較・旧Report44曲線2との数値同等性・実PNG・best評価・任意PLYの結果は `submission_verification.json` を正とする。初期の比較検証で絶対Runパス由来の参照キーが一致しない項目があったが、入力内容ID/qへ全27件を対応付けた値は一致。同じRun内ではrawキー/参照Tensorも不変である。比較失敗ログを隠さず保持している。

## 15. 教授の全97件・提出判定

全97項目の原文/現版頁対応を保持した最新台帳は `02_issue_plan.csv`、分類件数は `issue_counts.json`。現時点の分類は完全解決2、コード/設計実装・追加実験等14、論文修正65、外部依存/権利/第三者再現性9、著者手続き3、証拠不足4。更新で全97件が完全解決したとは報告しない。

論文68頁版PDF40–52の学習式/Algorithm1、PDF54–62の学習条件/Route8由来結果、PDF63–64の旧Amount共有結論を今回仕様へ合わせる必要がある。各式/図/表の最小対応は `THESIS_ACTIONS.md` と個別台帳に記した。旧78頁版の表/図の出所、祖先モデルの全学習履歴、データ/重みの配布権利、大学の申告/類似度検査は未確認/著者作業のまま残す。

**研究室環境向けの提出用コード**は、最新版統合検証がすべて通った範囲で提出可能。**正式hybrid長期訓練は条件付きGO**とし、GPU割当・最新hybrid18条件の適格性が未完のまま無条件GOにしない。第三者の任意環境での完全再現は未達である。No.74の資産側絶対パス、No.75/79の外部導入/権利は、ログ根の設定可能化やソースbundle作成だけでは完全解決していない。

32曲線のCPU条件付き見積もりは学習約3.92h＋定期開発約3.54h＋過去のcold初期評価を含め約8.63h、競合/モデル読込等へ余裕を持たせ約9–13h。CPU測定からhybrid時間を捏造しない。実測・cache条件・p95/RSSは `submission_timing.json`。32曲線・−5%・複数seed・新規hybrid・独立Testの達成は未確認である。

開始/再開/Validation/best評価/任意PLY/プロットの実装済みCLIは `SUBMISSION_README.md`。正式長期訓練は自動開始していない。Root READMEとソース提出bundleを追加し、既存の実験/重み/キャッシュ/Git履歴を削除・上書き・Pushしていない。
