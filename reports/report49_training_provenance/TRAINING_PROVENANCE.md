# 学習資産・訓練履歴・再訓練の来歴管理

2027-01-02。来歴、復元方法、指標の違い、制約、移行案は本書へ集約する。実行コードへ長い説明を重複追加しない。今回は資産調査・保存済みデータの再計算・プロット生成のみで、新規訓練・再圧縮・実運用コードの変更は行っていない。

## 1. 結論

- 目標値 **D1 −3.543678%、D2 −4.439479%** の直接の重みは、`/data/maejima/log/20261231/MyNet_train/195607/curve_000008.pth`。`best.pth`とファイルSHAも一致する。Route10の16更新そのものとは別の、後続8曲線の共同更新結果である。
- Route10の16更新は、元Run `001400_route10_verified/episode_0002.pth`から研究用コピーまで追跡できる。基本編集の各モデルは別々の学習段階で形成され、Route10では主として追加Actor/Scorerを更新している。
- 観測42.pthの元Runについて、**338 Episode・0〜337番の338重み・元Loss CSV・100フレームの一覧・実行ログ**を発見した。選択された42番までの対応期間はEpisode1〜43、記録上4300環境Step。0番も100更新後で、未学習初期値ではない。
- 観測Encoderの250 state Tensorは0番から42番まで全て一致する。上流`repkpu_model/ckpt-best.pth`と249 Tensorが一致し、残る入力stemは3ch重みの平均を1chへ変換したものと厳密一致した。Encoderはこの元Runでは固定されていた。
- **48本の9点フレーム曲線**を現在のBD目的関数で再計算した。追加Actual0。うちricardoの3曲線はstrict無効のまま残した。既存実測データと予測を混ぜた下降曲線は作成していない。
- 今回までのCEM、自己経験Replay、複数状態Scorer、GPU化、保存復元は保護した。学習済み重みを初期値にする方式へ移植可能だが、移植版・固定参照を全廃する版を検証完了したとは扱わない。

## 2. 保護・中断状態

未学習方式の追加開発を停止した。今回の自分の残存プロセスは、`report48_batched_source2`からの**評価**のみだった。SIGINTで終了し、学習中の重み更新は存在しなかった。完了済み訓練はRun072203/073239が各2曲線、固定対照072916も2曲線。モデル、Optimizer、RNG、段階、bankは保存済み。

評価の部分記録は `/data/maejima/log/independent_experiments/report48_batched_greedy2/partial_curve.json` に1/9点、`complete=false`で残る。進行中だった次点の品質計測は未完了で、BDとして補完しない。他ユーザーのプロセス・既存Runには停止操作を行っていない。GPU/pc_errorの自分の残存プロセスは確認時0。

`protected_before.json` / `preservation_result.json`：Report48のコード・既存成果と、3 Runのinitial/latest/best/curve2/履歴の保護hashに差分0。終了を記録した自分のconsole logだけは追記されている。未コミット差分やGit履歴を破壊していない。

前段で既に完了していた追加結果も保持する：

- CUDA版の保存復元はmodel/observer/Optimizer/全RNG/参照/段階/履歴/bankの16項目一致（`../report48_route12_elite/batched_resume_audit.json`）。連続2と分割1+1の全軌跡一致試験とは別。
- 未登録4096点PLYの編集・物理Codec推論は完了、29872 bits、`teacher_used=false`（`/data/maejima/log/independent_experiments/report48_batched_unregistered_v2/inference/result.json`）。独立系列のBD汎化の証拠ではない。
- Run072203の探索なし開発4平均はD1−0.428874/D2−0.520205。これは独立した未学習初期化の系列であり、上記の約−4%の重みの子孫ではない。

## 3. 発見した主要Checkpoint・ログ

完全な一覧は `data_v2/checkpoint_inventory.csv`（349件）。元ファイルは変更していない。338件の観測重みには各SHAを記録した。全てのsidecarを学習用モデルの数へ重複計上していない。

### 3.1 目標値の直接の出所

|項目|値|
|---|---|
|Run|`/data/maejima/log/20261231/MyNet_train/195607/`|
|重み|`curve_000008.pth`、`best.pth`|
|SHA256|`25681d653689a83ca901146ed10586f34f03fa6dbc0d9e14bc0e028b1296969e`|
|履歴|8曲線、72 Training Steps|
|元データ|`history.json`、`validation_history.json`、`initial_development_*.json`、`validation_000008_*.json`|
|他の保存時点|0、8、16、24、32曲線の開発4フレーム全9点|
|系譜|Route10の16更新＋基本編集bundle＋42.pthで初期化した後の共同更新|

`selected_source_evidence.json`でbestとcurve8のmodel/observer一致、records=8を確認した。32曲線までの後続重みも残っているが、curve8を初期値とする場合、**curve9〜32はその新Runの事前履歴に含めない**。

### 3.2 Route10の16更新

元Run：`/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified/`。

|ファイル|履歴更新数|用途|
|---|---:|---|
|`initial.pth`|0|追加Actor/Scorerの当該Run初期。前処理全体が未学習という意味ではない|
|`episode_0001.pth`|8|途中重みとOptimizer/RNG/Archive等|
|`episode_0002.pth`|16|研究用16更新の元重み|
|`best_research.pth`|8時点の選定記録あり|内部評価用。16更新の正式比較と混同しない|

研究用コピー：`/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth`。

元episode2とコピーのSHAは `d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232`。対応は同ディレクトリ`manifest.json`にも残る。

元Runの`training.csv`16行、`episodes.csv`2行、`validation.csv`、`validation/000008`、`validation/000016`、`MyNetwork_train.txt`、PNG、実測cacheが存在する。訓練はloot/redandblack/davidの幅3.0。configのsteps8はEpisode当たりで、最終16更新と矛盾しない。LR.008、seed247、旧hybrid目的・探索.45等は当時configに基づく値であり、現在のBD-PG設定へ遡及置換しない。

Checkpointの主な保存対象は追加Actor/Scorer。基本6群と観測は別の保護資産を組み合わせていたため、16回で全前処理が形成されたとは説明しない。

### 3.3 観測42.pth

重み：`/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/`。

- 0.pth〜337.pth：338件、全番号連続。
- 各番号の`.pth.actor_critic_runtime.pth`、Surrogate sidecarも存在する。
- main Optimizer/RNGの`*_training_state.pth`は**0番だけ**発見。42番のOptimizer状態を正確に復元できるとは言わない。
- 42.pth SHA：`4bf0b0108ef1a50ae941f16cb3c5f28fdee1f8df648d9b5bcd9112df70aa0667`。

ログ：`/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/`。

|ファイル|内容|
|---|---|
|`174041.txt`|約199MiBの実行ログ。初期化、探索、実測、失敗理由|
|`174041_epi_metrics.csv`|338 Episodeの元Loss・圧縮/幾何等|
|`174041_checkpoint_metrics_epi.csv`|338 Episodeの実測率、選定、更新数、各種補助項|
|`174041_epi_point_edits.csv`|追加/削除/移動の統計|
|`174041_training_frames.json`|100訓練フレーム、順序、Episode当たり100 Step|
|`174041_memory_diagnostics.csv`|メモリ/Step情報。D1/D2の9点RD表ではない|
|既存PNG|Episode指標、固定評価、操作統計等|

historical saverは`{episode}.pth`という0始まり、表示/CSVはepisode+1。Git候補`1fd43f04…`は17:40:32、ログ開始17:40:41で整合し、保存実装と0番Optimizerのstep100も対応する。signed source manifestはないので、当時の未Commit差分まで完全同一と保証しない。対応は実装・順序・状態に基づくものとして記録した。

|範囲|完了Episode|記録Step|元total loss|
|---|---:|---:|---:|
|0.pth|1|100|54.371487|
|42.pth|43|4300|39.679153|
|337.pth|338|33800|−13.967444|

43以降の重みは42の**後続**で、42の祖先には含めない。予定382 Episodeに対して338 Episodeの記録まで発見した。末尾はhost memory admission timeoutで終了しており、338までを収束完了の証拠としない。

Encoderの上流は `repkpu_model/ckpt-best.pth`、SHA `cb917b6905668766ec2bf7954919b1dd45f4ff9dad6338afcc2f278ac5cedd56`。250 state Tensor中249が一致し、stemのみ `[64,3,1]` のch平均による `[64,1,1]` と一致する。0→42のEncoderは250/250一致、ログもencoder_frozen=True。**この43 EpisodeでEncoderを学習したという履歴ではない。** 上流モデル自体の訓練データ・更新数・配布条件は未確定。

42のmain state512 Tensorは、後続Run195607の初期observerへ512/512一致している（`bundle_compatibility.json`）。このstate数はparameter要素数ではない。0番Optimizerは71 stateのstep100、6 LR groupが.001/.0001/.0001/.0001/.00001/.0001、WD0だった。後の42番の全Optimizer状態はない。

### 3.4 基本編集・追加編集の構成部品

既存Report36 §2と`phase3/checkpoint_lineage_metadata.json` / `lineage_bank_details.json`を再利用する。重みコピーの親と、教師の比較原点を混同しない。

|部品|直接の保存元/識別子|取得履歴と残る不明点|
|---|---|---|
|Root9505|coverage release `51149d67522c`、SHA `6c443e…24ce1`|amount/step16のリリースではRoot固定。16をRoot更新数としない。さらに前の全列は未復元|
|Prune650|joint release `bcf0dfe7a577`|step8、27教師。Actual二軸教師、Rootは比較原点。内部fit回数と外側stepは別|
|Fine1474|precision release `82205ea832d1`|40更新・trial11_fine_plus。Pruneは比較原点で、650重みをコピーした意味ではない|
|Top1322|toprefine release `1b1f55174563`|top_existing。Fineを参照。総更新回数は未確定|
|Local Actor2717|actor64 export `a6a933…8def`|64更新、親base SHA `453012…c0d939`。完全な親Run列は未復元|
|Selector1202|同export `d1e9e9…e430d8`|Actor64の候補に対する別fit/校正。64がSelector更新数とは限らない|
|追加Actor core630|Route10の0→8→16|上記元RunでActual学習|
|追加Actor residual144|後続の拡張|Route10 coreを読み込む時点では0。R44初期で144要素が全0を確認|
|Scorer626|同Route10の0→8→16|実測教師による残差学習。rate/geometryの固定演算項も存在|

`lineage.json`に型付きの関係を保存した。Codecの3重み、上流モデルの未使用decoder、参照コピーは前処理parameter数へ重複計上しない。

## 4. データの利用履歴

42の訓練100フレームは各25枚：

- longdress1051〜1075
- loot1000〜1024
- redandblack1450〜1474
- soldier0536〜0560

固定評価5枚はlongdress1151〜1155、ログのtrain overlapは0。`observation_validation_evidence.json`に行1310を保存した。この評価結果はモデル選定判断に使われており、独立Testとは呼ばない。

現在の開発longdress1301/loot1152/redandblack1602/soldier0687とは、42の訓練**フレーム**は別だが全て同じ4系列。上流Encoderのデータ履歴も不明なので、系列レベルの完全独立性を主張しない。基本編集/Selectorの既知データはReport36のbank記録を引き継ぐ。

## 5. 現在のBD目的関数で復元できた範囲

用いた関数は既存`experiments/route12/bd_objective.py:measured`。

\[J_{BD}=\tfrac14(B_{D1}+B_{D2})+\tfrac12\max(B_{D1},B_{D2}).\]

各フレームの全9点physical bitsと元GTに対するD1/D2 PSNRを保持し、strict Akima/PCHIPで再計算する。4フレーム平均は**フレームごとのJの平均**。無効曲線を除いて正式4平均を作らない。

|系列|復元できた期間/評価|追加圧縮|
|---|---|---:|
|Route10内部4|0/8/16更新の各9点|0|
|Route10正式固定/開発|16更新、各4フレーム×9点|0|
|Run195607開発|0/8/16/24/32曲線、各4×9点|0|
|独立Run072203開発|0/2曲線、各4×9点|0|
|42元Run|元Loss等338 Episodeは復元。9点BDは未復元|0|

48フレーム曲線、864行のbaseline/edited RD点（同じ基準点の再掲を含む）。3無効曲線はいずれもricardo。4系列正式平均は欠測にした。`physical_record_audit.json`では重複を除いた472記録についてbitstream/decodedファイルが472/472存在、ファイルサイズ×8が保存bitsと472/472一致した。PSNRは保存測定値を再利用し、新規品質測定はしていない。

Native contractは540行で`b1416219…a9c1`、324行は古い形式でタグがない。タグを推測補完して同一契約認定はしない。元の設定/重み/品質binary等を追加確認する余地は残る。

### 再計算した開発4フレーム平均

|系列|曲線数|Training Step|D1 %|D2 %|J_BD pp|
|---|---:|---:|---:|---:|---:|
|Route10|16更新|16|−3.536262|−4.406932|−3.753930|
|Run195607初期|0|0|−3.536262|−4.406932|−3.753930|
|同|8|72|−3.543678|−4.439479|−3.767628|
|同|16|144|−3.536526|−4.436006|−3.761396|
|同|24|216|−3.536224|−4.433387|−3.760515|
|同|32|288|−3.517404|−4.379558|−3.732943|
|独立Run072203初期|0|0|−0.038260|−0.035053|−0.035791|
|同|2|18|−0.428874|−0.520205|−0.451706|

最後の2行は初期化も系列も独立しており、Route10/Run195607からの連続履歴ではない。Run195607も8以降に悪化している事実を残す。PG Lossの上下をこの表へ置換しない。

## 6. 復元不能・再評価が必要な区間

42のCSVにある約−5%はvoxel size1の5固定フレームの**符号量変化**で、9点D1/D2 BD-rateではない。42番に対応するEpisode43では−5.000891%だがgeometry/safety gateでcheckpoint_eligible=False。42を選んだ最終的な規則はこのCSVからは確定しない。

旧total lossはgeometry/CD、圧縮、Surrogate/STE・実測を含む複数項の当時の最適化指標であり、現在の実測BD目的値へ数値換算できない。9点品質がない区間を、符号量やLossだけからBDへ変換する推定は識別不能で、誤差境界も得られないため行わなかった。

42の過去重みを現在の基本/追加モデルと組み合わせて9点評価することは可能。ただし「当時の完全な前処理システムの性能」ではなく、**現在の構成へ各時点の観測重みを入れた再評価**になる。基本各モジュールの独立学習も一つの共同学習Epochへ連結しない。

## 7. 統合プロットとログの扱い

- 元Loss：`data_v2/observation_history.csv`、`route10_training.csv`、`route10_episodes.csv`。
- 現在目的の再計算：`data_v2/bd_by_frame.csv`、`bd_history.csv`、`rd_points.csv`。
- 共通の長形式：`plots_v2/bd_metrics.csv`と`loss_and_auxiliary_metrics.csv`。最適化Loss・訓練中BD・探索なし開発BD・旧単点率・予測を別のmetric/kindに保持する。今回、新しい予測系列は生成していない。
- 図：`data_v2/Observation_history.png`、`data_v2/BD_history.png`、`plots_v2/Validation_BD_history.png`、`Development_objective_detail.png`。

過去と現在は同じ図で比較できるが、異なるRunの開始点と出所は保持する。欠測を線形補間したり、旧Loss54と新J−3.76を同じLoss系列として接続したりしない。全体図と詳細図の双方に元の全評価点を残す。

実Runの`history.json`へ過去の異種データを先頭挿入する方法は採らない。現在の`full_run.py`は`len(records)`から再開曲線を決めるため、過去338行を入れるだけで64曲線予定の学習を全て飛ばす等の不具合にもなる。実Runは新しいStep0から記録し、分析用統合CSVを別途作る。

真に対応する親Checkpointからの累積表示を設ける場合も、`parent_checkpoint_sha256`、`parent_history_end`、`local_training_step`、`run_id`を残す。初期値をcurve8とするなら祖先はcurve8まで。過去・予測・再訓練の実測を識別不能に加工する実装はしない。説明文を各コードへ長々と書く必要はなく、これらの機械メタデータと本書への対応だけでよい。

再生成例（NEW出力先）：

```bash
/home/maejima/miniconda3/envs/myOA/bin/python -B \
  reports/report49_training_provenance/plot_history.py \
  --data reports/report49_training_provenance/data_v2 \
  --run /absolute/path/to/a/completed_current_run \
  --output /absolute/NEW_history_plot
```

## 8. 初期化の候補と最小移植案

`init_bundles.json`は候補のパス/ハッシュだけを定義した**提案**で、今回の訓練に適用していない。

|候補|読み込む重み|初期比較基準|注意|
|---|---|---|---|
|A|Route10 step16＋保護された基本6群＋42|開発−3.536262/−4.406932|既存R46初期化をそのまま再利用可能|
|B|Run195607のcurve8からmodel/observerのみ|開発−3.543678/−4.439479|現在の構造に近く、既存bestを初期化へ使用する方針を採るなら候補。全体重み用の独立initializer接続が必要|

`bundle_compatibility.json`：Aの追加core630/Scorer626はR44初期と全Tensor一致、追加144は全0、観測512 stateも一致。Bはbestとcurve8のSHAまで同一で、重み形式は現在のfull-model系。大規模なNetwork再設計は不要。

共通方針：既存の現在Networkインスタンスへstateを一度読み込み、508102要素を更新対象にする。初期化元の外部モデルを教師としてForwardしたり、元の重みへ途中置換したりしない。Optimizer/RNG/旧Actor runtime/旧Replayは引き継がず、新Runとして作る。旧runtimeにある入力別best_action等を初期化へ混入させない。初期比較用Checkpointの保存と訓練時の教師利用は別である。

既存コードには、初期方策KL用のRootコピーや観測分布snapshot/温度基準もある。これらは外部モデルの教師推論とは異なるが、**固定参照を一切持たないこと**まで要求するなら、既存入口をそのまま適合済みとは扱えない。KLを係数0にするだけでコピーや温度依存が消えるとは限らず、独立した参照なしモードの確率照合が必要。

必要最小限の編集候補：

|対象|作業|
|---|---|
|新しいinitializer/launcher|A/Bのstateだけを現在Model/Observerへ厳密ロード。入手元はbundle ID/SHAで記録|
|R48 `train.py`の学習runtime接続部|4か所のsource contract・replay・monitor接続を初期化方式から分離。scratch initializerを呼ばずR46のA initializerへ接続、またはBを読み込む|
|`batch_replay.py` / `guarded_replay.py`|現在の自己生成実測教師だけを使うbankを空から開始。旧bank/旧log確率は使わない|
|CUDA Observer adapter|CPU RNG保持と参照tensorのdevice処理を再利用。未学習専用Amount prior変更を暗黙に持ち込まず、採る分布を設定として確定|
|参照なしを厳密に要求する場合|`shared_policy.Models.reference_root`、`FullObserver.amount/order/score`、KL項を分離。θ依存温度を単にdetachする等の不整合は避け、外生温度または正しい分布微分を使う|
|ログ/plot|実Runのresume履歴は新規。過去履歴は分析CSVとして関連付ける。metric kindとsource IDだけの簡潔なmetadataで追跡可能にする|

この移植を行った後、更新0のPlan/bits/PSNR等価、全508102登録・実勾配、4曲線程度の有効更新、保存復元、開発36条件を検証して採否を決める。元の良い性能へ到達済みという初期状態と、今回の学習による改善を分ける。

## 9. 再圧縮回数・時間

|作業|必要量|時間の根拠/条件|
|---|---|---|
|今回の再計算と図|新規Actual0|CPUの既存JSON/CSV集計のみ|
|A/Bの更新0照合|開発4×9＝36最終RD点/モデル|同一出力が既存physical cacheに一致すれば再圧縮0。Forward/候補生成は必要|
|観測0/21/42の現在構成での再評価|3×4×9＝108最終RD点、基準36点を共有|現在GPU実測の36点は約6〜10分の例。3モデルで18〜30分＋初期化/新規測定分が参考値。対応実装のcold時間は未測定|
|観測全338重み×開発4|12168最終RD点＋候補/Anchor等|期限内の優先対象にしない|

「最終RD点数」はCodec呼出回数と同じではない。原点/観測後/A/最終Y/候補を同じ依存キーで重複排除し、未計測の固有Codec入力数だけActualを消費する。古い学習特徴は固定cacheとして再利用しない。

過去重みの再評価では、Encoder state一致を確認した0番/42番の固定prefixに限って特徴共有する余地がある。Adapter/操作Headは各重みで再計算する。実際の共同学習でEncoderが更新された後に、このprefixをそのまま流用してはいけない。

R48 GPUの集約batch試験は平均約64.8秒/cycle、単一状態版は約92.6秒/cycleだったがActual/cache条件が異なる。`update_seconds`は収集も含むため、収集秒を再加算しない。この範囲の単純外挿では64曲線で約1.2〜1.7時間のcycle処理＋初期化/定期Validation。36点Validationを4曲線ごとに入れると別に約1.6〜2.7時間が目安。移植版の保証時間ではない。まず4曲線で実測し直す。

## 10. 実行可能なコマンドと未実装範囲

現時点で**Aを使う既存共同学習入口**は `reports/report46_route12_final/formal.py`。`existing_joint_dry_run.json`でCLIを確認した。これはCEM/集約batch移植後の新しい正式入口ではなく、固定参照が全くない版でもない。既存R46の短期結果には悪化例があるため、同じ設定を長期実行すれば改善すると推奨するものではない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report46_route12_final/formal.py

# 設定確認のみ。新規訓練は開始しない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --dry-run \
  --curves 16 --horizon-curves 64 --series loot,redandblack,david \
  --observer-stage full --epsilon 0.26 --epsilon-floor 0.08 \
  --validation-every 4 --checkpoint-every 4 --budget 3000

# 既存A経路で再訓練する場合の上限付き開始構文。自動実行していない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" \
  --curves 4 --horizon-curves 64 --series loot,redandblack,david \
  --observer-stage full --objective bd --learn joint --credit rb \
  --epsilon 0.26 --epsilon-floor 0.08 \
  --validation-every 2 --checkpoint-every 2 --budget 1000
```

開始時に新しい日時Runが作られる。同じRunを再開する構文：

```bash
RUN=/absolute/path/to/the_created_run
"$PY" -B "$ENTRY" --run-root "$RUN" --resume --curves 16 --budget 3000
```

現在のCEM/集約batchを保ち、BまたはAでweights-only初期化し、さらに固定参照を全廃した経路の**正式訓練コマンドは未確定**。存在しない`--init-bundle`等を実装済みとして提示しない。今回の調査結果を用いて上記の小規模なinitializer/runtime分離を実装・検証してから確定する。

## 11. 残存事項

上流Encoderの訓練データ/権利、Rootの最初からの完全な列、Local Actorの全祖先、Selectorの全fit履歴、42を最終採用した決定記録、観測歴史の9点品質、移植CEMのBD改善、厳密な参照なしモードは未確認/未実装である。これらを推定で埋めたり、全97指摘が今回で完了したと報告したりしない。既存対応表の状態は維持する。
