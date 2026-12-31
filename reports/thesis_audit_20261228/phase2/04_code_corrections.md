# コード修正計画（編集は未実施）

P0はまず論文/結果の整合であり、Network変更と混同しない。詳細な原指摘との関係は02共通問題ID。

|優先・ID|番号|ファイル/関数|具体的な将来対応|互換・訓練/推論・時間・性能|
|P0 P01/P02|C1–4/No1–6/24|Run manifest、shared_run.checkpoint、評価出力|採用設計・source SHA・checkpoint SHA・split hash・図CSVを一意記録。論文だけなら手動manifestでも可|既存重み/更新式を変えない。記録I/Oだけ。再訓練不要|
|P1 P09 入力|No80|shared_run.names_for/result_row、planning_input.Corpus.state_from、shared_input.Corpus|登録制限の明記で提出対応可能。任意PLY主張を維持する場合のみentry adapterを追加。origin/voxel/peak/点数/コンテンツIDを引数化|重み維持。元入力の量子化・集合/stream回帰が必要|
|P1 P09 純推論|No80/22|state_fromのnative_curve呼出、result_rowのoutcome、Environment.quality|Actor/Scorer選択に不要なOriginal9点RD・法線・MPEG評価をtraining/evaluate側へ分離。Native bits/SR代理は残す|推論へGT品質を戻さない。feature/順位/Plan/stream一致を確認後のみ採用。学習の評価基準は変えない|
|P1 P09 パス|No74–76|route9_online.foundation、route9_allseries.baseline、shared_run.ORIGINAL/worker/metric定数|既定を現環境パスにし、config/CLIから根を差し替える。モデルファイルhash検査は維持|Checkpoint形式変更不要。旧コマンド回帰、誤重みをロードしない検査が必要|
|P1 P09 公開|No72–79|repo README/LICENSE/環境例/manifest|二つの環境、取得先、非配布重み、評価CSV所在を記載。公開用キャッシュ除外リストを準備|サーバ実験データは削除しない。配布許諾不明をMIT等に推定しない|
|P2 条件付きリスク|C3/No2|counterfactual.update/select|実装バグと断定しない。Iの外/Keep/第二候補・固定Scorerとの目的差を明記し、まず固定条件でRegret/候補品質を評価|有限部分集合最適化の制限。PGへ戻す必要性は未証明|
|P3 学習対象拡張|C3–6/No1/18/21|shared_runのlearn/cf_learn、Optimizer群|Aが適切な学習でも改善不足と確認された場合にだけ、Scorer等の一要素を追加して比較|現在4000は正式基準未達。未知の性能/時間は予測値と明記。旧最良を維持|

## 任意PLYの依存関係

names_forは登録split/seriesだけを受ける。state_fromは推論でもnative_curve(name)を呼び、result_rowは選択後のActual outcomeを求める。したがって「選択にGT品質を使わない」と「実行時に法線/9点RDの準備が要らない」は同じではない。入力点群自身の幾何を参照することは外部の正解Plan参照ではない。

新adapter案の仕様（未実装）：`python train.py --test_route 12 --mode infer-ply --input PLY --voxel Q --origin x y z --peak R --checkpoint CKPT --output DIR`。これは現在通るコマンドとして案内しない。元NN/固定prior/grammarを維持し、登録名依存だけを除く。

## 依存Networkの不足分調査

一次のfirst/secondパラメータ表を再集計していない。追加でprotected観測42と外部Codecのstate_dict形状・SHAをdependency_checkpoint_inventory.jsonに保存。観測627325、SOPA1251217、SR209921、AE1499009は**bufferを含むstate Tensor数**であり、そのままParameter数と呼ばない。既存資料の観測Network全Parameter625792との違いもこの区別が必要。学習管理表とは別の観測Networkを二重計上しない。

AE重みが保存されていることはAE0で実行されたことを意味しない。AEは現実行のactive総数へ足さない。SparsePCGCの正確な全Parameter（buffer除外）のクラス実体集計と祖先42の全学習履歴は未完了として07へ残す。今回はモデルを実行・変更していない。

## 環境・権利の差分

myOAはPython3.8.18/Torch1.11.0+cu113、NumPy1.23.5/SciPy1.8.1/Matplotlib3.7.5/Pillow9.0.1/Open3D0.17.0。MinkowskiEngineはmyOAのdistribution metadataでは見つからず、Native別環境である。protected/native_contract.jsonではNative Torch1.10.0+cu113。単一requirementsだけで両方を再現できるとしない。

GitルートはmyNet。親MasterExのrequirementsとSparsePCGCのLICENSEは存在するが、MyNet直下のREADME/LICENSE/requirementsは今回の限定確認では存在しなかった。追加のpublic_tree_inventory.jsonで現在追跡作業木約35.55GiB、ゼロ長1550件、ルートの空引数名7件を確認した。元報告の17GBを現在値としては使わない。空stderrやパッケージinitまで一括削除せず、公開用artifact除外とサーバ保管を分ける。第三者コード/重みの権利確認を完了したとは扱わない。

観測Networkの既存設計記録625792 Parameter（既存shared設計資料）と、今回確認した627325 state要素は同一分類ではない。両数を加算しない。今回の値をEncoder単体のParameter総数とも説明しない。
