# 提出環境と配布範囲

実行環境の実測値は `submission_environment_main.json` / `submission_environment_codec.json`。モデル・Codecソース・品質条件の署名は各Runの `sources.json` / `runtime_guard.json` / `provenance.json` / `protected/` を正とする。

|用途|環境|Python|主要依存|
|---|---|---|---|
|前処理・最適化・描画|myOA|3.8.18|Torch1.11.0+cu113、NumPy1.23.5、SciPy1.8.1、Matplotlib3.7.5、Pillow9.0.1、Open3D0.17.0|
|固定Codec worker|sparsepcgc|3.8.20|Torch1.10.0+cu113、MinkowskiEngine0.5.4、torchac0.9.3、NumPy1.23.5、SciPy1.10.1|

研究室では `/home/maejima/miniconda3/envs/myOA/bin/python` と `/home/maejima/miniconda3/envs/sparsepcgc/bin/python` を使用する。2つの環境を一つのrequirementsへ統合しない。CUDA/GPU/コンパイル環境の異なる第三者環境での再構築は未検証であり、環境不一致の再開ガードを無効化しない。

## 資産と出典

- SparsePCGCローカル本体：`/home/maejima/MasterEx/compress/octree/SparsePCGC`。同ディレクトリの `LICENSE` はMIT License / Copyright 2021 NJUVISION。ソースの記載を確認した事実であり、全学習済み重み・データの再配布許諾を意味しない。導入は同梱READMEと既存コンパイル環境に従う。
- pc_error：`/data/maejima/log/mynet_tools/pc_error_v0.13.4_release`。各測定rowにbinary SHA、法線SHA、resolution、dropdups等を保存する。バイナリの第三者配布条件は著者確認が必要。
- 観測42.pth、継承編集Checkpoint、Root/Actor/Selector等：実際のパス・SHAは各RunのprovenanceとReport36/40/43の資産履歴を参照。完全な祖先学習フレーム履歴と再配布許諾は未確認部分がある。新規の公開ダウンロードURLを捏造しない。
- 8i/MVUB：宣言済みtrain/development splitを利用する。開発4はモデル選択に使用し独立Testではない。データの取得・配布条件は利用者が原配布元と確認する。

## パス依存の対応範囲

新規ログは `--log-root` または `ROUTE12_LOG_ROOT` で設定可能。任意PLYは `--input-ply`、出力は `--output` で設定可能。

**資産側のすべての絶対パスは解消していない。** `route9_online.foundation`、`native_rd_search.pilot`、`route9_allseries.baseline`、継承モデルのJSON/Checkpoint内メタデータ等に研究室配置への依存がある。既存の署名付き資産を維持するため、この提出作業で一括置換は行わない。No.74/75/79は完全解決扱いにしない。別マシンでは同じ資産と検証可能な配置を準備し、別環境で初期18条件・保存再開を検証する必要がある。

この制限は単なる表示上のパスではない。既存の観測参照分布キーは絶対入力パス＋qを含み、q=1では元PLYのbyte hashを候補poolのseedへ使う。文字列一括置換やPLYの無条件再保存は参照対応や初期候補を変え得る。今回の保存再開は同じRunでrawキーまで保持し、別Run間の診断比較だけ内容ID/qへ対応付けた。可搬化には安定した資産ID/参照キーの移行と、同じ重み・入力byte・候補・Planの18条件回帰が必要で、未検証の移行を正式版へ混ぜていない。

`export_submission.py` はソースと資料だけを新規フォルダへ複製し、実験cache・ログ・重み・データセット・Git履歴を含めない。サーバの既存ファイルを削除しない。生成物は提出用のソースbundleであり、第三者の無条件再現や第三者資産の配布権利を保証するものではない。全資産へ根拠のないLICENSEを追加しない。
