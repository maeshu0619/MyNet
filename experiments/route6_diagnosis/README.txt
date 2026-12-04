Route6 最終切り分け・固定方式比較監査
=================================
学習、Network編集、損失追加、長期訓練は行わない。
本ディレクトリの独立コードだけを追加する。既存Route/Codec/ckpt/ログを変更しない。

固定した比較
  AE0/SR2、CPU8thread、Native/正常なMPEG/GT法線/584bit side形式は既存Route6と同じ。
  42.pthを元のNetworkクラスへ厳密ロードする。
  量子化後のGTから全操作Planを生成し、既存composeでPrune100%を抽出する。
  操作予算の再配分、別Prune Whereの再推論は行わない。
  Validation18点では生成した全操作の座標集合が既存CPU対照と一致することを確認する。
  Testは既存の1343/1292/1742/0828・9点。同じTestの固定比較監査であり、新規独立Testではない。

主Actual runner（myNetディレクトリから）
  CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    /home/maejima/miniconda3/envs/myOA/bin/python -B experiments/route6_diagnosis/run.py \
    --output /data/maejima/log/independent_experiments/NEW_UNIQUE_DIRECTORY
  中断から再開する場合だけ --resume を追加。同じprotocolが必須。
  既に完了している出力を--resumeしてもActualを再実行しない。
  GT/法線/GT Native観測は既存結果をread-only参照し、NN用観測の隣接cacheは新ディレクトリへ隔離する。

保存結果の構造監査（Actual終了後）
  python -B experiments/route6_diagnosis/audit_saved.py --actual /ACTUAL_ROOT --output /NEW_STRUCTURE_ROOT
  X2は集合、N0/N1は保存される点数として比較する。delta_N2=0だけでは同値としない。
  X2不変でも単一Add/PruneはN0を変えるので、decoder不可視とは呼ばない。
  全PlanのNative side counts、GT/MINE実復号集合、旧全操作の即時/leave-one-out変化を別々に記録する。

復号入力同値の対照（Validation2frameのみ、追加Actual2件）
  CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    /home/maejima/miniconda3/envs/myOA/bin/python -B experiments/route6_diagnosis/null_control.py \
    --actual /ACTUAL_ROOT --output /NEW_NULL_ROOT
  旧全操作PlanからX2/N0/N1不変のAdjustを取り消す。新位置は作らず、Add/Pruneへ合法に分解する。
  同値候補を構造だけで選び、bits/復号結果をActualで確認する。通常推論の性能とはしない。

集計・Oracle
  python -B experiments/route6_diagnosis/analyze.py --actual /ACTUAL_ROOT --output /NEW_ANALYSIS_ROOT
  --validation-only はValidationだけの中間集計。
  NoEdit/Prune100/Route6/All42の4候補×9点=4^9通りを各Validation frameで全列挙。
  全9点を必須とし、非単調な組合せは曲線全体をinvalidとする。点削除/外挿はしない。
  Akima/PCHIPのbatch積分はSciPyと照合。固定共通品質区間と標準可変共通区間を別記する。
  D1単独最良・D2単独最良・両者の悪い方を最小にする曲線を区別する。
  TestではOracle選択を行わない。候補で不足する性能をNNの能力として報告しない。

単体検査
  python -B -m unittest discover -s experiments/route6_diagnosis -p test_audit.py

成果物の場所
  実際の今回のreport/dataパスはCURRENT.txtとそのstart.jsonを参照。
  REPORT.txt、結果Excel/CSV、RD曲線、構造/勾配再集計、A～Eの判定、次の1案を保存する。
