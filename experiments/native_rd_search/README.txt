Native SR-count RDO 独立実験（2026-12-04）
=========================================

既存の訓練Routeを変更せず、凍結42.pthの元PlanからPrune100を生成し、
Native decoderの入力 (ordered X2, N0, N1) を品質整合RDOで最適化する。
新規学習なし。Network単独の推論性能とは区別する。

主な処理
  Original GT → vで一度量子化 → 元42.pthの全Plan → 合法Prune subset
  → 固定X2でN1を5通り、各N1のNative最終classifierからN0を7通り比較
  → 元GT基準MPEG D1/D2と、GT9点曲線への同品質レート差で候補を絞る
  → 上位2候補を合法X0 Add/Pruneへ実現 → Actual再符号化・復号・MPEG
  → 無編集/Prune/確認済み候補から選択
  → 全9点の実測候補を協調選択（端点固定、最大3 sweep）
  → main + 既存584bit sideだけをNative decoderで復元

主方式: Curve_RDO。局所worst-Delta選択は補助比較として保存する。
全9点: 1 / 1.25 / 1.5 / 1.75 / 2 / 2.25 / 2.5 / 3 / 4
AE=0, SR=2。Original GT点数が両bppの分母。
D1/D2はOriginal GTとの最終復号品質。peak1023。
GT法線はOpen3D KNN16+MST、float32。公式CTC法線ではない。

固定設定
  frozen_rule_iofixed.json が実行用。
  最初の frozen_rule.json はASCIIをbinary専用Codec readerへ渡して停止した版。
  その時点の成功Test符号化・PSNRはいずれも0。失敗ログは削除していない。
  I/O修正はCodec転送用binary PLYだけ。Networkの元ASCII PLY hashは保持する。
  全4Testで座標・順序の完全一致を検証済み。
  コード・重み・Validation根拠・事前宣言Test監査のhashを起動時に確認する。

実行例（myNetをcwdとする。独立Testは設計変更に使わない）

  CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  /home/maejima/miniconda3/envs/myOA/bin/python -B experiments/native_rd_search/run_final.py \
    --rule experiments/native_rd_search/frozen_rule_iofixed.json \
    --split test \
    --exposure /data/maejima/log/independent_experiments/native_rd_search_20261204_exposure/audit.json \
    --frame-index 0 \
    --output /data/maejima/log/independent_experiments/native_rd_reproduction_$(date +%Y%m%d_%H%M%S)

frame-index: 0 longdress1308 / 1 loot1257 / 2 redandblack1707 / 3 soldier0793。
同じoutputを再開する場合だけ --resume。既存ログは排他作成で保護する。
未知Testでは外部Plan/SR候補cacheを受け付けない。
CPU8thread/worker。Native Pythonは sparsepcgc 環境を使用する。
GPUは使わない。Nativeモデルは各resident worker内で一度だけ読み込む。

出力
  completed.json: 局所RDO、全9点のActual、全候補の保存先、計測回数。
  final_completed.json: 主方式Curve_RDOの全9点。元completedは保持する。
  results/<frame>/<v>/prune/: 元NNの全Plan capture、合法Prune、実stream。
  results/<frame>/<v>/finalist_*/: 合法X0編集、実stream、実復号、MPEG原文。
  results/<frame>/<v>/direct_candidates.json: SR直接評価。Actualと混同しない。
  final_curve_*.json: 選択したstream、9点協調選択の変更履歴と積分区間。

Decoder単独（GT、42.pth、Plan、Replayは不要）
  python -B experiments/native_rd_search/decode.py \
    --main 選択済みoccupancy.bin --side 選択済みgeometry.side.bin --output 新規出力先
Native重みはEncoderと同じものを共有する。
sideにv・原点・N0/N1が含まれるため、候補IDの追加伝送は不要。

集計
  analyze.py --roots 完了した各run --curve-rdo --output 新規出力先
  Validationは2frame、Testは4frameの全9点が揃わないと最終平均を出さない。
  Excel、全RD点CSV、Akima/PCHIP別BD・積分範囲・警告、RD図を保存する。

診断用
  pilot.py/refine.py: 元PruneのSR cardinalityと品質の関係。
  coarse.py: 復号GT被覆寄与に基づくX2 Prune / SOPA空セルAddのActual比較。
  combined.py: X2品質編集やN1下限拡張の有限点比較。
  rate_seed.py: 凍結42.pth Add/Prune（Adjust0）からのSR点数RDO。
  hypothesis_tables.py: 直接SRと物理符号化を分けたExcel/CSV。
  test_rdo.py: count合法性、外挿拒否、既知BD、9点/端点保存の単体テスト。

これらの診断を通常推論や学習によって獲得した性能として扱わない。
既存4フレーム1343/1292/1742/0828は新Testには使用しない。
新Testも同じ4系列内の未使用frameであり、未知系列ではない。
過去全利用歴やNative codecの事前学習データまで非露出を保証するものではない。
