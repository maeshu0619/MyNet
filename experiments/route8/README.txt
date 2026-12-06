Route8の既定動作はActual RD自己探索方式です（2026-12-05追加）。
  python -B train.py --test_route 8
  詳細: experiments/route8/selfplay/README.txt

以下は保護した旧蒸留方式の説明です。旧方式を実行する場合は必ず指定:
  python -B train.py --test_route 8 --route8-mode legacy
  既存run-rootのstatusも --route8-mode legacy を追加してください。
  旧蒸留用の experiments/route8/infer.py とcheckpoint形式は変更していません。

Route8: 共通Dataset Adapter + 凍結42.pth + 共同Count Policy
========================================================

構成
  Original GT (単位/原点/peakをmanifestで宣言)
    -> 一度量子化 -> 凍結42.pthのPrune100%
    -> Native ordered X2 / N0 / N1 / 基準SR classifier
    -> Route7の68次元 + 正規化した12次元の候補条件
    -> 共有48-48 MLP + 小さいD1/D2出力
    -> 共同N0/N1順位 -> 合法整数X0 Add/Prune -> Native main + 73-byte side

Route7の6,241パラメータを厳密移行し、新規720個は零初期化する。
Route8は計6,961パラメータ。成分別モードは全て学習し、joint_klは未使用96個を固定し6,865個を学習する。
Nativeと42.pthは固定。Adjustは実行しない。
初期Forward90点のtorch.equal一致はrun-root/audit/initial_verified.jsonに保存する。
品質値、Teacher順位、frame名、dataset IDをNetwork入力に含めない。

myNet cwdから
  python -B train.py --test_route 8
  python -B train.py --test_route 8 --run-root /data/.../route8_run --stage status
  --stage setup / teachers / train / validate / adapt / test / report / all
  --jobs 2 (CPU process数。共有GPUを使わない)

再開は同じrun-rootを指定する。完了済みの教師/候補/Actualを再利用する。
会話中断から独立して実行する場合:
  python -B -m experiments.route8.launch --root /data/.../route8_run --jobs 4
  launches/にPID・process開始時刻・コマンド・ログを保存する。既存processは停止しない。
  未完了のNative request/測定folderだけを.interrupted_*へ保管して再実行する。
Test凍結後に同じsplitで再学習・候補変更をしない。
大きい教師生成・Actual評価には時間がかかる。学習中の毎Step Teacher生成はしない。

未知点群のNetwork単独推論
  python -B experiments/route8/infer.py --checkpoint /data/.../best_policy.pth \
    --input UNKNOWN.ply --dataset custom --voxel-size 2 --peak 511 --output NEW_OUTPUT
  --origin x y z : 元の物理座標に戻す原点。既存sideのorigin欄へ格納。
  --measure-quality : 評価用MPEG測定。候補再選択には利用しない。
  指定しなければGT法線推定/MPEG/Teacher35候補を実行しない。
  GTとPruneの符号量/基準SR観測は推論特徴に必要。
  Decoderは保存main/sideとNative重みだけを使用し、Policy/Original GTを必要としない。
  Hybridを明示的に使う場合:
    python -B experiments/route8/infer.py --checkpoint /data/.../best_policy.pth \
      --input UNKNOWN.ply --peak 511 --mode hybrid --hybrid-k 2 \
      --voxel-sizes 1 1.25 1.5 1.75 2 2.25 2.5 3 4 --output NEW_HYBRID_OUTPUT
  HybridはOriginal GTの九点曲線と候補の実復号品質を利用するEncoder側探索。
  --hybrid-kはrun-root/selection.jsonで固定した値を指定する。

データセット共通入力
  adapter.entry(path,dataset,sequence,role,peak,base_step)
  adapter.PointCloudDataset(records) / adapter.point_loader(records)
  XYZ/範囲/単位/原点/点数/密度/重複/法線を共通処理する。
  9 RD係数 x 訓練側で固定した物理近傍間隔。Test結果でRD点を変更しない。
  custom datasetは明示manifest/adapterで追加し、Network本体に専用条件を埋め込まない。
  manifestのreuse_route7_training=falseなら旧8i教師を自動追加しない。
  単独データセットの微調整例（教師生成済みrootを指定）:
    python -B -m experiments.route8.train --root /data/.../route8_run \
      --name mvub_only --datasets MVUB --domain mixed --mode coarse --kind kl
  --datasetsで学習/Valを両方filterし、使用ドメインをcheckpointへ保存する。
  凍結42と初期Count重みは8i由来であり、外部からの完全なscratch学習ではない。
  バッチの点数可変、CPU遅延読込。実Codec観測はframe単位。
  法線なしはOriginal GT KNN16+MST。退化した面近傍はD2を偽造せずエラーにする。
  今回のメモリ適合検証範囲128～300万点。あらゆるデータの動作保証ではない。

分割と比較
  A: 8iのみ。旧8 + 非隣接4 Train、旧2 Val、新4 Test。
  B: 上記 + MVUB andrew/david/phil各2 Train、ricardo Val、sarah Test。
     UVGは学習/Valから除外し、FlowerWave/Gymnastのdataset zero-shotを測定。
  C: BからUVG BlueBackpack/ElegantDance各1で微調整、CasualSpin Val。
     Bと同じUVG Testを、方式固定後に一度評価。Cはzero-shotではない。
  人物ID/Native事前学習の非重複や全過去履歴の非露出は保証できない。
  8iは未知系列ではなくframe holdout。manifestに全source hash/roleを保存する。

学習と候補
  coarse: 35組 + NoEdit。
  unified: coarse + 凍結Route7 top1周辺の最大4 fine候補。
  候補の生成規則は学習/Val/checkpoint/推論で固定。改善/悪化の両方を保存する。
  対照: D1/D2別KL、NoEdit基準のD1/D2同品質レートHuber回帰、worst(D1,D2)を直接学ぶ単一score KL。
  joint_klでは成分Headを零固定し、単一の意思決定scoreを学ぶ。成分別予測として報告しない。
  12次元の追加特徴は、無変換と訓練のみの平均/標準偏差での標準化をActual Valで比較する。
  標準化統計24個はcheckpoint bufferであり、モデルパラメータの増設ではない。
  旧realizerが失敗したN1増加のみ、bbox内の合法親を先に抽出して補完する。
  Source7比較と初期再現は旧realizerを維持し、修復はRoute8の独立した変更として記録する。
  予測scoreの悪い方を共同選択に使う。Actual方策勾配を偽装せず教師あり学習する。
  外部GTでrate非単調がある場合、strict legacy invalidを保持する。
  全9点をそのまま積分するraw診断は別記し、strict-valid BDと混同しない。
  固定ValのNative SR+参照bitsはepoch screenのみ。最終採否はActual 9点BD。
  教師dataの支持範囲と推論時の合法性maskを混同しない。外挿しない。

推論方式
  Network: top1のみ。合法X0実現不能時だけPruneへ戻る。品質による選び直しなし。
  Hybrid: 上位k候補 + GT/PruneのActual評価。両品質の悪い方の同品質レートを最小化。
          endpoint固定・最大3巡の九点協調RDOを別方式として適用する。
  k=2/4の採否はValのみ。Teacher35候補と探索回数/時間を区別する。

利用可能データ/出典
  既存 /data/maejima/data/ground: 8i、MVUB 5 subject、UVG 10 sequence。
  ModelNet/ShapeNet/Ford/KITTIは今回利用確認・取得していない。
  MVUB: https://plenodb.jpeg.org/pc/microsoft/
  UVG-VPC: https://tie-ultravideo.rd.tuni.fi/UVG-VPC/index.html
  UVG license: https://tie-ultravideo.rd.tuni.fi/UVG-VPC/UVG-VPC_LICENSE_AGREEMENT.pdf
  非商用研究条件等は配布元に従う。ローカル取得日・同梱licenseの履歴は未確認。
  外部データも既存場所から参照し、移動・上書き・再ダウンロードしない。

主なファイル
  models/route8/{entry,policy,features}.py: 入口、重み互換MLP、推論入力/統一候補。
  adapter.py / frame.py: 共通座標系/法線/Codec観測/合法counts実現/物理bits。
  setup.py / data.py / prepare.py / queue.py: 固定split/教師cache/条件均衡Loader。
  train.py / improve.py: 教師あり学習と格子外Actual診断。
  evaluate.py / run.py: Actual Val選定、凍結、独立Test。A/B/Cを分ける。
  infer.py / decoder.py: 教師なし推論と独立stream復号照合。
  report.py / protect.py / tests.py: 全点Excel/CSV/RD図/独立積分/旧Route保護。

性能はrun-root/final_report/REPORT.txt/results.xlsxに記載する。
実装・非ゼロ勾配・教師損失の低下をBD改善と呼ばない。−5%を保証しない。
