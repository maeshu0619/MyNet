Route6: Route1重みからの量子化条件付き・復号品質整合型微調整
================================================================

入口と保護
  train.py の __main__ に --test_route 6 専用の早期分岐を追加した。
  通常/False/Route1～5 は既存の引数解析と処理へ進む。
  models/route6/network.py / controller.py / sampling.py は独立複製である。
  元Network、controller、既存損失、設定、Native Codecは編集しない。
  変更不要な構造解析・候補・Native観測・Codec adapter・MPEG・BD関数はimportで再利用。

利用するモデル
  /data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth
  den6独立heuristic実験、legacy_route=True、学習済み42.pthは別方式である。
  本方式は42.pthをstrictなキー/形状/値検査で読み込み、Route1系の
  autonomous fast_unordered候補生成を使用する。旧最良Plan/Replayは読まない。
  1494項目の旧推論設定を models/route6/base_recipe.json にbyte同一で固定した。
  元ファイルとhashは recipe_provenance.json を参照。

構成
  量子化済み整数X0 + GT Native観測 + log(voxel_size)
   -> 固定されたRoute1特徴抽出
   -> 既存Amount/Where/Actor/Proposal/Gate + 128個のゼロ初期化条件係数
   -> 合法Add/Prune合成 (Adjust既定OFF)
   -> Native実符号化・実復号 -> MPEG D1/D2
   -> score-function微調整

  condition係数はfeature56、Amount48、Fine Amount3、Where21の計128。
  v=1ではlog(v)=0なので条件残差は常にゼロ。旧操作Head自身も微調整する。
  条件係数がゼロでAdjustを有効にした初期実Forwardは実データv=4で一致確認済み。
  Adjust無効化は抽選前の操作maskで行い、無実行Adjustへ学習creditを与えない。
  --redistribute-adjust は旧3操作の総整数予算をAdd/Pruneへ移す比較用設定。

学習
  AE=0 / SR=2。voxel_size=[1,1.25,1.5,1.75,2,2.25,2.5,3,4]。
  初期Adamは新規作成する。旧optimizer/checkpoint/logの上書きはしない。
  Actual圧縮損失 C=100*(B/B0-1) はそのまま記録する。
  微調整目的 J=ln(B/B0)+mean_m[10*s_m*ln(Ddecoded_m/Ddecoded0_m)]
                 + geometry_weight*Eedit  (m=D1,D2)
  s_m は同一訓練GTの9点BaselineからPCHIPで得た dlog10(B)/dq。
  これは局所RD接線目的であり、BD-rateそのものではない。
  Eedit=mean_m max(Dedit_m-Dquantized0_m,0)/v^2。
  --geometry cd ではCD差を対照として使用できる。
  Actual Codec/離散操作/MPEGは通常微分しない。Jをdetachしたscalarとして
  (J-過去の同frame・同条件EMA)*log p(現在の行動) を逆伝播する。
  過去Planのon-policy再利用、Surrogateの疑似勾配、新Criticは追加していない。
  位置は訪問prefixのPlackett-Luce尤度、Amountはcategorical+Normalの潜在尤度。
  外生的なclean-Where coinで条件付けた尤度を使い、coin自体は学習しない。
  旧学習経路の勾配置換は行わない。Where/Actor/Fine/Coarse/Gate/条件係数を
  役割別clipし、小さい勾配を他groupの巨大勾配で縮小しない。

幾何と評価
  Original GTのKNN16法線+既存MST符号整合を全条件で固定する。CTC法線ではない。
  D1差分は削除点を最近傍としたGT、追加点で最近傍が変わりうる非編集GTを含める。
  編集多数/影響多数なら全点計算へ戻す。D2は法線転送が非局所なので全点計算。
  30点を超える同距離の曖昧性があればMPEGの全点結果へ戻す。
  訓練では現在、正しさを確認するため全点法と差分法を併用し、実復号する。
  毎StepのPSNRを省く高速訓練方式ではない。CPU実験のStep時間は3秒を保証しない。
  Nativeの受信入力は整数X0, voxel_size=1。一度だけ量子化し、物理scale=vを
  既存MYSP0001 side recordへ保存して一度だけ実復号する。
  Main + SLNE + wrapperの全物理stream bitsを計上。AE0のSLNEは0。
  wrapperは584 bits。bpp分母はOriginal GT点数。D1/D2基準もOriginal GT。
  BDは全9点の共通PSNR区間でAkima/PCHIP。外挿・点除外・追加PSNR丸めはしない。

起動例（myNetディレクトリ）
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    /home/maejima/miniconda3/envs/myOA/bin/python -B train.py --test_route 6 \
    --checkpoint /data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth \
    --steps 18 --output /data/maejima/log/route6/NEW_UNIQUE_DIRECTORY

  出力先が存在すれば停止する。既定はCPU。共有GPUへ勝手に割り込まない。
  GPU使用は --device cuda --codec-device cuda で明示する。
  --allow-adjust は比較用。--geometry cd は編集幾何損失の比較用。
  --resume /NEW_RUN/step_000018.pth はoptimizer/RNGを含む再開。
  --checkpoint /NEW_RUN/step_000018.pth は重みだけ読込み、新Adamで開始。

Validationのみの再評価
  python -B train.py --test_route 6 --mode evaluate --split validation \
    --checkpoint /NEW_RUN/step_000018.pth --output /ANOTHER_NEW_DIRECTORY

独立Test
  --run-test を付けると初期/学習後Validationの悪い方のD1/D2平均を最小にする
  checkpointを固定し、未知4frame×9点を一回評価する。
  evaluate --split test は --frozen-selection /NEW_RUN/selection.json が必須。
  Test後に設定を調整して同じTestを未知データとして再報告してはいけない。
  train/Val/Testのframe一覧は runtime.py と各run/protocol.json を参照。
  元42.pth訓練100frameとの非重複も起動時に確認する。同じ4系列のheld-out frame。

保存物
  initial.pth / step_*.pth: NN、新Adam、RNG、条件、分割、学習対象名。
  source_snapshot/: 実行時の専用コード。recipeの追加前runは別途配布recipeを参照。
  steps.jsonl / training/*/update.json: loss・勾配・clip・更新・操作数。
  validation_*.json / test_final.json:全RD点・補間区間・Akima/PCHIP。
  selection.json / test_started.json / acceptance.json:選定と厳密な合否。
  results.xlsx / training.png:表・学習曲線。
  --reuse-actual は自分の過去runの同一Codec AST・重み・CPU設定・入力byte hash・v
  のActual成果物だけを読み取り参照する。NN推論や過去Planを再生しない。

性能の解釈
  正常動作/非ゼロ勾配/テスト合格は性能目標達成を意味しない。
  最終合格は独立Testの同じ9点でD1とD2が両方-5%以下の場合だけ。
  旧研究との比較はframe・法線・stream overhead・backendが違えば参考比較。
  最新の実測結果、失敗、限界は final_report/REPORT.txt を参照。
