Route7: 凍結42.pth + 軽量共同Count Policy
======================================

構成
  Original GT --一度量子化--> 凍結42.pth元Plan --Prune100抽出-->
  Native ordered X2 / N0 / N1 / 基準SR classifier
    --> 68次元の推論時構造特徴 + log(voxel_size)
    --> 単一MLP (48 -> 48 -> 1、6,241 trainable parameters)
    --> 合法N0/N1組の順位 --> 合法整数X0 Add/Prune --> Native main + 584bit side

42.pth、Native SOPA/SR、旧Routeは固定。Adjustは実行しない。
den6単独Heuristic、legacy_route=True、42.pth元Networkは別方式。
Route7で使うのは監査済み42.pth元NetworkのPrune subset。

起動（myNet cwd。CPU実験、共有GPUへは接続しない）
  python -B train.py --test_route 7
  新しいrun-rootに分割監査・教師生成・蒸留・Validation・格子外改善・Test・集計を順に行う。
  Teacher生成はCPU負荷が大きい。初回には長時間を要する。

段階実行・再開
  python -B train.py --test_route 7 --run-root /data/.../route7_run --stage status
  --stage teachers / train / validate / improve / test / report / all
  --jobs 1〜4。完了済み教師・Actual cacheを再利用する。
  Test結果を見て同じsplitで再学習・規則変更してはならない。

推論（35候補Teacherなし）
  python -B experiments/route7_distill/infer.py --checkpoint /data/.../best_policy.pth \
    --input /data/.../unknown.ply --mode network --output /data/.../new_output
  --mode hybrid: Policy上位2候補と無編集/Pruneを実復号品質で選択する別方式。
  比較実験のHybridはTeacherと同じ端点固定・最大3巡の9点協調選択も適用する。
  best_policy.pthに候補範囲/fine設定/元42のhashを保存する。
  best_hybrid_policy.pthはHybrid用。A/Bは固定Validationの各モードBDで別々に選定する。
  入力は元の物理座標。AE0/SR2、v=1/1.25/1.5/1.75/2/2.25/2.5/3/4。
  NetworkモードもGT/PruneのNative観測が必要。MLPだけの時間を全Encoder時間と呼ばない。
  出力streamのDecoderはNative weights + main + sideだけで動作する。
  experiments/native_rd_search/decode.py --main ... --side ... --output 新規dir

学習と評価
  Teacherは既存RDOの35候補を参照。直接SRのbitsは基準main参照であり新規Actualではない。
  上位2候補は合法X0を実現して実符号化・復号。9点協調選択も保持する。
  Train8frameの全9点で一度だけTeacherを作り、教師cacheを再学習時に使う。
  Validation2は旧固定frame。新Test4は教師Trainにもcheckpoint選定にも使わない。
  全フレームhash・分割監査・既存ソースhashをrun-rootへ保存する。

  Stage1 KL: 局所worst-D1/D2同品質レート差から温度0.75ppのsoft教師を作る。
  Stage1 CE: 実Actual確認後の9点協調Teacherの最終選択を正解にする。
  必要条件を満たさないcountは候補から除外する。
  GT品質支持範囲外はRD値を作らず、Teacher不採択として目標確率0にする。
  softmaxの正規化には全合法候補を残し、未知の品質値を推論maskへ持ち込まない。
  直接SRだけのラベルはX0実現未確認であることを信頼区分へ保存する。
  推論では実現不能時の合法fallbackを使う。評価品質でA候補を選び直さない。
  温度による相対スコアRD換算MAEはKLの診断用。CEに回帰校正の保証はない。

  Stage2: 学習Policyが高く評価する教師格子外の微細countをTrainでActual測定する。
  改善候補が存在する場合だけ、結果を教師データに加えて短期蒸留を継続する。
  成功/失敗の教師を共に保存する。過去行動を現在のon-policy行動とは扱わない。
  新Criticや偽のCodec/pathwise勾配は追加しない。学習はMLPへの通常の教師あり勾配。

  checkpointの最終選定は固定Validationの実9点D1/D2 BDの悪い方による。
  Network単独、少数Actual RDO、35候補Teacherは同じframe/9点で別々に評価する。
  Test前にcheckpoint・全Route7コード・分割・選択規則をhash固定する。
  NetworkのTest提案はTeacherの品質を測る前に保存し、後から一致を照合する。

制約
  同じ4系列内のframe holdout。未知系列ではない。
  小規模記録の非露出監査であり、全過去履歴/Native事前学習の非露出保証ではない。
  法線はOriginal GTのKNN16+MST、公式CTC法線ではない。
  共通PSNR区間のlog10(rate)積分、Akima主/PCHIP補助、全9点。外挿や点除外なし。
  教師模倣精度、Actual圧縮損失、同品質レート差、BD-rateは別指標として保存する。
  −5%の到達・教師超えは実測BD-rateだけで判定する。

主なファイル
  models/route7/features.py: 品質値を受け取らない推論入力と共同countの表現。
  models/route7/policy.py: 単一MLP。
  models/route7/entry.py: 旧Routeの乱数/設定へ副作用のない明示分岐。
  setup/teacher/data.py: 分割監査、既存Teacher再利用、信頼区分付きcache。
  train.py: KL/CEミニバッチ学習、勾配/更新、同epoch optimizer/乱数付きcheckpoint。
  improve.py: Train専用のTeacher格子外Actual教師追加。
  evaluate/infer.py: AとBを分離した合法実現と実符号化・復号。
  test_final.py: 規則の凍結と新Testの一回評価。
  report.py: Excel/CSV/RD図、独立BD積分、物理bits/bpp監査。
  test_route7.py: 構造・候補・勾配・optimizer・保存復元・旧Route入口の単体検証。
