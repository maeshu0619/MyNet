Route8 自己探索Actual RD学習
===========================

起動（myNet cwd）
  python -B train.py --test_route 8
  python -B train.py --test_route 8 --run-root /data/.../NEW_SELF_RUN --jobs 3 --hours 3
  --stage setup / train / test / report / status / all
  旧蒸留方式:
    python -B train.py --test_route 8 --route8-mode legacy
    python -B train.py --test_route 8 --route8-mode legacy --run-root OLD_RUN --stage status
  旧run-rootへ新しい自己探索の結果を追記しない。

構成
  Original GT / v / 原点
    -> 凍結42.pthのPrune候補とNative構造観測
    -> 旧Count Policyを初期値とする単一共同Actor
    -> Count/Stop/具体的X2 Add・Prune・Swap/細部Add・Prune
    -> 合法整数X0集合
    -> Native物理stream・SR復号 + Original GT MPEG D1/D2
    -> on-policy score-function学習
  初期Count候補49組は教師35候補とは異なる固定合法候補規則。
  後続状態ではN0/N1の細かい補正と、具体座標の疎な編集を同じActorで選ぶ。
  最大3回の意思決定。長いVoxel選択列、ランダムBundle、新大型Encoderは追加しない。
  具体配置はX3内8-child maskの前後、局所座標、近傍、実count差を特徴へ保持する。
  入力GTのNative確率は参照特徴であり、編集後確率やgainとして扱わない。
  各編集の実効gainは、完成/中間Planの実Codecが再計算する。

確率とcredit
  Familyのlog-mean-exp scoreでFamilyをsampleし、そのFamily内の候補をsampleする。
  両Categoricalは0.1の一様探索混合。正確な混合分布のlog probabilityを加算。
  過去教師をon-policyと偽らず、現在のActorが生成した軌跡を1回だけ更新する。
  R=-max(D1,D2) ln(B / B_GT(q))。
  支持範囲外は観測端点のrateと品質範囲違反/span。外挿しない。
  Actor loss=-sum_t (R_final-R_prefix_t-V(s_t)).detach()*log pi_t - 1e-4*H。
  Actual prefixは次の行動より前に観測する、action非依存のbaseline。
  prefix方式V=0と、state-only baselineを学ぶcritic方式をActual比較する。
  選択回数で任意に勾配を縮小せず、独立Plan間だけ平均する。
  新経路では教師KL/CEを実行しない。Codec/整数編集にpathwise勾配は流れない。

学習
  既存の訓練観測cacheだけを読み取り専用で再利用する。
  8i12形状 + MVUB6 + UVG2を循環。固定Valは8i2/MVUB1/UVG1。
  まず両baseline方式を同じ12軌跡で比較し、固定Actual9点Valで選択する。
  以後は24更新ごとのActual9点Valを確認し、停滞2block、時間/更新guardで終了する。
  max更新guardは222。達成目標に合わせた強制編集や教師への置換はしない。
  全updateのActor/Critic loss、報酬、Actual圧縮率、MPEG品質、grad/clip/updateを保存。
  全checkpointはoptimizer、全乱数、条件・候補規則、分割を含む。
  旧標準化の微小分散が巨大入力になる点に対し、観測を±6へ有界化する。
  初期Actorは旧蒸留と同一Forward/同一推論を保証する方式ではない。

推論（候補品質比較・Teacherなし）
  python -B -m experiments.route8.selfplay.infer --checkpoint /data/.../best_trained_policy.pth \
    --input UNKNOWN.ply --voxel-size 2 --peak 1023 --output NEW_OUTPUT
  未知データの単位に合うvoxel sizeとpeakを明示する。
  状態更新のNative符号化・SR観測は使うが、MPEG品質による候補再選択はしない。
  従ってNetwork単独方式でもCodec呼出しが1回だけという意味ではない。
  DecoderはNative重みと保存main/73byte sideだけで復元する。

Test
  候補規則・重み・splitをhash凍結した後に新しいTestを一度だけ測定。
  Original GT、AE0/SR2、全9点、物理bits/Original GT点数bpp。
  Akima主/PCHIP補助。非単調な外部RDはstrict-invalidとraw診断を区別。
  元Route7/8、Prune、Teacherを同一Testで比較する。
  結果はreport/results.xlsx、REPORT.txt、RD/学習図へ保存。
  −5%は性能合格条件であり、実装/勾配/損失低下だけでは達成扱いにしない。

checkpointの区別
  best_policy.pthは更新前seedも含めた最良Val候補を保護する。
  best_trained_policy.pthは実際にActual更新した候補の中の最良Val。最終Self_Network Testはこれを使う。
  trained_selection.jsonに初期超えの有無を明記し、seed_testも独立した固定比較として報告する。
  更新モデルが初期に負けた場合、それを改善と称さない。
