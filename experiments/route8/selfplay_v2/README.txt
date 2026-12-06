Route8 v2: Actual自己探索・階層KL・独立継続比較
================================================
myNet cwd:
  python -B train.py --test_route 8
  python -B train.py --test_route 8 --run-root /data/.../NEW_RUN --hours 2 --jobs 3
  --stage setup / train / test / report / status

旧方式（旧run-rootへv2を追記しない）:
  python -B train.py --test_route 8 --route8-mode self --run-root OLD_SELF_RUN
  python -B train.py --test_route 8 --route8-mode legacy --run-root OLD_DISTILL_RUN

既存self Actorを移行し、新しい32次元の疎な観測射影だけ零初期化。
凍結42.pthのPrune候補 -> 共同Count/局所Voxel方策 -> 整数X0編集 -> Native -> MPEG報酬。
Teacher順位ラベルの教師あり更新は使用しない。
Family一様×Family内一様を事前分布とするKLで、log(候補数)のentropy誘因を除く。
hierarchical / joint / prior-corrected merit の推論規則をValidationで比較する。
同一Rootから独立継続を2本sampleし、Rootは平均return、継続は相互return baselineで更新。
単一Plan方式も同じ予算で比較可能。Actualの非微分性をscore-functionで扱う。
Native等価性は実測ordered X2と物理stream両方の完全一致を確認した候補だけ統合。
未観測候補がcountだけ同じでも、等価と仮定して削除しない。
候補領域は保存した乱数seedで再現可能に変更。学習率や報酬を目標値へ合わせない。
固定GT構造/Native観測は再利用。学習で変わる特徴Tensorはcacheしない。

検証:
  python -B -m unittest experiments.route8.selfplay_v2.tests
結果はrun-rootのreport/PAPER_READY.md、results.xlsx、CSVとRD/学習図。
strict-invalidのraw診断値を正式BD-rate平均へ含めない。
Test前に候補・重み・分割・選択規則をhash凍結し、Testで再調整しない。
