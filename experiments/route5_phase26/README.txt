Route5 Phase2.6 実現可能性検証（2026-12-02）

結論: Phase3の長期訓練には進まない。圧縮−10%、D1/D2 BD-rate−5%は未達。
Network・損失・本訓練コード・設定・旧成果物は変更せず、独立診断だけを追加した。
新規Actual encode36回、うち6回はGT/MINEの入力順序対照。追加学習0 Step。
保存済みstreamのdecode-only4回。既存172テストと診断用2テストは合格。

結果:
 REPORT.txt                          : 根拠・結論・最小限の次案
 report_data/results.xlsx            : ordering / cases / level_bits / interactions / quality
 report_data/cases.csv               : 全Planのbits、CD、構造差、NLL、条件付きPolicy確率
 report_data/ordering.csv            : 入力順序、復号集合、header/丸め残差
 report_data/budget_rate.png         : 編集予算対Actual（RD曲線ではない）
 report_data/budget_CD.png           : 編集予算対編集CD
 report_data/summary.json            : 全精度集計
 final_acceptance.json               : 保護hash・テスト・検証結果

再現はmyNetディレクトリ、myOA環境。既存結果を不用意に再実行しない。
全出力先は新しいディレクトリ名を指定する。Native workerは既存sparsepcgc環境を使用。
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 を推奨。

主実験（6順序対照+24予算Plan+4操作familyアブレーション、34 Actual）:
  python -B experiments/route5_phase26/study.py --output experiments/route5_phase26/NEW_study --max-ratio .006
訓練checkpointの保存上限は.002だが、主実験は既定上限.006で予算を共通化した診断。
32/128/512/1024は両上限で選択可能で、原子的候補集合は完全一致する。
Actual測定したPolicy列は.006上限での予算固定サンプルであり、自由な推論の成果ではない。
policy_audit/には保存上限.002における正しい確率も、新規Actualなしで記録した。

有望Planだけ保存済みstreamから復号・D1/D2（新規encode0、decode4）:
  python -B experiments/route5_phase26/quality.py --study experiments/route5_phase26/NEW_study --output experiments/route5_phase26/NEW_quality
選定は各frameの最大符号量削減Planと、暫定編集CD<=.001内の最良Plan。
法線は共通Original GT Open3D KNN16推定。公式CTC normalsではない。

未観測Native stratumの追加2 Plan（既存のunknown_probeを再実行しない）:
  python -B experiments/route5_phase26/unknown_context.py --output experiments/route5_phase26/NEW_unknown
このrunnerは既存Phase2/2.5のGT cacheを再利用し、旧uniform候補内の未観測Addを
診断的に復元する。通常のcontext-stratified推論には接続していない。

確率のみの監査（新規Actual0、現在の成果物がある場合は再実行せず読む）:
  python -B experiments/route5_phase26/policy_audit.py

既存172テスト:
  python -B -m unittest tests.test_route5_phase1 tests.test_route5_phase2 tests.test_route5_phase25 tests.test_readable_voxel_api tests.test_executable_voxel_plan tests.test_grid_route tests.test_simple_route tests.test_bdrate_evaluation tests.test_bdrate_fixed_scales tests.test_bdrate_diagnostics tests.test_sparsepcgc_actual_semantics -q
独立診断2テスト:
  python -B experiments/route5_phase26/test_helpers.py -q

集計summarize.pyは保存済みactual_study / unknown_probe / decoded_qualityのみを読む。
既存report_dataがある場合は停止する。古い結果・checkpoint・ログを上書きしない。
Phase2.5からのEncoder7296+Policy10816 parameters、Actual Rate+CD学習経路は不変。
