"""Reporting only: summarize frozen measurements; never selects or edits a Plan."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    final = json.loads((args.root / 'final_results.json').read_text())
    report = Path(final['report_directory'])
    summary = json.loads((report / 'summary.json').read_text())
    curves = json.loads((args.root / 'test_outcomes.json').read_text())
    for extra in ('rd_pool_oracle/outcomes.json', 'fixed_prune_control/outcomes.json'):
        path = args.root / extra
        if path.exists():
            curves += json.loads(path.read_text())
    rows = []
    for average in summary['averages']:
        if average['interpolation'] != 'akima':
            continue
        row = dict(average)
        bd = row['bd_rate_percent']
        # Scaling every MINE rate by a constant k adds log10(k) to its
        # interpolant. This identity holds exactly for both Akima and PCHIP.
        row['uniform_extra_bits_change_for_dataset_BD_minus5_percent'] = (
            100 * (.95 / (1 + bd / 100) - 1) if bd is not None else None)
        rows.append(row)
    with (report / 'uniform_target_gaps.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    main = [r for r in rows if r['reference'] == 'fair']
    lines = [
        '# 凍結モデルによる独立RD実験：結果の解釈',
        '',
        '新規訓練は実施していない。42.pthの実行Planを再利用し、'
        'Validationで決めた設定を変更せず4テストフレームへ適用した。',
        'テストは既知4系列の未使用フレームであり、未知系列の汎化実証ではない。'
        'D2法線はGTから推定した統一法線であり、公式CTCとの同条件比較は未確認。',
        '',
        '| 方式 | D1 BD-rate [%] | D2 BD-rate [%] |',
        '|---|---:|---:|',
    ]
    for method in sorted({r['method'] for r in main}):
        cells = []
        for metric in ('d1', 'd2'):
            r = next(r for r in main if r['method'] == method and r['metric'] == metric)
            cells.append(f"{r['bd_rate_percent']:.6f}" if r['bd_rate_percent'] is not None
                         else f"算出不可（{r['valid_curves']}/4曲線のみ有効）")
        lines.append('| ' + method + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Akima、全測定品質範囲の共通区間。PCHIP照合値と各点群値はresults.xlsx。'
              '無効曲線を除いて都合のよい平均値を作らない。', '',
              '## −5%に不足する符号量・品質', '',
              '同一PSNRのまま全MINE符号量を係数kで縮小できる場合、'
              '`BD_new = k*(100+BD_current)-100`。'
              'したがって `k=95/(100+BD_current)` が平均BD-rate −5%を与える。'
              'uniform_target_gaps.csvにその追加削減量を記載した。'
              'これは実装済みの改善ではなく、固定品質で必要な改善量の診断である。',
              '各RD点で必要な追加bits削減・PSNR改善はsummary.jsonのtarget_diagnosticsと'
              'Excelに記録した。GT補間範囲外は外挿していない。'
              '各点で−5%となる条件は曲線全体の十分条件であり、平均BD-rateの必要条件ではない。', '',
              '## 原因の分解', '',
              '以下は同じテストフレームのVoxel Size=2、原点0の直接比較。'
              'Actual Cは同一圧縮条件、BD-rateは同一品質の曲線比較であり区別する。', '',
              '| 点群 | 方式 | Actual C [%] | D1差 [dB] | D2差 [dB] | Add/Prune/Adjust |',
              '|---|---|---:|---:|---:|---|']
    for gt in sorted({r['gt'] for r in curves}):
        baseline = next(r for r in curves if r['gt'] == gt and r['method'] == 'route4')['baseline']
        b = next(r for r in baseline if r['voxel_size'] == 2.)
        for method in ('route4', 'C_strength', 'combined', 'fixed_prune_only'):
            case = next((r for r in curves if r['gt'] == gt and r['method'] == method), None)
            if case is None:
                continue
            r = next(r for r in case['mine'] if r['voxel_size'] == 2.)
            counts = r.get('operation_audit', {}).get('counts', {})
            count_text = '/'.join(str(counts.get(k, '?')) for k in ('Add', 'Prune', 'Adjust'))
            lines.append(f"| {Path(gt).stem} | {method} | {100*(r['bits']/b['bits']-1):.6f} | "
                         f"{r['d1_psnr']-b['d1_psnr']:.4f} | {r['d2_psnr']-b['d2_psnr']:.4f} | {count_text} |")
    lines += ['', 'Add/Adjustを除去して改善する場合、元Planの符号量削減利益が復号品質低下を'
              '補えていなかったことを示す。有限アブレーションの結果であり、'
              '全てのAdd/Adjustが本質的に不利だという一般化はできない。', '',
              '## 比較条件と限界', '',
              '- A_stepsは同一推論方式の9点測定であり、新しい圧縮アルゴリズムではない。'
              '6点との差は同一区間の補間感度も参照する。',
              '- 原点候補にはnp.rintの偶数丸めが作用する。半整数tieによる点数変化を'
              'NetworkのPrune効果と取り違えない。',
              '- Encoder探索はGTを持つ送信側による複数Actual評価であり、'
              '単一Network推論の性能とは異なる。Baselineにも同じ量子化・原点候補を許した。',
              '- 原点は3個のfloat64、192bitsを既存584bit wrapper内で送信する。'
              '両系列にwrapper全体を課金済みで、追加フィールド0bitsは無課金を意味しない。',
              '- serialized_translationのfair比較はBaselineにも同じ補正を適用する。'
              'そのconventional列は補正前Encoder Baselineであり、'
              '原点0の通常Baselineとの比較ではない。',
              '- untransmitted_projection_oracleは復号点ごとのGT依存補正を送っていない。'
              '実装可能方式やNetworkの学習性能には含めない。'
              '操作予算外の補正であり大域上限の証明でもない。',
              '- 9件のleave-one-edit診断は優先順位層別標本であり、'
              '全操作・全部分集合を総当たりした結果ではない。',
              '- 共通PSNR区間と品質範囲は方式ごとに保存した。'
              '品質範囲が狭くなった方式は、同じBD値でも同じサービス範囲とはみなさない。',
              '- 元ルートのfresh Actual符号量・復号集合・D1/D2は回帰対照で一致。'
              '通常訓練の再実行・optimizer更新は行っておらず、その実測一致は主張しない。',
              '', '既存コード・checkpoint・ログの変更検査はsource_integrity.json、'
              'GTやNetworkなしの独立decoder検査はExcelのStandalone decoderを参照。',
              '', '## 実行コスト', '']
    for path in sorted(args.root.glob('*timings*.json')):
        lines.append('- ' + path.name + ': ' + path.read_text().strip().replace('\n', ' '))
    lines += ['', 'キャッシュヒットの時間0はcold実行時間ではない。符号化は1回、'
              '座標系検証のため復号は2回である。Network推論のGT Native観測計算は'
              '評価符号化回数と別に発生する。']
    with (report / 'interpretation.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(report / 'interpretation.md')


if __name__ == '__main__':
    main()
