"""Consolidate completed immutable measurements and the density sensitivity audit."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator
from scipy.integrate import quad
from utils.bdrate.io import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root
    report = Path(json.loads((root / 'final_results.json').read_text())['report_directory'])
    if not (root / 'density_sensitivity_completed.json').exists():
        raise RuntimeError('Density audit must finish first')
    density = json.loads((root / 'density_sensitivity/summary.json').read_text())
    outcomes = json.loads((root / 'density_sensitivity/outcomes.json').read_text())
    reference = json.loads((root / 'test_outcomes.json').read_text())
    checks = []
    for case in outcomes:
        for metric in ('d1', 'd2'):
            for name, cls in (('akima', Akima1DInterpolator), ('pchip', PchipInterpolator)):
                functions = []
                for kind in ('baseline', 'mine'):
                    points = sorted(case[kind], key=lambda r:r[metric + '_psnr'])
                    functions.append(cls([r[metric + '_psnr'] for r in points], np.log10([r['bits'] for r in points])))
                low = max(f.x[0] for f in functions); high = min(f.x[-1] for f in functions)
                knots = sorted({float(q) for f in functions for q in f.x if low < q < high})
                area, _ = quad(lambda q:float(functions[1](q)-functions[0](q)), low, high, points=knots)
                value = 100 * (10 ** (area/(high-low)) - 1)
                difference = value - case['fair'][metric][name]['bd_rate_percent']
                checks.append(dict(gt=case['gt'], method=case['method'], metric=metric,
                                   interpolation=name, independent_BD=value, difference=difference))
                if abs(difference) > 1e-8:
                    raise RuntimeError('Independent density integration mismatch')
    with (report / 'density_independent_integral.json').open('x') as f:
        json.dump(checks, f, indent=2)
    w = openpyxl.load_workbook(report / 'results.xlsx')
    source = openpyxl.load_workbook(root / 'density_sensitivity/results.xlsx', read_only=True, data_only=True)
    for s in source:
        target = w.create_sheet('9pt ' + s.title[:26])
        for row in s.values:
            target.append(row)
        target.freeze_panes = 'A2'
    s = w.create_sheet('Uniform target gap')
    import csv
    with (report / 'uniform_target_gaps.csv').open() as f:
        for row in csv.reader(f):
            s.append(row)
    w.save(report / 'complete_results.xlsx')
    for metric in ('d1', 'd2'):
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, gt in zip(axes.flat, sorted({r['gt'] for r in outcomes})):
            old = next(r for r in reference if r['gt'] == gt and r['method'] == 'A_steps')
            for label, rows, style in [('Original + Codec', old['baseline'], 'ko-'), ('Route4 full Plan', old['mine'], 'r.-')]:
                ax.plot([r['bpp'] for r in rows], [r[metric+'_psnr'] for r in rows], style, label=label)
            for method, label in [('combined', 'Prune 50%, fixed on Validation'), ('fixed_prune_only', 'Prune 100%, fixed on Validation')]:
                rows = next(r for r in outcomes if r['gt'] == gt and r['method'] == method)['mine']
                ax.plot([r['bpp'] for r in rows], [r[metric+'_psnr'] for r in rows], '.-', label=label)
            ax.set(xscale='log', xlabel='Actual bits / Original GT points', ylabel=metric.upper()+' PSNR [dB]', title=Path(gt).stem)
            ax.grid(alpha=.25); ax.legend(fontsize=7)
        fig.suptitle('Nine RD points; frozen policies; no new Network training')
        fig.tight_layout(); fig.savefig(report / (metric+'_nine_point_practical.png'), dpi=170)
        fig.savefig(report / (metric+'_nine_point_practical.pdf')); plt.close(fig)
    summary = json.loads((report / 'summary.json').read_text())
    lines = ['# 最終結論：既存モデルによるRD改善の実証', '',
             '**D1/D2とも約1%の改善を確認したが、実装可能な方式で−5%は達成できなかった。**', '',
             '新規訓練なし。2 Validationフレームで設定を固定し、既存評価4フレームとは異なる'
             '4テストフレームでActual encode/decodeとOriginal GT基準のD1/D2を測定した。'
             '同一4系列内の未使用フレームであり、未知系列・公式CTC同条件の優越性は未実証。', '',
             '| 方式 | D1 BD-rate [%] | D2 BD-rate [%] | 備考 |', '|---|---:|---:|---|']
    for method in ('route4','A_steps','B_grid','C_strength','combined','fixed_prune_only','encoder_search',
                   'encoder_matched_RD_search','encoder_search_translation','untransmitted_projection_oracle'):
        selected = [r for r in summary['averages'] if r['method']==method and r['reference']=='fair' and r['interpolation']=='akima']
        values = {r['metric']:r['bd_rate_percent'] for r in selected}
        cells = [f"{values[m]:.6f}" if values[m] is not None else '算出不可：4曲線とも非単調' for m in ('d1','d2')]
        note = '未伝送のGT依存点別補正。実装性能ではない' if 'oracle' in method else ('同一方式の9点測定' if method=='A_steps' else '6 RD点')
        lines.append('| '+method+' | '+' | '.join(cells)+' | '+note+' |')
    lines += ['', '## 9点での感度確認', '', '| 固定方式 | 指標 | 6点 Akima | 9点 Akima | 9点 PCHIP |', '|---|---|---:|---:|---:|']
    for method in ('combined', 'fixed_prune_only'):
        for metric in ('d1','d2'):
            ak = next(r for r in density['averages'] if (r['method'],r['metric'],r['interpolation'])==(method,metric,'akima'))
            pc = next(r for r in density['averages'] if (r['method'],r['metric'],r['interpolation'])==(method,metric,'pchip'))
            lines.append(f"| {method} | {metric.upper()} | {ak['six']:.6f} | {ak['nine']:.6f} | {pc['nine']:.6f} |")
    lines += ['', '追加点は事前登録済み1.75/2.25/2.5の全点を利用した。'
              '既存方式のパラメータは変更していない。主テスト後の補間感度確認であり、新たな独立テストではない。', '',
              '## 原因と不足量', '',
              '1. 元Planの符号量は減るが、復号品質低下が同品質比較の利益を相殺する。'
              'Voxel Size=2では、入力編集によるD1 MSE増分0.00201〜0.00236に対して、'
              '最終復号D1 MSE増分は0.05632〜0.09475、比は28.1〜41.6だった。'
              '入力の編集率・編集幾何だけで復号品質を推定することはできない。',
              '2. Pruneのみを残すと品質低下を抑えられたが、同じVoxel Size=2で得る符号量削減も'
              '約1.28〜2.33%へ小さくなった。操作量を減らしたこと自体を成功とはせず、実BDで約1%改善を確認した。',
              '3. 原点変更は偶数丸めtieと量子化点数の変化を伴い、固定原点101のD1は非単調になった。'
              '原点調整だけで安定した−5%となる証拠は得られなかった。',
              '4. 全MINEのPSNRを維持したまま一様にbitsを縮小すると仮定すると、'
              '9点Prune100%のBD −5%にはD1でさらに約4.06%、D2で約4.26%のbits削減が必要。'
              'これは追加改善の診断であり、実装済みの効果ではない。',
              '5. GT依存の未伝送点別補正では大きく改善したが、送信情報も操作予算も通常方式と異なる。'
              '−17%/−26%をNetworkの性能や実装可能codec性能として使ってはならない。', '',
              '本結果は試した有限候補集合の限界であり、他の全配置・全モデルで−5%が不可能という証明ではない。'
              '一方、評価式の変更や単一条件の符号量削減率をBD-rateに置換して目標達成とはできない。', '',
              '## 成果物と再現', '',
              '- complete_results.xlsx：全方式のRD点・BD、9点感度、操作数、品質、目標差分、時間。',
              '- interpretation.md：同一条件の具体例、定義、比較条件・制約。',
              '- d1_RD/d2_RD：全方式。d1_nine_point_practical/d2_nine_point_practical：9点の実用方式。',
              '- independent_integral.jsonとdensity_independent_integral.json：独立積分の一致確認。',
              '- 原点192bitsを含む584bit wrapperを両系列に課金。Native decoderはGT・編集Plan・Networkなしで復元確認。',
              '- 主要テストは132推論・288 fresh encode、69.33分。追加のPrune対照・9点確認は別のtimingsに記録。',
              '- 既存298ファイルのハッシュ変更なし。通常訓練を再実行した実測は主張せず、既存Route4のfresh回帰対照を使用。',
              '- 固定設定の調整はNetworkが新しく学習した能力とは扱わない。', '',
              '再現runner: experiments/route4_frozen_rd/reproduce.py。README.txtのコマンドを参照。']
    with (report / 'conclusion.md').open('x') as f:
        f.write('\n'.join(lines)+'\n')
    before = json.loads((root / 'protected_before.json').read_text())
    changed = [path for path, digest in before.items() if sha256(path) != digest]
    if changed:
        raise RuntimeError('Protected source/checkpoint changed: '+str(changed))
    with (report / 'final_integrity.json').open('x') as f:
        json.dump(dict(protected_files=len(before), changed=changed, all_measurements_complete=True), f, indent=2)
    with (report / 'manifest.json').open('x') as f:
        json.dump({str(p.relative_to(report)):sha256(p) for p in sorted(report.iterdir()) if p.is_file() and p.name!='manifest.json'}, f, indent=2)
    print(report / 'conclusion.md')


if __name__ == '__main__':
    main()
