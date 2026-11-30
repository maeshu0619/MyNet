"""Read saved group-ablation results; independently check BD integration and plot.

No model inference, native codec execution or training is performed here.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path, help='New reporting directory; existing output is never overwritten')
    args = parser.parse_args()
    root = args.study
    out = args.output or root / 'analysis_report'
    out.mkdir(exist_ok=False)
    pilot = load(root / 'pilot_policies.json')
    val = load(root / 'validation9.json')
    decision = load(root / 'decision.json')
    policy = load(root / 'fixed_policy.json')['disabled_groups']
    tests = load(root / 'test_results.json') if (root / 'test_results.json').exists() else []
    checks = []
    common_comparisons = []
    lines = [
        '復号品質を考慮した凍結Voxel編集Planの最適化（2026-12-01）', '',
        '結論・全域の結果',
        '42.pth、AE=0/SR=2。新規訓練なし。Original GT対実復号点群のMPEG D1/D2。',
        '9点のVoxel Size=1/1.25/1.5/1.75/2/2.25/2.5/3/4を全て使用。',
        'PSNRの許容一致・丸め・外挿・非単調点の修正・事後的RD点除外なし。',
        '数値は表示のみ丸め、計算には保存済みの丸め前のPython数値を使用。',
        '', '系列 | Plan | D1 Akima[%] | D2 Akima[%] | D1 PCHIP[%] | D2 PCHIP[%]',
    ]
    for split, curves in [('Validation', val['curves']), ('IndependentTest', tests)]:
        for c in curves:
            for field in ('original_BD', 'new_BD'):
                results = c[field]
                vals = [results[m][method]['bd_rate_percent'] for method in ('akima', 'pchip') for m in ('d1', 'd2')]
                lines.append(f"{split}/{Path(c['gt']).stem} | {field} | " + ' | '.join(f'{v:+.6f}' for v in vals))
                for m in ('d1', 'd2'):
                    for method, cls in [('akima', Akima1DInterpolator), ('pchip', PchipInterpolator)]:
                        r = results[m][method]
                        if r['status'] != 'ok':
                            raise ValueError(r)
                        pairs = []
                        for series in (c['baseline'], c['original' if field == 'original_BD' else 'mine']):
                            s = sorted(series, key=lambda x: x[m + '_psnr'])
                            q = np.array([x[m + '_psnr'] for x in s])
                            b = np.array([x['bits'] for x in s])
                            assert len(s) == 9 and np.all(np.diff(q) > 0) and np.all(np.diff(b) > 0)
                            pairs.append(cls(q, np.log10(b)))
                        a, b = pairs
                        low, high = r['psnr_low'], r['psnr_high']
                        knots = sorted(set([low, high] + [float(x) for p in pairs for x in p.x if low < x < high]))
                        integral = sum(quad(lambda q: float(b(q) - a(q)), l, h, epsabs=1e-12)[0]
                                       for l, h in zip(knots[:-1], knots[1:]))
                        independently = math.expm1(math.log(10) * integral / (high - low)) * 100
                        error = abs(independently - r['bd_rate_percent'])
                        assert error < 1e-8, (independently, r)
                        checks.append(dict(split=split, cloud=c['gt'], plan=field, metric=m, method=method,
                                           independent_BD=independently, error_percentage_points=error,
                                           psnr_low=low, psnr_high=high, warnings=r['warnings']))
        if curves:
            for field in ('original_BD', 'new_BD'):
                vals = [np.mean([c[field][m][method]['bd_rate_percent'] for c in curves])
                        for method in ('akima', 'pchip') for m in ('d1', 'd2')]
                lines.append(f'{split}/平均 | {field} | ' + ' | '.join(f'{v:+.6f}' for v in vals))
        # Also compare all three curves on exactly the same quality interval:
        # an endpoint shift must not masquerade as a policy improvement.
        for c in curves:
            for m in ('d1', 'd2'):
                supports = [[r[m+'_psnr'] for r in c[s]] for s in ('baseline', 'original', 'mine')]
                lo = max(min(x) for x in supports); hi = min(max(x) for x in supports)
                assert hi > lo
                for method, cls in [('akima', Akima1DInterpolator), ('pchip', PchipInterpolator)]:
                    polys = []
                    for series in ('baseline', 'original', 'mine'):
                        s = sorted(c[series], key=lambda r:r[m+'_psnr'])
                        polys.append(cls([r[m+'_psnr'] for r in s], np.log10([r['bits'] for r in s])))
                    a, old, new = polys
                    values = [100*math.expm1(math.log(10)*(b.integrate(lo,hi)-a.integrate(lo,hi))/(hi-lo)) for b in (old,new)]
                    common_comparisons.append(dict(split=split,cloud=c['gt'],metric=m,method=method,
                                                   low=lo,high=hi,original=values[0],new=values[1]))
    lines += ['', '選択規則と予備Actual実験',
              '分割=操作種類×入力量子化点群bboxのX軸中点の左右、計6群。Adjustは移動元/先を一体で扱う。',
              '操作種別全体の除去3対照は同一grid・重み・法線の既存Actual測定を再利用。',
              'Voxel2で6群を評価→上位2方式を1.5/3で確認→その和集合1方式を確認。',
              'D1/D2両方の同品質log-rate改善と元符号量削減の平均75%以上維持を事前条件とした。Prune-onlyは不採用。',
              '固定した無効化群: ' + ', '.join(policy),
              'これはValidationで選んだ固定後処理規則であり、Networkが追加学習した能力ではない。',
              '未知点群でも量子化bboxから同じ規則を適用できる。推論時Actual候補探索は0回。',
              '', '除去群 | 元の符号量削減効果の維持率 | 平均D1回復[dB] | 平均D2回復[dB]']
    for p in pilot['expanded']:
        r = p['pilot']
        lines.append(f"{','.join(p['drop'])} | {100*r['bitrate_saving_retained']:.3f}% | "
                     f"{r['mean_quality_change']['d1']:+.6f} | {r['mean_quality_change']['d2']:+.6f}")
    lines += ['', 'GT bits | 元Plan bits | 改善Plan bits | 元C[%] | 改善C[%] | D1元→後 | D2元→後 | Add/Prune/Adjust']
    for c in val['curves']:
        by = {r['voxel_size']: r for r in c['baseline']}
        before = {r['voxel_size']: r for r in c['original']}
        for r in c['mine']:
            v = r['voxel_size']; g = by[v]; f = before[v]
            count = r['operation_audit']['counts']
            lines.append(f"{Path(c['gt']).stem} v={v}: {g['bits']} | {f['bits']} | {r['bits']} | "
                         f"{100*(f['bits']/g['bits']-1):+.6f} | {100*(r['bits']/g['bits']-1):+.6f} | "
                         f"{f['d1_psnr']:.4f}→{r['d1_psnr']:.4f} | {f['d2_psnr']:.4f}→{r['d2_psnr']:.4f} | "
                         f"{count['Add']}/{count['Prune']}/{count['Adjust']}")
    lines += ['', '共通区間を3曲線で完全に統一した再比較（平均、Akima）']
    for m in ('d1','d2'):
        r = [r for r in common_comparisons if r['split']=='Validation' and r['metric']==m and r['method']=='akima']
        lines.append(f"{m.upper()}: 元 {np.mean([x['original'] for x in r]):+.6f}% → 後 {np.mean([x['new'] for x in r]):+.6f}%")
    lines += ['', '不足量の定量化']
    for m,target in [('d1',-2.135),('d2',-2.498)]:
        current = val['means']['new_BD'][m]
        extra = 100*((1+target/100)/(1+current/100)-1)
        lines.append(f'{m.upper()}: 参考目標まで {current-target:.6f} percentage points。品質を全点で固定して符号量を一律に追加削減できる仮定なら {extra:.6f}% が必要。')
    lines += ['これは必要改善量の診断であり、その削減が実現可能と実証したものではない。',
              'Voxel1では同条件Cがlongdress −4.821429→−3.821429%、loot −5.002102→−4.287516%。',
              'Voxel1の改善後D2もGTよりlongdress −0.3333dB、loot −0.3249dB低い。',
              'すなわち一部の符号量削減を手放して品質を回復しても、残る品質低下が同品質比較の利益を相殺する。',
              '', '原因分析・限界',
              '元PlanのAdjust全体を除くと符号量は平均で悪化せず、D1/D2は回復した。',
              'Addの片側除去も有効だったが、符号量削減を一部失う。組合せは単なる減点数ではなくActual RDで採用した。',
              'bboxの固定X左右という粗い規則には回転・系列への依存があり、一般的な品質診断器として確立したものではない。',
              'Prune-onlyではなくAddとPruneが残る。ただしAdjustを維持できた結果とは言わない。',
              '全域BDの正負と局所改善を区別する。9点Validationも規則選択と同系列の探索済みデータ。',
              '独立Testが実施されなければ未知点群での有効性は未検証。負のBDを得ていなければ成功とはしない。',
              '参考目標D1−2.135%、D2−2.498%はフレーム・法線・RD設定が一致せず、先行研究超えは主張できない。',
              '各曲線の積分区間はindependent_checks.jsonに保存。比較Plan間の区間差は実測端点由来。',
              '', '追加情報・実行コスト・保護',
              '既存584bit wrapperのscale/origin/stage情報を全stream bytesに含めた。両方式で同じ課金。',
              '編集群の選択番号はDecoderに不要（最終点群を直接符号化）。追加の規則index bits=0。',
              '各新規測定は実encode1回＋実decode2回（後者はserializeした座標変換からの再復元検証）。',
              'キャッシュのinference_secondsは当時の値であり今回の推論時間へ重複加算しない。',
              '法線はGT由来の共通推定法、peak=1023、重複処理は既存frozen実験と同じ。公式CTC再現ではない。',
              '予備26候補＋改善後の9点Validation追加12候補=38新規Actual。既存のGT/全Plan/操作種別対照は再利用。',
              '独立テストはD2の利益未成立のため実施せず、ここで探索を終了した。',
              '最初のExcel集計でscreenキー参照エラーが出たため集計処理だけ修正し、保存済み値から再出力。Actual再実行なし。',
              json.dumps(decision, ensure_ascii=False),
              '今回の実行コスト: ' + json.dumps(load(root/'pilot_timings.json'), ensure_ascii=False)]
    protected = load(root / 'protected_extended.json')
    import hashlib
    changed = [p for p, h in protected.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    measurements = [load(p) for p in (root/'measurements').glob('*/measurement.json')]
    for r in measurements:
        c = r['codec']
        assert sum(Path(s).stat().st_size*8 for s in c['streams']) == r['bits']
        assert c['sopa_main_bits']+c['slne_side_bits']+c['wrapper_bits'] == r['bits']
        assert c['slne_side_bits'] == 0 and c['wrapper_bits'] == 584
        assert c['encode_count']==1 and c['decode_count']==2
    lines.append('38新規codecの実ファイルbyte集計・stream内訳・encode/decode回数も照合一致。')
    lines.append('新規38測定の累積encode秒: '+str(sum(r['codec']['encode_seconds'] for r in measurements)))
    lines.append('新規38測定の累積decode秒（2回込み）: '+str(sum(r['codec']['decode_seconds'] for r in measurements)))
    for path in root.glob('groups_*.json'):
        d = load(path)
        indices = [i for op in ('Add', 'Prune', 'Adjust') for side in ('left', 'right') for i in d['groups'][op+'.'+side]]
        assert len(indices) == len(set(indices))
        assert sorted(indices) == list(range(len(load(Path(d['source_plan']))['candidates'])))
    lines.append(f'保護対象{len(protected)}ファイルのSHA256不変。独立quad積分の最大差={max(x["error_percentage_points"] for x in checks):.3g} percentage points。')
    (out / 'independent_checks.json').write_text(json.dumps(checks, indent=2))
    (out / 'common_interval_comparison.json').write_text(json.dumps(common_comparisons, indent=2))
    (out / 'report.txt').write_text('\n'.join(lines)+'\n')
    for split, curves in [('validation', val['curves']), ('test', tests)]:
        if not curves:
            continue
        fig, axes = plt.subplots(len(curves), 2, figsize=(11, 4*len(curves)), squeeze=False)
        for i, c in enumerate(curves):
            for j, m in enumerate(('d1', 'd2')):
                ax = axes[i, j]
                for series, label in [('baseline', 'Original GT + Codec'), ('original', 'Frozen full Plan'), ('mine', 'Fixed group filter')]:
                    s = sorted(c[series], key=lambda r:r[m+'_psnr'])
                    x = np.array([r[m+'_psnr'] for r in s]); y = np.array([r['bpp'] for r in s])
                    xx = np.linspace(x.min(), x.max(), 500)
                    ax.plot(xx, 10**Akima1DInterpolator(x, np.log10(y))(xx), label=label)
                    ax.scatter(x, y, s=15)
                ax.set(title=Path(c['gt']).stem, xlabel=m.upper()+' PSNR [dB]', ylabel='bits / Original GT point')
                ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(out/(split+'_RD.png'), dpi=170); plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
