"""Read-only recomputation and consolidated scientific report, after all stages."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
from scipy.integrate import quad
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils.bdrate.io import save_json,sha256,read_vertices


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);a=p.parse_args()
    parent=a.parent;child=parent.parent/'validation_followup'
    if not (child/'all_completed.json').exists():raise RuntimeError('Follow-up has not finished')
    main=json.loads((parent/'selection.json').read_text())
    variants=[main]+[json.loads(p.read_text())for p in sorted(child.glob('validation_*.json'))]
    variants=[r for r in variants if 'validation'in r]
    if any(v.get('advance_to_test')for v in variants):
        raise RuntimeError('This failure-gate consolidation must not summarize a successful test; use that study report')
    out=parent.parent/'final_report';out.mkdir()
    comparisons=[];integrals=[];points=[]
    for variant in variants:
        for c in variant['validation']:
            for series,field in [('mine','selected_BD'),('reference','reference_BD')]:
                for metric in ('d1','d2'):
                    for name,cls in [('akima',Akima1DInterpolator),('pchip',PchipInterpolator)]:
                        recorded=c[field][metric][name]
                        if recorded['status']!='ok':continue
                        functions=[]
                        for rows in (c['baseline'],c[series]):
                            rows=sorted(rows,key=lambda r:r[metric+'_psnr'])
                            functions.append(cls([r[metric+'_psnr']for r in rows],np.log10([r['bits']for r in rows])))
                        lo=max(f.x[0]for f in functions);hi=min(f.x[-1]for f in functions)
                        knots=sorted({float(q)for f in functions for q in f.x if lo<q<hi})
                        area,error=quad(lambda q:float(functions[1](q)-functions[0](q)),lo,hi,points=knots,epsabs=1e-11)
                        bd=100*(10**(area/(hi-lo))-1)
                        diff=bd-recorded['bd_rate_percent']
                        if abs(diff)>1e-8:raise RuntimeError('Independent integration mismatch')
                        integrals.append(dict(rule=variant['rule'],gt=c['gt'],series=series,metric=metric,interpolation=name,
                            independent_BD=bd,difference=diff,common_PSNR=[lo,hi],quad_error=error))
            for series in ('baseline','mine','reference'):
                for r in c[series]:points.append(dict(r,rule=variant['rule'],series=series))
        for metric in ('d1','d2'):
            for name in ('akima','pchip'):
                v=[r['selected_BD'][metric][name]for r in variant['validation']]
                ref=[r['reference_BD'][metric][name]for r in variant['validation']]
                comparisons.append(dict(rule=variant['rule'],checkpoint=variant['checkpoint'],metric=metric,interpolation=name,
                    mean_BD=statistics.mean(r['bd_rate_percent']for r in v)if all(r['status']=='ok'for r in v)else None,
                    reference_BD=statistics.mean(r['bd_rate_percent']for r in ref)if all(r['status']=='ok'for r in ref)else None,
                    advance_to_test=variant['advance_to_test']))
    save_json(out/'validation_comparison.json',comparisons);save_json(out/'independent_integral.json',integrals)
    coverage=[]
    for file in sorted((parent/'inference').glob('*/plan.json')):
        plan=json.loads(file.read_text())
        if Path(plan['checkpoint']).stem!='42' or plan['voxel_size']not in (1.5,2.,3.):continue
        inventory=json.loads((file.parent/'network/candidate_inventory.json').read_text())
        provenance=json.loads((file.parent/'route4_provenance.json').read_text())
        base=read_vertices(provenance['grid_input'])[0].astype(np.int64)
        pool={tuple(c['remove_coords'][0])for c in inventory['candidates']if c['operation']=='Prune'and len(c['remove_coords'])==1 and not c['add_coords']}
        valid=pool&set(map(tuple,base))
        selected={tuple(c['remove_coords'][0])for c in plan['candidates']if c['operation']=='Prune'}
        coverage.append(dict(gt=plan['gt'],voxel_size=plan['voxel_size'],quantized_GT_voxels=len(base),
            valid_unique_Prune_pool=len(valid),pool_coverage_percent=100*len(valid)/len(base),selected_Prune=len(selected),
            selected_voxel_percent=100*len(selected)/len(base)))
    save_json(out/'candidate_coverage.json',coverage)
    w=openpyxl.load_workbook(child/'report/results.xlsx')
    def sheet(name,rows):
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));s.append(keys)
        for r in rows:
            values=[]
            for k in keys:
                v=r.get(k)
                if isinstance(v,(dict,list,tuple)):v=json.dumps(v,ensure_ascii=False)
                if isinstance(v,str)and len(v)>32000:v='See raw JSON record for complete metadata'
                values.append(v)
            s.append(values)
        s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
    sheet('All 9pt Validation comparisons',comparisons);sheet('All 9pt Validation points',points)
    sheet('Independent BD integration',integrals);sheet('Prune pool coverage',coverage)
    cost=[]
    for folder in (parent,child):
        for f in sorted(folder.glob('*timings*.json')):cost.append(dict(study=folder.name,file=f.name,**json.loads(f.read_text())))
    sheet('All stage costs',cost);save_json(out/'costs.json',cost)
    w.save(out/'complete_results.xlsx')
    for metric in ('d1','d2'):
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for ax,gt in zip(axes,sorted({c['gt']for c in main['validation']})):
            ref=next(c for c in main['validation']if c['gt']==gt)
            for label,rows,style in [('Original + Codec',ref['baseline'],'ko-'),('Checkpoint42 Prune100',ref['reference'],'b.-')]:
                ax.plot([r['bpp']for r in rows],[r[metric+'_psnr']for r in rows],style,label=label)
            for variant in variants:
                rows=next(c['mine']for c in variant['validation']if c['gt']==gt)
                ax.plot([r['bpp']for r in rows],[r[metric+'_psnr']for r in rows],'.-',label=variant['rule'])
            ax.set(xscale='log',xlabel='Actual bits / Original GT points',ylabel=metric.upper()+' PSNR [dB]',title=Path(gt).stem)
            ax.legend(fontsize=7);ax.grid(alpha=.25)
        fig.suptitle('Validation ONLY; all nine pre-defined RD points retained')
        fig.tight_layout();fig.savefig(out/(metric+'_Validation_RD.png'),dpi=170);fig.savefig(out/(metric+'_Validation_RD.pdf'));plt.close(fig)
    guards=[]
    for folder in (parent,child):
        before=json.loads((folder/'protected_extended.json').read_text())
        changed=[p for p,h in before.items()if sha256(p)!=h]
        guards.append(dict(study=str(folder),protected_files=len(before),changed=changed))
        if changed:raise RuntimeError('Protected source or checkpoint changed')
    data=json.loads((parent/'data_guard.json').read_text())['data']
    if any(sha256(r['gt'])!=r['sha256']for r in data):raise RuntimeError('GT data changed')
    no_test=all(not(folder/'test_started.json').exists()for folder in (parent,child))
    save_json(out/'integrity.json',dict(guards=guards,data_unchanged=True,independent_test_not_started=no_test))
    lines=['# 2026-11-30 凍結checkpointとPrune位置のActual RD実験：最終結果','',
        '**今回の有限実験では、元のPrune-onlyをD1/D2とも上回る方式を確認できなかった。参考目標への到達は未確認。**','',
        '5 checkpoint × 2 Validationフレーム × 3 Voxel Sizeでスクリーニングし、上位42/25の12方式を比較した。',
        '3点で有望だった3方式を全9点のValidationで再確認したが、双方の指標を同時改善する条件を満たさなかった。',
        '依頼の進行条件に従い、独立テストの9点測定は実施していない。テストBD-rateをゼロや推測値で埋めていない。','',
        '## 全9点Validation結果（2フレーム平均、Akima）','',
        '| 方式 | D1 BD-rate [%] | D2 BD-rate [%] |','|---|---:|---:|']
    ref=main['means']['reference_BD'];lines.append(f"| 42.pth Prune100% | {ref['d1']:.6f} | {ref['d2']:.6f} |")
    for variant in variants:
        means=variant['means']['selected_BD'];lines.append(f"| {variant['rule']} | {means['d1']:.6f} | {means['d2']:.6f} |")
    lines+=['','ここはlongdress1151・loot1100のValidation結果である。前回の4テストフレーム平均D1 −0.983%、D2 −0.771%とは評価フレームが異なる。',
        '9 Voxel Size: 1/1.25/1.5/1.75/2/2.25/2.5/3/4。AE=0/SR=2、原点0。全点を残し共通PSNR範囲のみ積分、外挿なし。',
        'PCHIPおよび各フレーム値はcomplete_results.xlsx。各BDをSciPy区分補間+quadで独立再積分し一致確認した。','',
        '## 原因の分解','',
        '1. checkpoint交換だけでは改善しない。25/42/100/136/177の3点Actual比較では42が最良だった。'
        '訓練時の圧縮指標の良さは、異なる量子化と復号品質を含むRD評価の良さを保証しない。',
        '2. 中間品質の小改善が全品質範囲へ一般化しない。parent2_replace25は3点同品質指標で'
        'D1約−1.228%、D2約−1.058%へ改善したが、全9点では悪化した。これは3点の値をBD-rateと呼べない具体例である。',
        '3. 同じPrune数でも配置によってbitsと復号品質は変わる。longdress1151・v=1.5では'
        '834 Pruneを維持し、parent2置換で23144→23328bits、D1 64.7156→64.8030、D2 66.4260→66.5475dB。'
        '品質は回復するがbitsも増えるため、Actualの同品質評価が不可欠である。',
        '4. 局所幾何リスクはOriginal GT→量子化格子のsingleton最近傍MSE増分であり、Native SRの復号品質ではない。'
        'geometry_drop25はD2だけ小改善しD1は改善しなかった。原入力で安全な削除が最終復号でも有利とは限らない。',
        f"5. 探索は既存Networkの合法Prune pool内に限られる。測定した42.pthの6ケースのpool被覆率は{min(r['pool_coverage_percent']for r in coverage):.3f}〜{max(r['pool_coverage_percent']for r in coverage):.3f}%だった。"
        '全Voxel位置・全Prune部分集合を最適化した結果ではなく、未探索の配置の不可能性は主張しない。','',
        '## 次の選択肢','',
        '- 同じcheckpointをさらに増やすより、編集後のNative復号品質を予測・評価する少数Planの教師を優先する。'
        '現在のraw geometry/scoreだけのフィルタは不十分だった。',
        '- 現在のpool外を含む、少数のcodec階層を意識した連携Prune配置を独立Actualで検証する。'
        'ノード数減少をrate減少と仮定せず、同数・同品質で比較する。',
        '- 参考目標を本条件で達成できるかは未解決。新規学習やEncoder Actual探索を提案する場合も、'
        '本実験結果から成功を保証しない。今回、長期訓練もテスト時のActual候補探索も行っていない。','',
        '## 再現・評価上の注意','',
        '- 原圧縮器、Route1〜4、通常訓練、checkpoint、既存ログの変更なし。7単体検査合格。'
        '42.pthの6ケースは前回とVoxel集合・bits・D1/D2・MSEが一致。',
        '- 原点・stage countsを含む既存584bit wrapperを両系列に課金。bpp分母はOriginal GT点数。'
        'D1/D2はOriginal GT対実復号点群。',
        '- 法線は前回と同じGT KNN16+符号MST、公式CTC法線ではない。',
        '- 公開arXiv版Table Iの8i4系列平均が参考D1 −2.135%、D2約−2.498%に対応する。'
        'IV-Aのフレーム1300/1200/1550/0690は確認できたが、本条件と同じ法線・SparsePCGC RD設定を確認していない。'
        '参考目標の達成と、同一条件での先行研究超えを混同しない。'
        '出典: https://arxiv.org/html/2508.01633v1 、https://doi.org/10.1109/TIP.2026.3655187 。',
        '- 実験分割・条件はprune_protocol.jsonが正である。protocol.jsonは既存codec runner初期化のlegacy metadataを継承する。',
        '- Validation候補のpointwise最良結果は診断Oracle。未知点群への推論性能やBD-rateとして報告しない。',
        '- 記録エラーの失敗試行も保存済み。数値を変更せず型変換と同一定義の再開処理を修正した。',
        '- 評価encode数、metric数、推論数、wall timeはcosts.json。Network内部のNative観測encodeは評価encode回数の集計と区別する。']
    with (out/'summary.md').open('x')as f:f.write('\n'.join(lines)+'\n')
    save_json(out/'manifest.json',{p.name:sha256(p)for p in sorted(out.iterdir())if p.is_file()})
    print('FINAL_REPORT',out,flush=True)


if __name__=='__main__':main()
