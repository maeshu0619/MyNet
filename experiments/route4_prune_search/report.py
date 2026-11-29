"""Retain all Actual records, no incomplete-curve mean or test-point removal."""
import json
from pathlib import Path
import statistics
import numpy as np
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.route4_prune_search.runner import cost
from utils.bdrate.io import save_json,sha256


def run(study):
    folder=study.folder/'report';folder.mkdir()
    screen=json.loads((study.folder/'checkpoint_screen.json').read_text())
    selection=json.loads((study.folder/'selection.json').read_text())
    rankings=json.loads((study.folder/'position_ranking.json').read_text())
    outcomes=json.loads((study.folder/'test_outcomes.json').read_text())if (study.folder/'test_outcomes.json').exists()else []
    anchors=dict(screen['anchors'])
    for c in outcomes:anchors[c['gt']]=c['baseline']
    def enrich(row):
        row=dict(row)
        b=next((p for p in anchors[row['gt']]if p['voxel_size']==row['voxel_size']),None)
        if b:
            row.update(same_setting_GT_bits=b['bits'],Actual_C_percent=100*(row['bits']/b['bits']-1),
                D1_change_db=row['d1_psnr']-b['d1_psnr'],D2_change_db=row['d2_psnr']-b['d2_psnr'])
        matched=row.get('matched_quality')
        if matched:
            for m in ('d1','d2'):row['GT_bits_at_equal_'+m]=row['bits']/10**matched[m]['log_rate_delta']
        return row
    w=openpyxl.Workbook();w.remove(w.active)
    def sheet(name,rows):
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));s.append(keys)
        for r in rows:
            vals=[]
            for k in keys:
                value=r.get(k)
                if isinstance(value,(dict,list,tuple)):value=json.dumps(value,ensure_ascii=False)
                if isinstance(value,str)and len(value)>32000:value='Large data: see JSON artifact/plan_definition'
                vals.append(value)
            s.append(vals)
        s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
    screen_rows=[]
    for cp,item in screen['checkpoints'].items():
        for r in item['rows']:screen_rows.append(dict(r,matched_quality=cost(r,screen['anchors'][r['gt']])))
    sheet('Validation GT RD anchors',[r for rows in screen['anchors'].values()for r in rows])
    sheet('Checkpoint screen Actual',[enrich(r)for r in screen_rows])
    sheet('Checkpoint ranking',[dict(checkpoint=cp,**x['score'])for cp,x in screen['checkpoints'].items()])
    sheet('Position ranking',[dict(checkpoint=r['checkpoint'],rule=r['rule'],**r['score'])for r in rankings])
    actual=[json.loads(l)for l in (study.folder/'position_actual.jsonl').read_text().splitlines()]
    sheet('Position Actual',[enrich(r)for r in actual])
    # This selection uses Validation measurements only; it is not a deployed
    # selector and its pointwise best score must never be called test BD-rate.
    oracle=[]
    for gt in screen['anchors']:
        for v in (1.5,2.,3.):
            candidates=[r for r in actual if r['gt']==gt and r['voxel_size']==v and r.get('matched_quality') is not None]
            if candidates:
                def objective(r):
                    d=[r['matched_quality'][m]['log_rate_delta']for m in ('d1','d2')]
                    return sum(d)/2+.5*max(d)
                r=min(candidates,key=objective)
                oracle.append(dict(gt=gt,voxel_size=v,checkpoint=r['checkpoint'],rule=r['method'],
                    matched_quality=r['matched_quality'],Actual_plan_candidates=len(candidates),
                    role='Validation-only diagnostic Oracle; not independent-test BD or a deployed selector'))
    sheet('Validation Oracle diagnostic',oracle)
    save_json(folder/'validation_oracle_diagnostic.json',oracle)
    if (study.folder/'capture_regression.json').exists():
        control=json.loads((study.folder/'capture_regression.json').read_text())
        sheet('Frozen inference regression',control['checks'])
    if (study.folder/'checkpoint_prune_overlap.json').exists():
        sheet('Checkpoint position overlap',json.loads((study.folder/'checkpoint_prune_overlap.json').read_text()))
    validation=[]
    for c in selection.get('validation',[]):
        for field in ('selected_BD','reference_BD'):
            for m in ('d1','d2'):
                for interp in ('akima','pchip'):validation.append(dict(c[field][m][interp],cloud=c['gt'],series=field,metric=m,interpolation=interp))
    if validation:
        sheet('Full Validation BD',validation)
        sheet('Full Validation RD points',[dict(r,series=series)for c in selection['validation']for series in ('mine','reference')for r in c[series]])
    summaries=[];points=[]
    for c in outcomes:
        for m in ('d1','d2'):
            for interp in ('akima','pchip'):summaries.append(dict(c['BD'][m][interp],cloud=c['gt'],policy=c['method'],metric=m,interpolation=interp))
        for kind in ('baseline','mine'):
            for r in c[kind]:points.append(dict(r,series=kind,policy=c['method'],matched_quality=cost(r,c['baseline'])))
    means=[]
    if outcomes:
        sheet('Test RD points',[enrich(r)for r in points]);sheet('Per cloud BD',summaries)
        for policy in ('route4','prune42','selected'):
            for m in ('d1','d2'):
                for interp in ('akima','pchip'):
                    rows=[r for r in summaries if (r['policy'],r['metric'],r['interpolation'])==(policy,m,interp)]
                    valid=[r['bd_rate_percent']for r in rows if r['status']=='ok']
                    means.append(dict(policy=policy,metric=m,interpolation=interp,valid_curves=len(valid),
                        BD_rate=statistics.mean(valid)if len(valid)==4 else None))
        sheet('Test mean BD',means)
        for metric in ('d1','d2'):
            fig,axes=plt.subplots(2,2,figsize=(12,9))
            for ax,gt in zip(axes.flat,sorted({c['gt']for c in outcomes})):
                base=next(c['baseline']for c in outcomes if c['gt']==gt)
                ax.plot([r['bpp']for r in base],[r[metric+'_psnr']for r in base],'ko-',label='Original+Codec')
                for policy in ('route4','prune42','selected'):
                    rows=next(c['mine']for c in outcomes if c['gt']==gt and c['method']==policy)
                    ax.plot([r['bpp']for r in rows],[r[metric+'_psnr']for r in rows],'.-',label=policy)
                ax.set(xscale='log',xlabel='Actual bits / Original GT points',ylabel=metric.upper()+' PSNR [dB]',title=Path(gt).stem)
                ax.legend(fontsize=8);ax.grid(alpha=.25)
            fig.tight_layout();fig.savefig(folder/(metric+'_RD.png'),dpi=170);fig.savefig(folder/(metric+'_RD.pdf'));plt.close(fig)
    else:sheet('Test status',[dict(test_performed=False,reason=selection['reason'])])
    before=json.loads((study.folder/'protected_extended.json').read_text());changed=[p for p,h in before.items()if sha256(p)!=h]
    save_json(folder/'source_integrity.json',dict(files=len(before),changed=changed))
    if changed:raise RuntimeError('Protected files changed')
    sheet('Integrity',[dict(files=len(before),changed=changed)])
    w.save(folder/'results.xlsx');save_json(folder/'summary.json',dict(selection=selection,means=means,ranking=rankings))
    lines=['# 2026-11-30 既存checkpointとPrune位置のActual RD実験','',
        '新規訓練なし。既存Route1～4、Native SparsePCGC、checkpoint、既存ログは変更しない。',
        'AE=0/SR=2固定、Original GTがD1/D2参照、bitsはmain+side wrapper全体、bpp分母はOriginal GT点数。',
        '法線は前回と同じOriginal GT KNN16+符号MST。公式CTC法線ではなく、先行論文と同条件の優越性を主張しない。','',
        '## Checkpointスクリーニング','',
        '| Checkpoint | D1同品質rate [%] | D2同品質rate [%] |','|---|---:|---:|']
    for cp,item in screen['checkpoints'].items():
        s=item['score'];lines.append(f"| {cp} | {100*(10**s['d1']-1):.6f} | {100*(10**s['d2']-1):.6f} |")
    lines+=['','上表はValidation2フレーム×3Voxel Sizeの平均対数rate差を戻した同品質指標。BD-rateではない。',
        '局所幾何singletonリスクは候補フィルタにのみ使用し、採否は実符号化・復号D1/D2で判断する。',
        'scoreは元controllerの観測済みcombined_logitsを優先し、値が定数なら実行順序へfallbackしたことを各planに記録する。',
        '候補数・Prune位置・候補スコアはinference/*/network/candidate_inventory.jsonとcandidate_scores.npz、',
        '各変更Planはplan_definitions/に保存。同数置換は同じ合法Prune数と座標一意性をassertする。','',
        '## Validationで固定した選択','',json.dumps({k:v for k,v in selection.items()if k not in ('validation','best')},ensure_ascii=False,indent=2),'',
        '## 独立テスト','',json.dumps(means,ensure_ascii=False,indent=2)if outcomes else '改善ゲート未成立のため9点独立テストへ進まなかった。',
        '', '## 参考目標と先行論文', '',
        '参考D1 −2.135%、D2 −2.498%はarXiv版Table Iの8i4系列SparsePCGC値の平均に対応する。',
        '原論文: https://arxiv.org/html/2508.01633v1 、出版版DOI: https://doi.org/10.1109/TIP.2026.3655187 。',
        '公開版IV-Aでフレームはlongdress1300、loot1200、redandblack1550、soldier0690と確認できた。',
        '当該表を完全再現する法線・SparsePCGCの各RD設定を確定できず、フレーム一致だけで同条件比較とはしない。',
        '本実験のAE0/SR2固定+voxel9点の結果を、先行論文と同一プロトコルの比較へ読み替えない。',
        'テストは設定固定後の新しい4フレーム、同じ既知4系列内。未知系列の汎化ではない。',
        'Validation候補ごとのActual最良値は診断Oracleであり、単一Network推論性能ではない。',
        '本実験はテスト時Actual候補探索を採用しない。Decoderは選択済みgeometry streamと既存side情報で復元でき、checkpoint番号やPrune位置リストは復号に不要。',
        '', '## 検証・制約','',f'保護対象{len(before)}件のSHA256変更なし。',
        'PSNR丸め・外挿・RD点の事後除外は行わない。Akima/PCHIPは同じ全9測定点で共通PSNR区間を積分する。',
        '本実験の有限候補で改善しなくても全てのPrune配置の不可能性を証明したことにはならない。',
        'Actual回数・推論回数・metric回数・時間は各stageのtimings.jsonを参照。']
    with (folder/'report.md').open('x')as f:f.write('\n'.join(lines)+'\n')
    print('REPORT',folder,flush=True)
