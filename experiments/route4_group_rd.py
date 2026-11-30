"""Bounded decoded-quality group ablation of a frozen Add/Prune/Adjust Plan.

Only independent artifacts are written. Existing Route4 inference, native codec,
MPEG metrics and standard BD-rate helpers are reused without editing them.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
import openpyxl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.route4_quality_match import Pilot,ARCHIVE
from experiments.route4_frozen_rd.runner import Study,initial,VALIDATION,TEST,digest,rowhash,CHECKPOINTS
from experiments.route4_frozen_rd.common import grid,compose
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import save_json,sha256,json_safe

SIZES=[1.5,2.,3.]
NINE=[1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.]
OPS=['Add','Prune','Adjust']
HOLDOUT=[f'/data/maejima/data/ground/8i/{s}/{s}_vox10_{n:04d}.ply'for s,n in
    [('longdress',1348),('loot',1248),('redandblack',1748),('soldier',784)]]


def scores(row,anchor):
    result={}
    for m in ('d1','d2'):
        points=sorted(anchor,key=lambda r:r[m+'_psnr'])
        q=np.array([r[m+'_psnr']for r in points]);b=np.array([r['bits']for r in points])
        if np.any(np.diff(q)<=0)or np.any(np.diff(b)<=0):raise ValueError('Invalid GT curve, no repair')
        value=row[m+'_psnr']
        if not q[0]<=value<=q[-1]:return None
        x=math.log10(row['bits'])-float(PchipInterpolator(q,np.log10(b))(value))
        result[m]=dict(log=x,percent=100*(10**x-1))
    return result


class GroupStudy(Pilot):
    def __init__(self,folder):
        super().__init__(folder);self.limit=30;self.groups_cache={};self.plans={};self.exact_cache={}
        rows=json.loads((ARCHIVE/'pilot_normals_v2.json').read_text())
        for p in sorted(ARCHIVE.glob('select*records.jsonl')):
            rows.extend(json.loads(l)for l in p.read_text().splitlines()if l.strip())
        for r in rows:
            if r['gt']in VALIDATION and r.get('phase')==[0,0,0]:
                self.exact_cache[r['gt'],r['voxel_size'],r['grid_hash']]=r
        for p in (ARCHIVE/'inference').glob('*/plan.json'):
            r=json.loads(p.read_text())
            if Path(r['checkpoint']).stem=='42'and r['phase']==[0,0,0]:self.plans[r['gt'],r['voxel_size']]=r
    def normals(self,gt):
        p=ARCHIVE/'normals_consistent'/Path(gt).stem/'normals.ply'
        return p if p.exists()else Study.normals(self,gt)
    def metric_gt(self,gt):
        p=ARCHIVE/'metric_references'/(Path(gt).stem+'.ply')
        return p if p.exists()else Study.metric_gt(self,gt)
    def plan(self,gt,voxel,phase=(0,0,0),checkpoint='42'):
        key=(gt,voxel)
        if key not in self.plans:self.plans[key]=super().plan(gt,voxel,phase,checkpoint)
        return self.plans[key]
    def native(self,task):
        if task.get('command')=='encode'and self.fresh['actual_encodes']>=self.limit:
            raise RuntimeError('Predeclared Actual budget exhausted')
        return super().native(task)
    def partition(self,gt,v):
        if (gt,v)in self.groups_cache:return self.groups_cache[gt,v]
        plan=self.plan(gt,v);base,_=grid(self.xyz(gt),v,(0,0,0));middle=float((base[:,0].min()+base[:,0].max())/2)
        groups={op+'.'+half:[]for op in OPS for half in ('left','right')}
        for i,c in enumerate(plan['candidates']):
            anchor=(c['add_coords']if c['operation']=='Add'else c['remove_coords'])[0]
            groups[c['operation']+('.left'if anchor[0]<middle else'.right')].append(i)
        for op in OPS:groups[op+'.all']=groups[op+'.left']+groups[op+'.right']
        full,audit=compose(base,plan['candidates'])
        if rowhash(full)!=plan['full_grid_hash']:raise RuntimeError('Full replay differs from frozen Route4')
        save_json(self.folder/('groups_'+Path(gt).stem+'_'+str(v)+'.json'),dict(gt=gt,voxel=v,split_x=middle,
            source_plan=plan['file'],groups=groups,original_counts=audit['counts'],atomic_Adjust=True))
        self.groups_cache[gt,v]=(base,plan,groups)
        return self.groups_cache[gt,v]
    def evaluate(self,gt,v,drop=(),label=''):
        base,plan,groups=self.partition(gt,v);omit=sorted({i for name in drop for i in groups[name]})
        edited,audit=compose(base,plan['candidates'],omit=omit);signature=rowhash(edited)
        prior=self.exact_cache.get((gt,v,signature))
        if prior is not None:
            row=dict(prior,operation_audit=audit,measurement_reused=True);self.reused+=1
        else:
            row=Study.measure(self,gt,v,checkpoint='42',omit=omit,label=label,
                case=dict(disabled_groups=list(drop),source_plan=plan['file']))
            self.exact_cache[gt,v,signature]=row
        row=dict(row,disabled_groups=list(drop),label=label,operation_audit=audit)
        with (self.folder/'observations.jsonl').open('a')as f:f.write(json.dumps(json_safe(row))+'\n')
        print('GROUP',Path(gt).stem,v,list(drop),'bits',row['bits'],'D1/D2',row['d1_psnr'],row['d2_psnr'],flush=True)
        return row


def summarize(rows,full,anchors):
    values={m:[]for m in ('d1','d2')};retention=[];quality={m:[]for m in ('d1','d2')}
    for r in rows:
        f=full[r['gt'],r['voxel_size']];g=next(x for x in anchors[r['gt']]if x['voxel_size']==r['voxel_size'])
        a=scores(r,anchors[r['gt']]);b=scores(f,anchors[r['gt']])
        if a is None or b is None:return dict(eligible=False,reason='Outside GT quality support')
        for m in ('d1','d2'):
            values[m].append(a[m]['log']-b[m]['log']);quality[m].append(r[m+'_psnr']-f[m+'_psnr'])
        saved=g['bits']-f['bits'];retention.append((g['bits']-r['bits'])/saved if saved>0 else 0.)
    d={m:float(np.mean(values[m]))for m in values}
    # Require a meaningful joint improvement, and retain >=75% of the original
    # bit saving on average. The rule never rewards fewer operations itself.
    enough=all(d[m]<-.0002 for m in ('d1','d2'))and float(np.mean(retention))>=.75
    prune_only=any(r['operation_audit']['counts']['Add']==0 and r['operation_audit']['counts']['Adjust']==0 for r in rows)
    return dict(eligible=bool(enough and not prune_only),mean_log_change=d,objective=.5*(d['d1']+d['d2']),
        bitrate_saving_retained=float(np.mean(retention)),mean_quality_change={m:float(np.mean(x))for m,x in quality.items()},
        one_metric_only=bool((d['d1']<0)!=(d['d2']<0)),Prune_only=prune_only)


def execute(study):
    folder=study.folder
    anchors={gt:[Pilot.measure(study,gt,v,True)for v in NINE]for gt in VALIDATION}
    full={(gt,v):study.evaluate(gt,v,label='Original')for gt in VALIDATION for v in SIZES}
    groups=[op+'.'+half for op in OPS for half in ('left','right')]
    all_policies=[]
    # Six spatial groups at voxel2, plus whole-operation controls from cache.
    for name in groups+[op+'.all'for op in OPS]:
        rows=[study.evaluate(gt,2.,(name,),label='group_screen')for gt in VALIDATION]
        all_policies.append(dict(drop=[name],rows=rows,screen=summarize(rows,full,anchors)))
    ranked=sorted([p for p in all_policies if p['screen']['eligible']],key=lambda p:p['screen']['objective'])
    shortlist=ranked[:2]
    for p in shortlist:
        extra=[study.evaluate(gt,v,p['drop'],label='cross_voxel_group')for gt in VALIDATION for v in (1.5,3.)]
        p['rows']+=extra;p['pilot']=summarize(p['rows'],full,anchors)
    if len(shortlist)==2:
        union=sorted(set(shortlist[0]['drop']+shortlist[1]['drop']))
        # Exact-coordinate cache prevents duplicate encodes for nested groups.
        rows=[study.evaluate(gt,v,union,label='group_combination')for gt in VALIDATION for v in SIZES]
        shortlist.append(dict(drop=union,rows=rows,pilot=summarize(rows,full,anchors)))
    save_json(folder/'pilot_policies.json',dict(controls=all_policies,expanded=shortlist))
    good=sorted([p for p in shortlist if p['pilot']['eligible']],key=lambda p:p['pilot']['objective'])
    if not good:
        decision=dict(advance=False,reason='No group policy improves BOTH decoded RD metrics while retaining75% bit saving',test_run=False)
        save_json(folder/'decision.json',decision);return anchors,full,all_policies,shortlist,[],[]
    selected=good[0]['drop']
    save_json(folder/'fixed_policy.json',dict(disabled_groups=selected,chosen_only_on_Validation=True,
        Encoder_actual_search_at_inference=False,additional_policy_index_bits=0,
        decoder='Selected geometry main+side streams, existing codec weights; no editing-group index needed'))
    pilot_encodes=study.fresh['actual_encodes'];study.limit=pilot_encodes+12
    validation=[]
    for gt in VALIDATION:
        mine=[study.evaluate(gt,v,selected,label='Validation9')for v in NINE]
        original=[study.evaluate(gt,v,label='Original9')for v in NINE]
        validation.append(dict(gt=gt,baseline=anchors[gt],original=original,mine=mine,
            original_BD=curve_results(anchors[gt],original),new_BD=curve_results(anchors[gt],mine)))
    def mean_bd(field,m):
        rows=[c[field][m]['akima']for c in validation]
        return float(np.mean([r['bd_rate_percent']for r in rows]))if all(r['status']=='ok'for r in rows)else None
    mean={field:{m:mean_bd(field,m)for m in ('d1','d2')}for field in ('original_BD','new_BD')}
    improves=all(mean['new_BD'][m]is not None and mean['new_BD'][m]<mean['original_BD'][m]for m in ('d1','d2'))
    # Budget-conscious independent testing requires an actual bitrate advantage
    # over Original+Codec, not merely a smaller positive BD deterioration.
    test=bool(improves and all(mean['new_BD'][m]<0 for m in ('d1','d2')))
    save_json(folder/'validation9.json',dict(curves=validation,means=mean,both_improved=improves,independent_test_gate=test))
    decision=dict(advance=improves,disabled_groups=selected,mean_BD=mean,test_run=test,
        reason='Both BD metrics improve; independent Test only if both negative'if improves else'No full-range joint BD improvement')
    save_json(folder/'decision.json',decision)
    outputs=[]
    if test:
        save_json(folder/'test_freeze.json',dict(policy=selected,source_sha256=sha256(__file__),test=HOLDOUT))
        study.limit=study.fresh['actual_encodes']+108
        for gt in HOLDOUT:
            base=[Pilot.measure(study,gt,v,True)for v in NINE]
            original=[study.evaluate(gt,v,label='TestOriginal')for v in NINE]
            mine=[study.evaluate(gt,v,selected,label='TestFixed')for v in NINE]
            outputs.append(dict(gt=gt,baseline=base,original=original,mine=mine,original_BD=curve_results(base,original),new_BD=curve_results(base,mine)))
        save_json(folder/'test_results.json',outputs)
    return anchors,full,all_policies,shortlist,validation,outputs


def report(study,data,protected,output=None):
    anchors,full,policies,shortlist,validation,tests=data;folder=output or study.folder
    if output is not None:folder.mkdir()
    rows=[]
    for p in policies+shortlist:
        for r in p['rows']:
            f=full[r['gt'],r['voxel_size']];g=next(x for x in anchors[r['gt']]if x['voxel_size']==r['voxel_size'])
            rows.append(dict(cloud=Path(r['gt']).stem,voxel=r['voxel_size'],disabled_groups=p['drop'],
                full_bits=f['bits'],candidate_bits=r['bits'],delta_bits=r['bits']-f['bits'],
                original_C=100*(f['bits']/g['bits']-1),candidate_C=100*(r['bits']/g['bits']-1),
                full_D1=f['d1_psnr'],new_D1=r['d1_psnr'],delta_D1=r['d1_psnr']-f['d1_psnr'],
                full_D2=f['d2_psnr'],new_D2=r['d2_psnr'],delta_D2=r['d2_psnr']-f['d2_psnr'],
                equal_quality=scores(r,anchors[r['gt']]),original_equal_quality=scores(f,anchors[r['gt']]),
                counts=r['operation_audit']['counts'],dependency_rejections=r['operation_audit']['dependency_rejections'],file=r['file']))
    # Deduplicate shared screen/expanded records without deleting any RD point.
    rows=list({(r['cloud'],r['voxel'],tuple(r['disabled_groups'])):r for r in rows}.values())
    save_json(folder/'candidate_comparisons.json',rows)
    w=openpyxl.Workbook();w.remove(w.active)
    def sheet(name,items):
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in items for k in r));s.append(keys)
        for r in items:
            vals=[]
            for k in keys:
                x=r.get(k)
                if isinstance(x,(dict,list,tuple)):x=json.dumps(json_safe(x),ensure_ascii=False)
                if isinstance(x,str)and len(x)>32000:x='See raw JSON artifact'
                vals.append(x)
            s.append(vals)
        s.freeze_panes='A2'
    sheet('Group Actual comparisons',rows)
    sheet('Group selection',[dict(disabled_groups=p['drop'],**(p['pilot']if 'pilot'in p else p['screen']))for p in policies+shortlist])
    sheet('Raw GT anchors',[r for a in anchors.values()for r in a])
    if validation:
        sheet('Validation9 RD',[dict(r,cloud=c['gt'],series=kind)for c in validation for kind in ('baseline','original','mine')for r in c[kind]])
        sheet('Validation9 BD',[dict(c[field][m][interp],cloud=c['gt'],series=field,metric=m,interpolation=interp)
            for c in validation for field in ('original_BD','new_BD')for m in ('d1','d2')for interp in ('akima','pchip')])
    if tests:sheet('Test9 raw',[dict(r,cloud=c['gt'],series=kind)for c in tests for kind in ('baseline','original','mine')for r in c[kind]])
    decision=json.loads((study.folder/'decision.json').read_text());sheet('Decision',[decision]);w.save(folder/'results.xlsx')
    changed=[p for p,h in protected.items()if sha256(p)!=h]
    save_json(folder/'integrity.json',dict(protected_files=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected source/checkpoint/log changed')
    lines=['2026-12-01 Frozen Route4 decoded-quality group RD experiment','',
        '42.pth; AE0/SR2; no training or production changes. Original GT is the decoded D1/D2 reference.',
        'Six operation/spatial groups use the input bbox X midpoint. Adjust source and destination remain atomic.',
        'Dependencies are replayed in original order; dependent edits may be rejected and their counts are saved.',
        'Pilot cap30 new Actual encodes. Whole-operation controls and Original/GT reuse verified archived results.',
        'Selection uses BOTH matched-quality RD metrics and retains>=75% of original bit savings; Prune-only is ineligible.',
        'Group counts themselves are never rewarded. A fixed group rule, not an Actual test-time oracle, is deployed.',
        'The existing584bit wrapper carries scale/origin/stage counts. Group index is not required by decoder.',
        'Normals/peak/duplicates follow previous frozen study. No PSNR matching tolerance/extrapolation/RD-point removal.',
        'Nine-point Validation is added only after pilot improvement. Independent Test requires both BD metrics negative and improved.',
        '',json.dumps(decision,ensure_ascii=False,indent=2),'',
        '3-point pilot metrics are NOT BD-rate. Nine-point BD uses all points with Akima/PCHIP on common PSNR support.',
        'Reference -2.135/-2.498 belongs to a different paper protocol; this experiment does not establish same-protocol superiority.',
        'Raw comparisons: candidate_comparisons.json / results.xlsx. Exact source groups and indices: groups_*.json.',
        'Stage costs (including inference and metrics) are retained in pilot_timings.json; internal Native observations are separate from evaluation encode counts.']
    with (folder/'report.txt').open('x')as f:f.write('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--report-existing',type=Path);a=p.parse_args()
    if a.report_existing:
        folder=a.report_existing;study=GroupStudy(folder)
        try:
            anchors={gt:[Pilot.measure(study,gt,v,True)for v in NINE]for gt in VALIDATION}
            records=[json.loads(l)for l in (folder/'observations.jsonl').read_text().splitlines()if l.strip()]
            full={(r['gt'],r['voxel_size']):r for r in records if r['label']=='Original'}
            p=json.loads((folder/'pilot_policies.json').read_text())
            val=json.loads((folder/'validation9.json').read_text())['curves']if(folder/'validation9.json').exists()else[]
            tests=json.loads((folder/'test_results.json').read_text())if(folder/'test_results.json').exists()else[]
            report(study,(anchors,full,p['controls'],p['expanded'],val,tests),json.loads((folder/'protected_extended.json').read_text()),folder/'final_report')
            save_json(folder/'report_completed.json',dict(completed=True,no_new_Actual=True))
        finally:study.close()
        return
    folder=a.output or Path(tempfile.mkdtemp(prefix='20261201_group_rd_',dir='/data/maejima/log/independent_experiments'))/'study'
    initial(folder)
    for name in ('normal_convention_v2.json','metric_release_control.json'):shutil.copyfile(ARCHIVE/name,folder/name)
    protected=json.loads((folder/'protected_before.json').read_text())
    for p in [ROOT/'experiments/route4_quality_match.py',CHECKPOINTS/'42.pth']:
        protected[str(p)]=sha256(p)
    save_json(folder/'protected_extended.json',protected)
    save_json(folder/'group_protocol.json',dict(validation=VALIDATION,sizes=SIZES,checkpoint='20261104/174041/42.pth',AE=0,SR=2,
        groups='operation type x bbox X half; 6 spatial groups plus3 cached whole-op controls',
        pilot_cap=30,planned_new_candidates=26,combination_count=1,bit_saving_retention_floor=.75,
        nine_point_conditional_budget=12,independent_test=HOLDOUT,independent_gate='Both Validation9 BD negative and improved',
        inference='One frozen Network Plan plus fixed omission rule; no Actual candidate search at Test',
        source_sha256=sha256(__file__),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)))
    print('OUTPUT',folder,flush=True);study=GroupStudy(folder)
    try:
        data=execute(study);report(study,data,protected);save_json(folder/'completed.json',dict(completed=True))
    finally:study.close()


if __name__=='__main__':main()
