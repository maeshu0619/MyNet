"""既存結果を変更せず、Bundle比較の実測表・図・最終報告を新規生成する。"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json


def jsonlines(path):
    return [json.loads(s)for s in path.read_text().splitlines()if s.strip()]


def collect(run):
    steps=jsonlines(run/'steps.jsonl');plans=[];gradients=[];factors=[]
    for step in steps:
        m=step['learning']
        for view,p in enumerate(step['views']):
            plans.append(dict(step=step['step'],view=view,source=p['source'],GT_bits=p['GT_bits'],MINE_bits=p['MINE_bits'],
                rate_percent=p['rate_percent'],CD=p['CD'],objective=p['objective'],budget=p['requested_budget'],
                Add=p['operations']['Add'],Prune=p['operations']['Prune'],charge=p['operations']['realized_charge'],
                decisions=p['decisions'],Keep_probability=p['Keep_probability'],exhausted=p['exhausted'],
                X2_added=p['hierarchy_delta'][2]['added'],X2_removed=p['hierarchy_delta'][2]['removed'],
                X3_mask_changes=p['hierarchy_delta'][3]['mask_changes'],Actual_encodes=p['Actual_encodes'],
                Actual_seconds=p['actual_seconds'],step_seconds=step['seconds'],clip=m['clipped']))
            plans[-1].update({'delta_N%d'%level:p['after_counts'][0][level]-p['before_counts'][0][level]for level in range(5)})
        for role,stats in m['roles'].items():
            row=dict(step=step['step'],role=role,raw_joint_L2=m['raw_L2'],clipped=m['clipped'],relative_update=stats['relative_update'])
            for stage in ('before_clip','after_clip','update'):
                for measure in ('l2','rms'):row[stage+'_'+measure]=stats[stage][measure]
            for loss in ('rate','CD'):
                for measure in ('l2','rms'):
                    if m['loss_gradients']:row[loss+'_'+measure]=m['loss_gradients'][loss][role][measure]
            if row.get('rate_l2',0)*row.get('CD_l2',0):
                row['Rate_CD_cosine']=float(np.clip((row['before_clip_l2']**2-row['rate_l2']**2-row['CD_l2']**2)/(2*row['rate_l2']*row['CD_l2']),-1,1))
            gradients.append(row)
        for part,roles in m['factor_gradients'].items():
            for role,stats in roles.items():
                # 初期実行の診断epsilon表記だけを正す。学習値・元ログは変更しない。
                exact=dict(stats,after_joint_clip_l2=stats['l2']*min(1.,1./(m['raw_L2']+1e-6)))
                factors.append(dict(step=step['step'],factor=part,role=role,**exact))
    table=pd.DataFrame(plans);val=[]
    for path in sorted(run.glob('validation_*/summary.json')):
        s=json.loads(path.read_text())
        for row in s['rows']:
            gt=row['quality']['GT']
            for item in row['measurements']:
                v=item['record'];quality=row['quality'][item['label']]
                probs=np.array(v['budget_probabilities']);positive=probs[probs>0]
                val.append(dict(check=path.parent.name,source=row['source'],method=item['label'],rate_percent=v['rate_percent'],CD=v['CD'],
                    D1_GT=gt['sparsepcgc_decoded_d1_psnr'],D1_MINE=quality['sparsepcgc_decoded_d1_psnr'],
                    D2_GT=gt['sparsepcgc_decoded_d2_psnr'],D2_MINE=quality['sparsepcgc_decoded_d2_psnr'],
                    charge=v['operations']['realized_charge'],Keep_probability=v['Keep_probability'],
                    normalized_budget_entropy=float(-sum(positive*np.log(positive))/np.log(len(probs)))))
    statistics=dict(updates=len(steps),evaluated_plans=len(plans),mean_Rate=float(table.rate_percent.mean()),min_Rate=float(table.rate_percent.min()),
        negative_plans=int((table.rate_percent<0).sum()),mean_CD=float(table.CD.mean()),mean_objective=float(table.objective.mean()),
        clip_fraction=float(np.mean([s['learning']['clipped']for s in steps])),max_decisions=int(table.decisions.max()),
        mean_decisions=float(table.decisions.mean()),max_budget=int(table.budget.max()),mean_budget=float(table.budget.mean()),
        Keep_plans=int((table.charge==0).sum()),exhausted=int(table.exhausted.sum()),
        all_charges_exact=bool((table.budget==table.charge).all()),Actual_training_encodes=int(table.Actual_encodes.sum()),
        mean_step_seconds=float(np.mean([s['seconds']for s in steps])),mean_Actual_seconds=float(table.Actual_seconds.mean()),
        CPU_HWM_MiB=float(max(s['CPU_HWM_MiB']for s in steps)),frame_exposures=dict(Counter(table.source)))
    statistics['distinct_budget_allocations']=len(set((p['budget'],p['Add'])for p in plans))
    statistics['selected_bundle_families']=dict(Counter(b['family']for s in steps for v in s['views']for b in v['bundles']))
    resources=run/'resources.jsonl'
    if resources.exists():
        memory=[];worker=json.loads((run/'worker_process.json').read_text())['worker_pid']
        for record in jsonlines(resources):
            for line in record['gpu_processes'].splitlines():
                pid,value=line.split(',')
                if int(pid)==worker:memory.append(int(value))
        statistics['sampled_Native_GPU_peak_MiB']=max(memory)if memory else None
    statistics['structure_groups']=[]
    for changed in (False,True):
        group=table[(table.X2_added+table.X2_removed>0)==changed]
        statistics['structure_groups'].append(dict(X2_set_changed=changed,plans=len(group),mean_Rate=float(group.rate_percent.mean()),
            negative_plans=int((group.rate_percent<0).sum())))
    return statistics,table,pd.DataFrame(gradients),pd.DataFrame(factors),pd.DataFrame(val)


def audit():
    start=json.loads((ROOT/'experiments/route5_bundles/baseline.json').read_text());rows=[]
    for name,original in start['sha256'].items():
        p=Path(name);current=hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else None
        rows.append(dict(file=name,before=original,after=current,unchanged=original==current,
            permitted_dispatcher_change=name.endswith('/models/utils/training/route5_phase1.py')))
    unexpected=[r for r in rows if not r['unchanged']and not r['permitted_dispatcher_change']]
    if unexpected:raise RuntimeError('保護対象の予期しない変更: '+str(unexpected))
    return rows


def gradient_variance(run,steps):
    # Adamの保存済み一次momentから使用勾配を再構成。丸め誤差を必ず検査/記録する。
    from models.modules.route5_bundle_policy import BundleEditingPolicy
    names=[n for n,p in BundleEditingPolicy().named_parameters()]
    prior=torch.load(run/'checkpoint_000000.pth',map_location='cpu');previous=prior['optimizer'];raw=[];clipped=[];errors=[];absolute=[];alignment=[]
    for row in steps:
        saved=torch.load(run/('checkpoint_%06d.pth'%row['step']),map_location='cpu');current=saved['optimizer']
        group=current['param_groups'][0];beta=group['betas'][0];values=[]
        for index in group['params']:
            moment=current['state'][index]['exp_avg'].double()
            before=previous['state'].get(index,{}).get('exp_avg',torch.zeros_like(moment)).double()
            values.append(((moment-beta*before)/(1-beta)).flatten().numpy())
        used=np.concatenate(values);norm=row['learning']['raw_L2'];scale=min(1.,1./(norm+1e-6))
        original=used/scale;clipped.append(used);raw.append(original)
        delta=np.concatenate([(saved['model'][name].double()-prior['model'][name].double()).flatten().numpy()for name in names])
        if norm>1e-6 and np.linalg.norm(delta)>0:alignment.append(float(-np.dot(original,delta)/(np.linalg.norm(original)*np.linalg.norm(delta))))
        error=abs(np.linalg.norm(original)-norm);absolute.append(error)
        if norm>1e-6:errors.append(error/norm)
        previous=current;prior=saved
    # 条件付きは1更新2 Actual。N Actualを平均する場合の分散係数も別記。
    views=len(steps[0]['views']);a=np.stack(raw);b=np.stack(clipped)
    return dict(approx_raw_gradient_trace_variance=float(np.var(a,axis=0,ddof=1).sum()),
        reconstructed_clipped_gradient_trace_variance=float(np.var(b,axis=0,ddof=1).sum()),
        equal_Actual_raw_variance_coefficient=float(views*np.var(a,axis=0,ddof=1).sum()),
        equal_Actual_clipped_variance_coefficient=float(views*np.var(b,axis=0,ddof=1).sum()),
        max_gradient_norm_relative_reconstruction_error=float(max(errors,default=0)),max_gradient_norm_absolute_reconstruction_error=float(max(absolute)),
        mean_actual_update_descent_cosine=float(np.mean(alignment)),fraction_updates_aligned_with_current_gradient=float(np.mean(np.array(alignment)>0)),
        note='保存Adam momentのfloat丸め誤差を含む近似再構成。独立同分布でない学習trajectoryの記述統計であり性能優越の証明ではない。')


def main():
    p=argparse.ArgumentParser();p.add_argument('--single',type=Path,required=True);p.add_argument('--conditional',type=Path,required=True)
    p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);runs={n:collect(r)for n,r in [('single',a.single),('conditional',a.conditional)]}
    for name,path in [('single',a.single),('conditional',a.conditional)]:runs[name][0].update(gradient_variance(path,jsonlines(path/'steps.jsonl')))
    protected=audit();quality=jsonlines(a.evaluation/'points.jsonl');evaluation=json.loads((a.evaluation/'completed.json').read_text())
    gate=json.loads((a.evaluation/'validation_gate.json').read_text());candidate_rows=[]
    for selection in evaluation['selection_records']:
        for c in selection['choices']:
            r=c['record'];candidate_rows.append(dict(source=selection['source'],voxel_size=selection['voxel_size'],role=selection['role'],candidate=c['name'],
                selected=c['name']==selection['winner'],Rate=r['rate_percent'],CD=r['CD'],objective=r['objective'],
                Add=r['operations']['Add'],Prune=r['operations']['Prune'],selection_seconds=selection['seconds'],
                new_Actual_encodes=selection['new_Actual_encodes'],selection_bits=selection['selection_bits']))
    q=[]
    for r in quality:
        base=next(b for b in quality if b['source']==r['source']and b['voxel_size']==r['voxel_size']and b['method']=='GT')
        q.append(dict(source=r['source'],role=r['role'],method=r['method'],voxel_size=r['voxel_size'],bits=r['bits'],bpp=r['bpp'],
            SOPA_bits=r['sopa_main_bits'],SLNE_bits=r['slne_side_bits'],wrapper_bits=r['wrapper_bits'],
            Actual_Rate=100*(r['bits']/base['bits']-1),D1=r['sparsepcgc_decoded_d1_psnr'],D2=r['sparsepcgc_decoded_d2_psnr'],
            delta_D1=r['sparsepcgc_decoded_d1_psnr']-base['sparsepcgc_decoded_d1_psnr'],delta_D2=r['sparsepcgc_decoded_d2_psnr']-base['sparsepcgc_decoded_d2_psnr'],
            CD_grid=r['CD_grid']))
    qt=pd.DataFrame(q);pilots=json.loads((ROOT/'experiments/route5_bundles/pilot_summary.json').read_text())
    # 同一Test/same-conditionの旧Route4実測を再利用。方式選択には利用しない。
    old_rows=jsonlines(Path('/data/maejima/log/20261202/route5_x2_final/rd/points.jsonl'));old_comparison=[]
    from experiments.route5_bundles.evaluate import matched_rate
    for point in q:
        original=next(r for r in quality if r['source']==point['source']and r['voxel_size']==point['voxel_size']and r['method']==point['method'])
        baseline=[r for r in old_rows if r['source']==point['source']and r['method']=='GT']
        point['matched_quality_D1_diagnostic']=matched_rate(original,baseline,'d1')
        point['matched_quality_D2_diagnostic']=matched_rate(original,baseline,'d2')
    qt=pd.DataFrame(q)
    for row in q:
        if row['role']!='test' or row['method']!='GT':continue
        old=next(r for r in old_rows if r['source']==row['source']and r['voxel_size']==row['voxel_size']and r['method']=='Route4_42')
        old_comparison.append(dict(source=row['source'],voxel_size=row['voxel_size'],method='prior_Route4_42',bits=old['bits'],
            Actual_Rate=100*(old['bits']/row['bits']-1),D1=old['sparsepcgc_decoded_d1_psnr'],D2=old['sparsepcgc_decoded_d2_psnr'],
            delta_D1=old['sparsepcgc_decoded_d1_psnr']-row['D1'],delta_D2=old['sparsepcgc_decoded_d2_psnr']-row['D2']))
    replay=[]
    for name in ('single','conditional'):
        path=Path('/data/maejima/log/20261202/route5_bundle_replay_%s01/replay.json'%name)
        if path.exists():
            for update in json.loads(path.read_text()):
                for index,view in enumerate(update['views']):
                    replay.append(dict(method=name,step=update['step'],view=index,**{k:v for k,v in view.items()if not isinstance(v,dict)}))
    source_refs=[]
    for relative,functions in [
        ('models/modules/hierarchical_sparse_encoder.py',['HierarchicalSparseEncoder','forward']),
        ('models/modules/route5_bundle_policy.py',['allocation','plan']),
        ('models/utils/pointcloud/route5_bundles.py',['BundleCatalogue','build_bundle','propose_bundles']),
        ('models/utils/training/route5_bundle_runtime.py',['evaluate_action','factor_losses','update','save_checkpoint','load_checkpoint']),
        ('models/utils/training/route5_bundle_training.py',['optimizer_step','validation','main']),
        ('models/utils/training/route5_x2_runtime.py',['evaluate_plan']),
        ('utils/bdrate/route5_x2_actual.py',['X2ActualCodec','worker']),
        ('models/utils/loss/exact_geometry_reference.py',['ExactGeometryReference','measure']),
        ('models/utils/loss/conditional_rd_metrics.py',['measure'])]:
        for node in ast.walk(ast.parse((ROOT/relative).read_text())):
            if isinstance(node,(ast.FunctionDef,ast.ClassDef))and node.name in functions:
                source_refs.append(dict(file=relative,symbol=node.name,line=node.lineno))
    prior=json.loads((ROOT/'experiments/route5_x2/final_report/final_facts.json').read_text())
    old_factor=json.loads(Path('/data/maejima/log/20261202/route5_x2_gradient_components/components.json').read_text())[0]
    before_after=[]
    for part in ('budget','composition','selection'):
        for role,stats in old_factor['component_statistics'][part].items():
            before_after.append(dict(method='old_X2_step3',factor=part,role=role,decisions=old_factor['decisions'],
                l2=stats['before_clip']['l2'],rms=stats['before_clip']['rms'],after_joint_clip_l2=stats['after_joint_clip']['l2']))
    for label,step in [('single',4),('conditional',2)]:
        for row in runs[label][3].to_dict('records'):
            if row['step']==step:before_after.append(dict(method='%s_step%d'%(label,step),decisions=8,**row))
    pilot_rows=[dict(experiment=experiment,method=method,**{k:v for k,v in stats.items()if k!='validation'})
        for experiment,methods in pilots['comparisons'].items()for method,stats in methods.items()]
    training_diagnostic_path=a.evaluation/'decode_check/training_oracle/diagnostic.json'
    training_diagnostic=json.loads(training_diagnostic_path.read_text())if training_diagnostic_path.exists()else None
    summaries=[dict(method=n,**{k:v for k,v in data[0].items()if not isinstance(v,(dict,list))})for n,data in runs.items()]
    facts=dict(runs={n:d[0]for n,d in runs.items()},prior=prior['summary'],pilot_comparisons=pilots,
        validation_gate=gate,independent_quality=q,training_best_sample_decode=training_diagnostic,prior_Route4_same_condition=old_comparison,
        trajectory_update=replay,gradient_examples=before_after,source_references=source_refs,protected_unexpected_changes=[],
        targets=dict(Actual_Rate=-10.,D1_BD_rate=-5.,D2_BD_rate=-5.),
        full_BD_rate_measured=False,performance_qualified=False,total_main_updates=sum(d[0]['updates']for d in runs.values()),
        reason='Bundle化と不偏推定は検証済み。性能目標・未知点群での学習効果は別判定。全域BD-rateは未測定。')
    save_json(a.output/'facts.json',facts)
    with pd.ExcelWriter(a.output/'results.xlsx',engine='openpyxl')as book:
        pd.DataFrame(summaries).to_excel(book,sheet_name='summary',index=False)
        for name,data in runs.items():
            for suffix,frame in zip(('plans','gradients','factor_grads','validation'),data[1:]):
                frame.to_excel(book,sheet_name=name+'_'+suffix,index=False);frame.to_csv(a.output/(name+'_'+suffix+'.csv'),index=False)
        qt.to_excel(book,sheet_name='Actual_quality',index=False)
        pd.DataFrame(candidate_rows).to_excel(book,sheet_name='Encoder_candidates',index=False)
        pd.DataFrame(gate['matched_quality_point_diagnostic']).to_excel(book,sheet_name='matched_quality_diagnostic',index=False)
        pd.DataFrame(old_comparison).to_excel(book,sheet_name='prior_Route4_reference',index=False)
        pd.DataFrame(replay).to_excel(book,sheet_name='trajectory_update',index=False)
        pd.DataFrame(before_after).to_excel(book,sheet_name='old_new_gradient_examples',index=False)
        pd.DataFrame(pilot_rows).to_excel(book,sheet_name='pilot_comparisons',index=False)
        if training_diagnostic:
            pd.DataFrame([dict(kind=label,**v)for label,v in training_diagnostic['quality'].items()]).to_excel(book,sheet_name='training_oracle_decode',index=False)
        pd.DataFrame([dict(method=n,**group)for n,data in runs.items()for group in data[0]['structure_groups']]).to_excel(book,sheet_name='X2_set_vs_Actual',index=False)
        pd.DataFrame(protected).to_excel(book,sheet_name='protected_hashes',index=False)
        pd.DataFrame(source_refs).to_excel(book,sheet_name='source_references',index=False)
    qt.to_csv(a.output/'Actual_quality.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for index,(name,data)in enumerate(runs.items()):
        means=data[1].groupby('step').mean(numeric_only=True);x=means.index
        axes[index,0].plot(x,means.Add,label='Add');axes[index,0].plot(x,means.Prune,label='Prune')
        share=means.Add/(means.Add+means.Prune).replace(0,np.nan)
        axes[index,1].plot(x,share,label='Add share (Keep undefined)');axes[index,1].plot(x,means.Keep_probability,label='Keep probability')
        for ax in axes[index]:ax.set_title(name);ax.set_xlabel('Optimizer update');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].set_ylabel('Actual X0 edits');axes[1,0].set_ylabel('Actual X0 edits')
    fig.tight_layout();fig.savefig(a.output/'operations.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for name,data in runs.items():
        t=data[1];g=data[2];s=t.groupby('step');x=s.size().index
        axes[0,0].plot(x,s.rate_percent.mean(),label=name);axes[0,1].plot(x,s.CD.mean(),label=name)
        axes[0,2].plot(x,s.charge.mean(),label=name)
        axes[1,0].plot(x,s.decisions.mean(),label=name);axes[1,1].plot(x,s['clip'].mean().rolling(8,min_periods=1).mean(),label=name)
        for role in ('encoder','policy'):
            z=g[g.role==role];axes[1,2].plot(z.step,z.relative_update,label=name+' '+role)
    for ax,label in zip(axes.flat,('Actual Rate (%)','Edited symmetric CD','Actual X0 edits','Learned Bundle choices','Clip fraction (8-update average)','Parameter relative update L2')):
        ax.set_xlabel('Optimizer update');ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(a.output/'learning.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for index,metric in enumerate(('D1','D2')):
        for role in ('validation','test'):
            for method in ('Bundle_greedy','Codec_in_loop'):
                t=qt[(qt.role==role)&(qt.method==method)];axes[index].scatter(t['delta_'+metric],t.Actual_Rate,label=role+' '+method,alpha=.65)
        axes[index].axhline(0,color='grey');axes[index].axvline(0,color='grey');axes[index].set_xlabel(metric+' PSNR difference (dB)');axes[index].set_ylabel('Same-condition Actual Rate (%)');axes[index].legend(fontsize=7)
    fig.suptitle('Actual single-condition diagnosis; NOT BD-rate');fig.tight_layout();fig.savefig(a.output/'quality.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,3));ax.set_xlim(0,13);ax.set_ylim(0,3);ax.axis('off')
    blocks=[('Fixed GT\nX0-X4 / Native',1),('Sparse Encoder\n7,296 parameters',3.2),('Shared Policy\n10,816 parameters',5.4),('<=8 Bundles\nlegal X0 Add/Prune',7.6),('Actual streams\nRate + edited CD',9.8)]
    for text,x in blocks:
        ax.text(x,1.8,text,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round',facecolor='#e4eff8',edgecolor='#326386'))
        if x<9.8:ax.annotate('',(x+1.33,1.8),(x+.78,1.8),arrowprops=dict(arrowstyle='->'))
    ax.annotate('Score-function gradient (no derivative through Actual codec)',(3.2,.5),(9.8,.5),ha='center',fontsize=10,arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.2'))
    ax.text(7.6,2.65,'Integer masks / remaining X0 budget updated after each Bundle',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(a.output/'architecture.png',dpi=160);fig.savefig(a.output/'architecture.svg');plt.close(fig)
    best_sample=runs['single'][1].sort_values('objective').iloc[0]
    structural_examples=runs['single'][1][(runs['single'][1].delta_N2<0)&(runs['single'][1].rate_percent>0)]
    count_example=structural_examples.iloc[0]if len(structural_examples)else None
    training_quality_text='最良学習sampleの復号診断は未実行。'
    if training_diagnostic:
        qualities=training_diagnostic['quality'];base=qualities['GT'];sample=qualities['sample']
        training_quality_text='学習中最良sampleの事後復号: Rate%+.9f%%、編集CD %.10g、D1 %.4f->%.4f dB、D2 %.4f->%.4f dB。通常greedy/独立Test結果ではない。'%(training_diagnostic['record']['rate_percent'],
            training_diagnostic['record']['CD'],base['sparsepcgc_decoded_d1_psnr'],sample['sparsepcgc_decoded_d1_psnr'],base['sparsepcgc_decoded_d2_psnr'],sample['sparsepcgc_decoded_d2_psnr'])
    compact_quality=qt.assign(cloud=qt.source.map(lambda x:Path(x).stem))[
        ['role','cloud','method','bits','Actual_Rate','D1','D2','delta_D1','delta_D2','matched_quality_D1_diagnostic','matched_quality_D2_diagnostic']]
    lines=['Route5 Bundle方式 最終実測報告','',
        '1. 結論',
        '長い位置選択列と条件付き2 Plan推定式を修正した。学習モジュール・損失倍率・clip上限は追加変更しない。',
        '以下の実測をもとに性能は未合格と判断する。圧縮損失-10%、D1/D2 BD-rate-5%の達成は主張しない。','',
        '2. 実施した学習（合計%d更新、128更新上限内）'%facts['total_main_updates']]
    for n,d in runs.items():
        s=d[0];lines.append('%s: %d updates / %d Plan、平均Rate %+.9f%%、最小 %+.9f%%、負%d/%d、CD %.10g、clip %.3f%%、最大選択%d回、最大実編集%d。'%(n,s['updates'],s['evaluated_plans'],s['mean_Rate'],s['min_Rate'],s['negative_plans'],s['evaluated_plans'],s['mean_CD'],100*s['clip_fraction'],s['max_decisions'],s['max_budget']))
        lines.append('  平均内部Step %.4fs / Actual1Plan %.4fs、CPU HWM %.2fMiB、Native GPU sample peak %sMiB。'%(s['mean_step_seconds'],s['mean_Actual_seconds'],s['CPU_HWM_MiB'],s.get('sampled_Native_GPU_peak_MiB')))
    lines+=['','3. 正しい比較型方策推定',
        '旧方式はlog p=log p(予算,配分)+sum_t log p(位置_t)へ共通の終端Costを掛けていた。長列の和が更新方向を支配し、global clipは全因子を一緒に縮める。',
        '旧step3: 2066選択、Policy L2は予算3.35194/配分4.99756/位置2828.82194。位置対全体cosine=0.999998。clip後予算L2は0.001090。',
        '新Single step4: 8選択、Policy L2は予算0.403529/配分0.193629/位置4.449201。clip後予算L2は0.080569。',
        '位置/予算比は旧例844、新例11。ただし異なるPlan・Cost・更新状態の例であり、同一trajectoryの厳密ablationではない。',
        'z=(予算,Add/Prune配分)、t1,t2は同じzから独立した位置列、C=3*Rate[%]+150*CD。',
        'g=((C1+C2)/2-b(GT))*grad log p(z|GT)+(C1-C2)/2*(grad log p(t1|z,GT)-grad log p(t2|z,GT))。',
        'bは現在action非依存の、同じframeの過去Cost EMA。共通因子を差分だけにすると予算/配分学習が消えるので分離。',
        '比較は条件付き位置列全体の差分であり、各Bundleの個別因果寄与を直接測定したものではない。',
        '生成器の乱数はtheta非依存。正確な条件付きcategorical log probabilityを保持。Actual/CD値は非微分のcost。',
        '有限分布の完全列挙で解析勾配と1e-12精度で一致。任意倍率や位置選択回数で勾配を割っていない。','',
        '4. 候補と実行',
        'Encoder7296+共有MLP10816=18112 params。X0-X4、Native GT context、編集中mask差分、残予算を利用。',
        'X2 Add/Prune、同一X3内X2交換、X2保持SR countの候補。1 Plan最大8 learned choices。',
        '各Bundle内はtheta非依存の局所ランダム生成。実X0数で課金、全Planを既存合法合成/Actual/CDで評価。',
        '参照範囲は不足時に複数近傍親へ拡がる。厳密な単一X3だけにBundle全体を限定していない。交換の各pairは同一X3。',
        'x2_addは粗いAddとSR Prune、x2_pruneは粗いPruneとSR Add、交換は同一親pairとSR残予算調整。Family名と全原子操作の種類は区別する。',
        'Native確率帯の被覆はuniform候補を残す候補生成設定で、良い操作という固定順位や強制採択ではない。',
        'GT埋め込みとNative観測は編集後SOPA再計算値ではない。編集途中に更新するのは整数占有mask/カウント。','',
        '4.1 残る制約の切り分け',
        '最大選択数は2106から8へ減少したが、Bundle内部の個々の位置は直接学習しない。複数親の効果が平均特徴と終端Costへ集約される制約が残る。',
        'X2集合が変化しないPlanは両主学習とも全件Rate=0だった。AE0/SR2では符号化座標が同じで、SR保存点数fieldの値が変わっても長さは固定。',
        'X2集合が変化したPlanでも負Rateは少数。Node数削減やGT高確率空Voxelの被覆だけではActual改善を保証しなかった。',
        'Single最小Cost sample: Add%d/Prune%d、deltaN2=%+d、deltaN3=%+d、bits差%+d、Rate%+.9f%%。'%(best_sample.Add,best_sample.Prune,best_sample.delta_N2,best_sample.delta_N3,best_sample.MINE_bits-best_sample.GT_bits,best_sample.rate_percent),
        ('一方step%dは%d編集でdeltaN2=%+dだがRate%+.9f%%。構造数だけの報酬は適切でない。'%(count_example.step,count_example.charge,count_example.delta_N2,count_example.rate_percent))if count_example is not None else 'Node数とActual rateは同一視しない。',
        'ValidationのKeep確率は約0.0476で、予算分布の正規化entropyはほぼ1。Keepへ高確率に崩壊した状態ではなく、僅差argmaxがKeep。',
        '少数の有効sampleを強める更新は実測できたが、未知frameのgreedy改善へ一般化していない。候補/表現/終端creditの制約をclipだけで解決したとは扱わない。','',
        '5. 推論評価',
        '学習済みgreedy単独と、Keep+greedy+3 sampleの有限Codec-in-loopを区別。選択基準はActual Rate+編集CD、PSNRではない。',
        '選択したmain/sideだけを送信し、NN/GT/候補番号はdecoderに不要。選択index追加bitsは0、通常wrapper584bitsは総bitsへ算入。',
        '未選択Planも今回decodeしているため探索時間にdecodeも含む。候補生成/符号化回数をExcelに保存。',
        '同じGT再利用時のKeep追加符号化は不要だが、等Actual比較のためSingle4件を別途identity encodeで照合。',
        '代表1件はmain/side/重みだけを渡す独立decoderで復号集合一致を照合。decode_check/verified.json参照。',
        'Validationの事前gate: 2系列以上でD1/D2同品質診断とも負、両平均-0.1%%以下。gate結果=%s。'%gate['expand_to_three'],
        'gate不成立時は9点へ拡張しない。単一点・3点診断をBD-rateと呼ばず、全域BD-rateは未計測。',
        'D1/D2はOriginal GT基準、MPEG pc_error v0.13.4、peak1023、dropdups2、GT Open3D KNN16推定法線。公式CTC法線との完全一致は未確認。','',
        training_quality_text,
        '編集CDを抑えてもSR復号品質が維持されるとは限らない。Rate+編集CDの二項学習は、復号D1/D2やBD-rateを直接最適化する目的関数ではない。','',
        '6. 保護と限界',
        '既存の変更はroute5_phase1.pyの明示bundles dispatcherだけ。Route1-4、旧X2、Native Codec、旧checkpoint/logをSHA照合。',
        '本体644テスト+独立helper2=646合格。旧Route1-4の全初期重み/buffer一致、ゼロ編集、Where単独gradient/Adam一致も確認。',
        '初回全テストで新fixtureのfingerprint属性不足1件が判明し、fixtureへ契約を追加して再実行した。実Codecの測定値は変更していない。',
        'Single64完了で比較予算を再配分する計画停止を行ったためfailure.jsonにはKeyboardInterruptが残る。数値エラーではない。旧記録は改変しない。',
        '初期prototype6 Actualは候補family分離修正前に停止。主比較に混ぜない。pilot比較は別表、主学習とは区別。',
        '同Actualでも予算サンプル分布とoptimizer更新数は異なる。単一seedの有限比較から方式の統計的優越は断定しない。',
        'raw勾配の分散低下だけでは採用しない。Adam保存momentからclip後勾配も近似再構成し、Actual当たり分散係数を別記した。',
        'rawの分散係数はSingle39.13/conditional3.38へ低下したが、clip後係数は約0.602/0.765で逆転した。効果を一つの分散値だけで評価しない。',
        '平均内部Step時間はEncoder+Plan+Actual+更新。GT cache読出し/Validation/MPEG/checkpoint書出しは別。CPU HWMは主processのみ。',
        'Codec-in-loop secondsはGT準備+推論+Actual符号化/復号の探索時間。追加のMPEG測定時間は含まない。未知入力のGT符号化は論理的に別途1回必要。',
        '旧X2対比の選択数/clip改善は確認できるが、同一候補・同一初期乱数trajectoryの因果ablationではない。',
        '新方式を既存最良圧縮モデルの代替として採用しない。Keep優位の候補分布と編集後context/SR品質予測不足が残る。',
        '512更新に延長しない。性能を改善せず、非ゼロ勾配/低clipだけを成功扱いにしない。','',
        '7. 詳細数値',pd.DataFrame(summaries).set_index('method').T.to_string(),compact_quality.to_string(index=False),
        '', '旧Route4_42参考（同じTest・同条件の既存実測。今回のTest調整に使っていない）',pd.DataFrame(old_comparison).to_string(index=False),
        '', '同一trajectoryの保存済み一更新前後の再評価（新規Actual/学習ではない）',pd.DataFrame(replay).to_string(index=False),
        '', '旧/新の勾配例（異なるPlan、L2・RMS・clip後）',pd.DataFrame(before_after).to_string(index=False),
        '', '予備比較（主学習に混ぜない）',pd.DataFrame(pilot_rows).to_string(index=False),
        '', '勾配L2/RMS、clip後、実更新、予算/配分/位置の分解はExcel/CSV参照。relative_updateは||delta_theta||2/||theta||2。',
        '同品質診断のKeepの1e-13%程度の非ゼロはlog/指数変換の浮動小数誤差であり、圧縮改善とは扱わない。元値も保存する。',
        '学習曲線: learning.png。単一条件Rateと復号品質差: quality.png。これらはRD曲線/BD-rateではない。',
        '', '8. ソースコード根拠と依存関係',pd.DataFrame(source_refs).to_string(index=False),
        '新規4 core fileとroute5_phase1.pyの明示分岐。Encoder/Actual/CD/合法合成/階層APIは既存を再利用。',
        '新規experiments内の比較管理・再計算・描画は訓練Networkへimportしない。',
        'CLIと実測出力先・再現手順は../README.txt。旧Routeは変更しない。','',
        '9. 採否と次の最小範囲',
        '機構として保持するのは少数Bundleの正確なcategorical log probabilityと共通/条件付き因子の正しい推定。性能が改善した方式としては採用しない。',
        'Phase2.6の有限Oracle最良は別frame longdress1052で-0.611372%、CD .001587025、D1 -0.0884dB/D2 -0.1076dBだった。今回の最良sampleはその符号量改善を上回らない。',
        'Oracle/別frame/別予算の値を通常学習の同条件比較と扱わない。旧Route4_42の同じTestの実測比較は上記表を参照。',
        '今後はbuild_bundle内の広い親領域の一括ランダム配置と、plan内の平均埋め込み/16記述特徴での情報欠落を先に検証する。',
        '既存Encoderを再利用した候補局所差分表現なら学習モジュールを増やさず検討できるが、Actual/品質の改善は未確認。根拠なく実装・採用しない。',
        'BD-rateを目標とするには、編集CDとSR復号品質の不一致を解消する教師/評価の検証が必要。今回は二項損失を守り、この問題を追加Lossで隠していない。',
        '負Rate候補が稀なまま512更新へ延長せず終了。有限候補から大域的な不可能性を断定しない。']
    (a.output/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    manifest={str(f.relative_to(a.output)):hashlib.sha256(f.read_bytes()).hexdigest()for f in a.output.rglob('*')if f.is_file()}
    save_json(a.output/'manifest.json',manifest)
    print(a.output)


if __name__=='__main__':main()
