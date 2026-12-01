"""Full-precision tables/plots from saved Phase2.6 results. No codec execution."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    here=Path(__file__).resolve().parent;study=here/'actual_study';out=here/'report_data';out.mkdir(exist_ok=False)
    completed=json.loads((study/'completed.json').read_text());matrix=completed['records'];ablations=completed['ablation']
    unknown=json.loads((here/'unknown_probe/completed.json').read_text())['records'];all_cases=matrix+ablations+unknown
    quality=json.loads((here/'decoded_quality/completed.json').read_text())['records']
    order=json.loads((study/'ordering/completed.json').read_text())['records']
    pairs=[];levels=[];cases=[];interactions=[];qrows=[]
    for mode in ('canonical','reverse','shuffle_37'):
        a=next(x for x in order if x['order']==mode and x['label']=='GT');b=next(x for x in order if x['order']==mode and x['label']=='MINE')
        nll=b['stream']['total_integer_CDF_NLL']-a['stream']['total_integer_CDF_NLL'];physical=b['actual']['bits']-a['actual']['bits']
        pairs.append(dict(order=mode,GT_bits=a['actual']['bits'],MINE_bits=b['actual']['bits'],delta_bits=physical,
            rate_percent=100.*physical/a['actual']['bits'],NLL_delta=nll,arithmetic_bits_delta=b['stream']['total_arithmetic_bits']-a['stream']['total_arithmetic_bits'],
            coding_residual_delta=physical-nll,outer_header_delta=b['stream']['outer_header_bits']-a['stream']['outer_header_bits'],
            stage_header_delta=b['stream']['total_stage_header_bits']-a['stream']['total_stage_header_bits'],
            coarsest_delta=b['stream']['coarsest_bits']-a['stream']['coarsest_bits'],side_delta=b['stream']['side_bits']-a['stream']['side_bits'],
            GT_decoded_set_difference=a['decoded_symmetric_difference_from_canonical'],MINE_decoded_set_difference=b['decoded_symmetric_difference_from_canonical']))
    for r in all_cases:
        before=r['before_counts'][0];after=r['after_counts'][0];op=r['operations'];ctx=r['context']
        row=dict(case=r['case'],frame=r['frame'],budget=r['budget'],profile=r['profile'],GT_bits=r['GT_bits'],MINE_bits=r['MINE_bits'],
            rate_percent=r['rate_percent'],edit_CD=r['CD'],Add=op['Add'],Prune=op['Prune'],events=op['selected_events'],
            delta_N0=after[0]-before[0],delta_N1=after[1]-before[1],delta_N2=after[2]-before[2],
            delta_N3=after[3]-before[3],delta_N4=after[4]-before[4],new_X2=r['hierarchy_delta'][2]['added'],removed_X2=r['hierarchy_delta'][2]['removed'],
            parent_masks_changed_X3=r['hierarchy_delta'][3]['mask_changes'],
            NLL_delta=ctx['NLL_delta'],fixed_CDF_delta=ctx['fixed_CDF_label_delta'],context_delta=ctx['recomputed_context_delta'],
            topology_delta=ctx['topology_delta'],unchanged_label_symbols_with_changed_CDF=ctx['unchanged_labels_changed_CDF'],
            within_CD_ceiling=r['within_provisional_CD_ceiling'],
            configured_budget_probability=r.get('configured_budget_probability'),ordered_policy_log_probability=r.get('ordered_policy_log_probability'))
        cases.append(row)
        for l in r['stream']['levels']:
            levels.append(dict(case=r['case'],level=l['level'],X0_level=l['X0_level'],physical_bits=l['physical_bits'],
                header_bits=l['header_bits'],arithmetic_bits=l['arithmetic_bits'],NLL=l['integer_CDF_NLL'],coding_residual=l['coding_residual_bits']))
    for f in (0,1):
        joint=next(r for r in matrix if r['frame']==f and r['budget']==1024 and r['profile']=='favourable_mix')
        add=next(r for r in ablations if r['frame']==f and r['profile']=='interaction_Add')
        prune=next(r for r in ablations if r['frame']==f and r['profile']=='interaction_Prune')
        interactions.append(dict(frame=f,joint_delta_bits=joint['MINE_bits']-joint['GT_bits'],
            Add_only_delta_bits=add['MINE_bits']-add['GT_bits'],Prune_only_delta_bits=prune['MINE_bits']-prune['GT_bits'],
            interaction_bits=joint['MINE_bits']-add['MINE_bits']-prune['MINE_bits']+joint['GT_bits'],
            interaction_NLL=joint['context']['NLL_delta']-add['context']['NLL_delta']-prune['context']['NLL_delta']))
    for r in quality:
        qrows.append(dict(case=r['case'],tag=r['tag'],rate_percent=r['rate_percent'],edit_CD=r['CD'],decoded_CD=r['decoded_CD'],
            GT_D1_PSNR=r['quality']['GT']['sparsepcgc_decoded_d1_psnr'],MINE_D1_PSNR=r['quality']['MINE']['sparsepcgc_decoded_d1_psnr'],
            delta_D1_PSNR=r['delta_D1_PSNR'],GT_D2_PSNR=r['quality']['GT']['sparsepcgc_decoded_d2_psnr'],
            MINE_D2_PSNR=r['quality']['MINE']['sparsepcgc_decoded_d2_psnr'],delta_D2_PSNR=r['delta_D2_PSNR']))
    tables={'ordering':pairs,'cases':cases,'level_bits':levels,'interactions':interactions,'quality':qrows}
    for name,rows in tables.items():
        with(out/(name+'.csv')).open('x',newline='')as handle:
            w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from openpyxl import Workbook
    book=Workbook();book.remove(book.active)
    for name,rows in tables.items():
        sheet=book.create_sheet(name);sheet.append(list(rows[0]));sheet.freeze_panes='A2';sheet.auto_filter.ref='A1:'+__import__('openpyxl').utils.get_column_letter(len(rows[0]))+str(len(rows)+1)
        for row in rows:sheet.append(list(row.values()))
        for column in sheet.columns:sheet.column_dimensions[column[0].column_letter].width=24
    book.save(out/'results.xlsx')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field,ylabel,name in [('rate_percent','Actual total stream change [%]','budget_rate.png'),('CD','Edited-vs-GT squared Chamfer','budget_CD.png')]:
        fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        for f,ax in enumerate(axes):
            for profile,label in [('policy_conditional','Budget-conditional Policy'),('favourable_mix','Native-stratum diagnostic'),('SR_control','X2-preserving SR control')]:
                rows=sorted([r for r in matrix if r['frame']==f and r['profile']==profile],key=lambda r:r['budget'])
                ax.plot([r['budget']for r in rows],[r[field]for r in rows],marker='o',label=label)
            ax.axhline(0,color='black',linewidth=.7);ax.set_xscale('log',base=2);ax.set_xticks([32,128,512,1024]);ax.set_xticklabels(['32','128','512','1024'])
            ax.set_title(['longdress1052','loot1001'][f]);ax.set_xlabel('X0 editing budget');ax.set_ylabel(ylabel);ax.grid(alpha=.25)
            if field=='CD':ax.axhline(.001,color='gray',linestyle='--',label='Provisional CD ceiling')
        axes[0].legend(fontsize=7);fig.suptitle('AE=0 / SR=2 / voxel=1: editing-budget diagnostic, NOT an RD curve',fontsize=10)
        fig.savefig(out/name,dpi=180);plt.close(fig)
    rollups={}
    for profile in ('policy_conditional','favourable_mix','SR_control'):
        rows=[r for r in matrix if r['profile']==profile]
        rollups[profile]=dict(tested=len(rows),negative_R=sum(r['rate_percent']<0 for r in rows),
            negative_R_and_CD_ceiling=sum(r['rate_percent']<0 and r['CD']<=.001 for r in rows))
    files=sorted((here/'actual_study').glob('**/codec/result.json'))+sorted((here/'unknown_probe').glob('**/codec/result.json'))
    if len(files)>40:raise ValueError('Actual budget exceeded')
    ledger=[dict(result=str(p.relative_to(here)),bits=json.loads(p.read_text())['bits'])for p in files]
    with(out/'actual_ledger.csv').open('x',newline='')as handle:
        w=csv.DictWriter(handle,fieldnames=['result','bits']);w.writeheader();w.writerows(ledger)
    summary=dict(ordering=pairs,cases=cases,interactions=interactions,quality=qrows,discovery_in_finite_sample=rollups,
        new_encodes=len(files),new_decode_only=len(quality),new_encodes_with_decode=6,training_steps=0,
        performance_qualified=False,BD_rate_measured=False,Phase3_recommended=False,
        limitations=['Two training frames, one seed per profile; no global optimality claim','Quality drops do not alone determine BD-rate; multi-point RD evaluation required',
        'The .001 edited-CD ceiling is provisional, not a certified visual-quality standard','Ordered trajectory log probabilities are not unordered-plan marginal probabilities'])
    with(out/'summary.json').open('x')as handle:json.dump(summary,handle,indent=2)
    print('New encodes',len(files),'discoveries',rollups)


if __name__=='__main__':main()
