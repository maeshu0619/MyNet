"""Collect measured independent checks without promoting them to a benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
from openpyxl import Workbook


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args(); opt.out.mkdir(exist_ok=False)
    book=Workbook(); book.remove(book.active)
    summary=book.create_sheet('ShortTraining')
    summary.append(['diagnostic run','steps','negative Actual steps','certified profitable steps',
        'first 12 Actual mean %','last 12 Actual mean %','Actor clip fraction',
        'warm median seconds','initial validation mean BD %','final validation mean BD %','Actor score unit','initial Amount std'])
    conditions=book.create_sheet('TrainingConditions')
    conditions.append(['run','AE','SR','n','Actual mean %','Geometry mean','RD mean',
        'Add mean %','Prune mean %','Adjust mean %'])
    gradients=book.create_sheet('Gradients')
    gradients.append(['run','module','mean L2 before clip','mean L2 after clip','mean RMS after clip',
        'mean parameter update L2','mean relative update','compression source L2','geometry source L2','RD source L2'])
    timing=book.create_sheet('Timing')
    timing.append(['run','phase','mean seconds excluding first step','median seconds excluding first step'])
    memory=book.create_sheet('ProcessMemory')
    memory.append(['run','own main+children peak GPU MiB from nvidia-smi','own main+children peak RSS MiB',
                   'student torch allocator peak MiB; excludes teacher/context'])
    validation=book.create_sheet('FixedValidation')
    validation.append(['run','episode','frame','AE','SR','voxel','Actual %','baseline bpp','MINE bpp',
        'baseline D1 PSNR','MINE D1 PSNR','baseline D2 PSNR','MINE D2 PSNR'])
    result=dict(scope='one-frame 60-step sanity experiments; NOT convergence, final benchmark or BD-rate success',runs={})
    for name in ('simple_learning','final_independent','final_correlated','final_scaled','final_broad_amount'):
        root=opt.root/name/'checkpoints/simple_route_v1'
        rows=jsonl(root/'steps.jsonl')
        if not rows:continue
        values=[json.loads(p.read_text()) for p in sorted(root.glob('validation_*.json'))]
        initial=values[0]['mean_bd'] if values else None
        final=values[-1]['mean_bd'] if len(values)>1 else None
        record=dict(steps=len(rows),negative_actual=sum(r['actual_percent']<0 for r in rows),
            profitable=sum(r['gradients']['profitable'] for r in rows),
            first_12_actual=float(np.mean([r['actual_percent'] for r in rows[:12]])),
            last_12_actual=float(np.mean([r['actual_percent'] for r in rows[-12:]])),
            actor_clip_fraction=float(np.mean([r['gradients']['actor_clipped'] for r in rows])),
            warm_median_seconds=float(np.median([r['seconds']['total'] for r in rows[1:]])),
            initial_validation_bd=initial,final_validation_bd=final,
            actor_score_unit=rows[-1]['gradients'].get('actor_score_unit',1.),
            initial_amount_std=json.loads((root/'effective_args.json').read_text())['simple_initial_amount_std'])
        summary.append([name,*record.values()]); result['runs'][name]=record
        for ae,sr in ((1,0),(0,1),(1,1),(0,2),(1,2),(0,3)):
            group=[r for r in rows if (r['condition']['scale_ae'],r['condition']['scale_sr'])==(ae,sr)]
            if not group:continue
            conditions.append([name,ae,sr,len(group),
                *[float(np.mean([r[k] for r in group])) for k in ('actual_percent','geometry')],
                float(np.mean([r['objective']['rd_loss'] for r in group])),
                *[float(np.mean([r['action']['executed_counts'][op]/r['input_voxels']*100 for r in group]))
                  for op in ('Add','Prune','Adjust')]])
        for role in rows[-1]['gradients']['modules']:
            keys=('before_clip_l2','after_clip_l2','after_clip_rms','update_l2','relative_update')
            aggregates=[]
            for key in keys:
                entries=[r['gradients']['modules'][role][key] for r in rows
                         if role in r['gradients']['modules'] and r['gradients']['modules'][role][key] is not None]
                aggregates.append(float(np.mean(entries)) if entries else None)
            sources=[]
            for source in ('compression','geometry','rd'):
                entries=[r['gradients']['source_gradient_l2'][source][role] for r in rows
                         if role in r['gradients']['source_gradient_l2'][source]]
                sources.append(float(np.mean(entries)) if entries else None)
            gradients.append([name,role,*aggregates,*sources])
        resources=jsonl(opt.root/(name+'.resources.jsonl'))
        memory.append([name,*[max((sum(r[key].values()) for r in resources),default=None)
                             for key in ('gpu_mib','rss_mib')],max(r['gpu_peak_mb'] for r in rows)])
        for phase in rows[-1]['seconds']:
            entries=[r['seconds'][phase] for r in rows[1:]]
            timing.append([name,phase,float(np.mean(entries)),float(np.median(entries))])
        for value in values:
            for frame in value['frames']:
                for p in frame['points']:
                    c=p['condition']
                    validation.append([name,value['episode'],frame['frame'],c['scale_ae'],c['scale_sr'],c['voxel_size'],
                        *[p[k] for k in ('actual_percent','baseline_bpp','mine_bpp','baseline_d1','mine_d1','baseline_d2','mine_d2')]])
    probes=book.create_sheet('HandChosenActualProbes')
    probes.append(['diagnostic only; NOT learned performance','AE','SR','profile','ratios','Actual %','Geometry',
                   'D1 MSE baseline','D1 MSE MINE','D2 MSE baseline','D2 MSE MINE'])
    for r in jsonl(opt.root/'action_space/actual.jsonl'):
        probes.append(['training-frame finite probe',r['condition']['scale_ae'],r['condition']['scale_sr'],r['profile'],
            str(r['ratios']),r['actual_percent'],r['edit_geometry']['chamfer'],
            *[r[side]['sparsepcgc_decoded_'+metric+'_mse'] for metric in ('d1','d2') for side in ('baseline','mine')]])
    notes=book.create_sheet('Scope')
    for line in (result['scope'],'D1/D2: Original GT versus final actual decoded cloud; same MPEG settings.',
            'Estimated GT normals: Open3D KNN16, not official CTC normals.',
            'No improvement or -5% guarantee follows from nonzero gradients or these short runs.',
            'Legacy numerical comparison: ../legacy_numerical_regression.json',
            'Standalone evaluation including its own Excel: ../continued_20261123/bd_evaluation/',
            'Hand-chosen probes are not Network predictions, initialization, or evaluation results.'):
        notes.append([line])
    design=book.create_sheet('Route3Design')
    for row in (
        ('component','purpose / formula'),
        ('State','32 frozen GT/native/condition features -> Linear32/SiLU/Linear32/SiLU'),
        ('Actor','3 continuous Amount means + 3x16 Where coefficient means; six condition offsets'),
        ('Exploration','Full-rank correlated 3D Amount Gaussian + independent Where; exact joint score'),
        ('Amount','floor(N * max_operation_ratio * sigmoid(z_op)); no minimum count'),
        ('Where','legal local sites / whole-coded-cell groups ranked once by learned feature coefficients'),
        ('Execution','one joint complete Plan; exact conflicts, bbox protection, Adjust Linf<=1 grid voxel'),
        ('Objective','J = w_com * 100*(B_MINE/B_GT-1) + lambda*max(G-tau,0) + RD_aux_weight*RD'),
        ('Gradient','(J-J_no_edit-V(state)).detach() * log pi(z|state) / fixed_score_unit'),
        ('Value','state-only baseline; fresh Actual cost regression in fixed cost units; separate optimizer'),
        ('Replay','profitable training latents only; separate auxiliary likelihood regression; stale RD labels excluded'),
        ('Inference','deterministic learned means; stripped weights-only export; no replay, best Plan or oracle'),
        ('Runtime','unchanged codec; persistent teacher process; immutable full GT/native caches; no point subsampling'),
        ('Routes','default/False/1 = original False; True/2 = original True; 3 = experimental compact policy'),
        ('Limits','nonnegative integer physical GT currently required; SparsePCGC dense_lossy only'),
        ('Unproven','-5% compression or BD-rate, broad generalization and long-term convergence are NOT established')):
        design.append(row)
    for sheet in book:
        sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
    with (opt.out/'summary.json').open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    with (opt.out/'verification.xlsx').open('xb') as handle:book.save(handle)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
