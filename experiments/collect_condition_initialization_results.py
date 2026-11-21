"""Collect existing measured artifacts; no codec execution or model fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def training_rows(folder):
    return read_lines(next((folder/'checkpoints').rglob('compression_conditions.jsonl')))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    r=opt.experiment
    all_rows=read_lines(r/'survey_longdress/actual.jsonl')+read_lines(r/'survey_fine/actual.jsonl')
    calibration=json.loads((r/'calibration/summary.json').read_text())
    before,after=training_rows(r/'true_before'),training_rows(r/'true_initialized')
    gradients=read_lines(r/'true_initialized/gradients.jsonl')
    bd=read_lines(r/'bd_initialized_fixed/rd_points.jsonl')
    bd_export=json.loads((r/'bd_initialized_fixed/summary.json').read_text())
    # The original CLI used test_BDrate.py's example date/name defaults for an
    # explicit nonstandard experimental checkpoint path. Correct labels in a
    # NEW derived export; never rewrite the measurements or original logs.
    experiment_stamp=next((r/'true_initialized/logs').rglob('*.txt')).stem
    identity=dict(model_date='20261121',model_time=experiment_stamp,model_name='experimental_model_6steps')
    bd=[dict(row,**identity) for row in bd]
    bd_summary=[dict(row,**identity) for row in bd_export['summary']]
    bd_metadata=dict(bd_export['metadata'],**identity)
    bd_metadata['evaluation_status']=json.loads((r/'bd_initialized_fixed/run_status.json').read_text())
    bd_metadata['label_correction']='Explicit experimental checkpoint, not the example 20261104/174041 model. Raw measurement values unchanged.'
    bd_metadata['raw_artifacts']=str(r/'bd_initialized_fixed')
    from utils.bdrate.curves import bd_rate
    sensitivity={}
    for metric in ('d1','d2'):
        a=[x for x in bd if x['series']=='Baseline'];b=[x for x in bd if x['series']=='MINE']
        sensitivity[metric]=bd_rate([x['bpp'] for x in a],[x[metric+'_psnr'] for x in a],
            [x['bpp'] for x in b],[x[metric+'_psnr'] for x in b],method='pchip')
    from utils.bdrate.report import write_report
    corrected=opt.out/'bd_experimental6steps';corrected.mkdir()
    write_report(corrected,bd,bd_summary,bd_export['sampling'],bd_metadata)
    baseline={v['rate_index']:v for v in bd if v['series']=='Baseline'}
    inference=[]
    for row in bd:
        if row['series']!='MINE':continue
        b=baseline[row['rate_index']]
        inference.append(dict(condition=row['parameters'],actual_percent=100*(row['bits']/b['bits']-1),
            baseline_bits=b['bits'],mine_bits=row['bits'],original_points=b['original_points'],
            d1_psnr_delta=row['d1_psnr']-b['d1_psnr'],d2_psnr_delta=row['d2_psnr']-b['d2_psnr'],
            stream_delta_percent={k:100*(row[k]-b[k])/b['bits'] for k in ('sopa_main_bits','slne_side_bits','wrapper_bits')}))
    comparison=[]
    for a,b in zip(before,after):
        comparison.append(dict(frame=a['frame'],condition=a['condition'],
            before_actual=a['actual_percent'],after_actual=b['actual_percent'],
            before_geometry=a['precodec_geometry'],after_geometry=b['precodec_geometry'],
            before_counts=a['counts'],after_counts=b['counts']))
    from models.utils.training.compression_conditions import SPARSE_CONDITIONS
    finite_best=[]
    for ae,sr in SPARSE_CONDITIONS:
        own=[x for x in all_rows if (x['ae'],x['sr'])==(ae,sr)]
        best=min(own,key=lambda x:x['actual_percent'])
        b,m=best['baseline'],best['mine']
        finite_best.append(dict(ae=ae,sr=sr,patterns=len(own),profile=best['profile'],actual_percent=best['actual_percent'],
            edit_geometry=best['edit_geometry'],baseline_d1_mse=b['sparsepcgc_decoded_d1_mse'],
            mine_d1_mse=m['sparsepcgc_decoded_d1_mse'],baseline_d2_mse=b['sparsepcgc_decoded_d2_mse'],
            mine_d2_mse=m['sparsepcgc_decoded_d2_mse'],
            d1_psnr_delta=m['sparsepcgc_decoded_d1_psnr']-b['sparsepcgc_decoded_d1_psnr'],
            d2_psnr_delta=m['sparsepcgc_decoded_d2_psnr']-b['sparsepcgc_decoded_d2_psnr'],
            stream_delta_percent={k:100*(m[k]-b[k])/b['bit'] for k in
                ('sparsepcgc_sopa_main_bits','sparsepcgc_slne_bits','sparsepcgc_wrapper_bits')}))
    latest=Path('/data/maejima/log/20261121/MyNetwork_train/SparsePCGC/170429.txt')
    rd=[json.loads(s.split(': ',1)[1]) for s in latest.read_text().splitlines() if s.startswith('ConditionalRDObjective: ')]
    old=Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_epi_metrics.csv')
    old_rows=list(csv.DictReader(old.open()))
    checks={}
    before_sources=json.loads((r/'source_before.json').read_text())
    changed=[name for name,sha in before_sources.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    checks['modified_existing_sources']=changed
    checks['train_py_unchanged']='train.py' not in changed
    checks['false_route']=json.loads((r/'false_equivalence.json').read_text())
    checks['bd_status']=json.loads((r/'bd_initialized_fixed/run_status.json').read_text())
    from types import SimpleNamespace
    from models.utils.training.conditional_progress import ConditionalProgress
    from models.utils.training.conditional_initialization import anneal_controls
    import torch
    tracker=ConditionalProgress();actor=torch.nn.Linear(1,1)
    args=SimpleNamespace(multi_condition_training=True,conditional_anneal_exploration=True,
        conditional_design='recovered',conditional_voxel_sizes=[1.],
        sparsepcgc_scale_ae=0,sparsepcgc_scale_sr=2,sparsepcgc_voxel_size=1.,
        conditional_broad_observations=1200,conditional_refine_observations=3600,_conditional_progress=tracker)
    schedule=[]
    for updates in (0,600,1200,2400,3600,4800):
        tracker.triple_updates={(0,2,1.):updates}
        controls={k:torch.tensor(v,requires_grad=True) for k,v in
            dict(native_std=1.,where_temperature=1.,amount_temperature=1.,fine_std=.3,uniform_fraction=.1).items()}
        values=anneal_controls(controls,actor,args)
        schedule.append(dict(condition_updates=updates,**{k:float(v) for k,v in values.items()}))
    report=dict(source_commit=(r/'head.txt').read_text().strip(),checks=checks,
        measured_heuristic_plans=len(all_rows),calibration_training_frames=sorted(set(x['frame'] for x in all_rows)),
        finite_heuristic_best=finite_best,manifest_used=str(r/'calibration/initialization.json'),
        diagnostic_96_profile_selections_without_noop=calibration['oracle_bd_rate'],
        training_six_step_comparison=comparison,
        mean_training_before=sum(x['actual_percent'] for x in before)/len(before),
        mean_training_initialized=sum(x['actual_percent'] for x in after)/len(after),
        initialized_training_gradients=gradients,inference_unseen_in_six_step_training=inference,
        bd_rate_experimental_6steps=[x for x in bd_summary if x.get('cloud')=='DATASET_MEAN'],
        bd_interpolation_sensitivity=sensitivity,
        bd_excel=str(corrected/'results.xlsx'),
        old_final_episodes=old_rows[-3:],
        latest_rd_teacher_coverage=dict(steps=len(rd),available=sum(x.get('rd_reference',{}).get('available',False) for x in rd),
            zero_rd_loss=sum(x.get('rd_loss')==0 for x in rd)),
        schedule_logic_test_not_measured_training=schedule,
        limitations=['Heuristic calibration is one training frame and finite profiles, not a global bound.',
            'The original 96-profile diagnostic excludes no-op; the separate extended pointwise selection includes measured Baseline as no-op.',
            'The initialization proxy 3*C+150*direct_edit_Chamfer is not the full production loss.',
            'Six training Steps and one independent-from-these-Steps frame cannot establish convergence or dataset generalization.',
            'Large nonzero policy gradients and clipping persist; an update is not proof of useful learning.',
            'The initializer is opt-in; the default True change only anneals learned noise by real condition updates.',
            'The six-point BD protocol uses estimated GT KNN16 normals, not official CTC normals.',
            'No claim of -5% BD-rate or -5% rate in every AE/SR condition is supported.'])
    extended=r/'verification_final_20261122/extended_oracle_with_noop.json'
    if extended.is_file():report['finite_pointwise_RD_selection_including_noop']=json.loads(extended.read_text())
    (opt.out/'report.json').write_text(json.dumps(report,indent=2))
    from openpyxl import Workbook
    wb=Workbook();ws=wb.active;ws.title='HeuristicActual'
    ws.append(['AE','SR','Profile','Add ratio','Prune ratio','Adjust ratio','Actual %','Edit Chamfer',
        'Baseline bits','MINE bits','Baseline D1 PSNR','MINE D1 PSNR','Baseline D2 PSNR','MINE D2 PSNR',
        'Baseline decoded Chamfer','MINE decoded Chamfer','Baseline max distance','MINE max distance'])
    for x in all_rows:
        b,m=x['baseline'],x['mine']
        ws.append([x['ae'],x['sr'],x['profile']['name'],*x['profile']['ratios'],x['actual_percent'],x['edit_geometry']['chamfer'],
            b['bit'],m['bit'],b['sparsepcgc_decoded_d1_psnr'],m['sparsepcgc_decoded_d1_psnr'],
            b['sparsepcgc_decoded_d2_psnr'],m['sparsepcgc_decoded_d2_psnr'],
            b['sparsepcgc_decoded_chamfer'],m['sparsepcgc_decoded_chamfer'],
            b['sparsepcgc_decoded_max_distance'],m['sparsepcgc_decoded_max_distance']])
    ws=wb.create_sheet('ActualTraining6Steps')
    ws.append(['Frame','AE','SR','Before Actual %','Initialized Actual %','Before geometry','Initialized geometry'])
    for x in comparison:ws.append([x['frame'],x['condition']['scale_ae'],x['condition']['scale_sr'],
        x['before_actual'],x['after_actual'],x['before_geometry'],x['after_geometry']])
    ws=wb.create_sheet('UnseenFrameInference')
    ws.append(['AE','SR','Actual %','D1 PSNR delta','D2 PSNR delta','Baseline bits','MINE bits'])
    for x in inference:ws.append([x['condition']['scale_ae'],x['condition']['scale_sr'],x['actual_percent'],
        x['d1_psnr_delta'],x['d2_psnr_delta'],x['baseline_bits'],x['mine_bits']])
    for ws in wb:
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    wb.save(opt.out/'research_results.xlsx')
    files=[r/'source_before.json',r/'calibration/initialization.json',
        r/'survey_longdress/actual.jsonl',r/'survey_fine/actual.jsonl',r/'bd_initialized_fixed/rd_points.jsonl',
        opt.out/'report.json',opt.out/'research_results.xlsx']
    (opt.out/'manifest.json').write_text(json.dumps({str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files},indent=2))
    print('Measured heuristic Plans:',len(all_rows))
    print('True six-Step Actual mean:',report['mean_training_before'],'->',report['mean_training_initialized'])
    print('RD teacher available:',report['latest_rd_teacher_coverage'])
    print('Results:',opt.out)


if __name__=='__main__':main()
