"""Latest-revision numerical/resume checks and bounded evaluation/inference CLI tests."""
import json,hashlib,time,subprocess,sys,re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=Path('/data/maejima/log/independent_experiments')
DEV='development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df'
def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def canonical_references(root,refs):
    # The inherited key intentionally hashes the absolute input file + q.
    # Across TWO different Runs compare by source-content-ID/q, not directory.
    result={};matched=set()
    for p in (root/'live_inputs').rglob('grid.ply'):
        q=float(p.parent.name)
        for path in [str(p),str(p.resolve()),p,p.resolve()]:
            key=hashlib.sha256(repr((path,q)).encode()).hexdigest()
            if key in refs:
                result[str(p.relative_to(root))]=refs[key];matched.add(key)
    # Identity quantization deliberately uses original PLY bytes (the proposal
    # reservoir seed), rather than a rewritten grid with different byte hash.
    protocol=json.loads((root/'protected/protocol.json').read_text())
    for rows in protocol.values():
        if not isinstance(rows,list):continue
        for row in rows:
            if not isinstance(row,dict) or 'entry' not in row:continue
            e=row['entry'];key=hashlib.sha256(repr((str(Path(e['source']).resolve()),1.)).encode()).hexdigest()
            if key in refs:
                result[f"live_inputs/{e['source_sha256']}/1.0/grid.ply"]=refs[key];matched.add(key)
    if len(matched)!=len(refs):raise ValueError('Every reference must map to its real source-ID/width; no unmatched references ignored')
    return result
def call(label,argv):
    cmd=[sys.executable,'-B',str(OUT/'formal.py')]+argv
    (OUT/(label+'_command.json')).write_text(json.dumps(cmd,indent=2))
    with (OUT/(label+'.log')).open('x') as f:r=subprocess.run(cmd,cwd=str(REPO),stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Submission CLI failed: '+label)
def main():
    deadline=time.monotonic()+7200
    while True:
        p=OUT/'submission_smoke_roots.json';roots=json.loads(p.read_text()) if p.exists() else []
        if len(roots)==2:break
        if time.monotonic()>deadline:raise TimeoutError('Bounded smoke test deadline')
        time.sleep(5)
    roots={x['kind']:Path(x['root']) for x in roots};a=roots['submission_continuous'];b=roots['submission_split']
    x=torch.load(a/'curve_000002.pth',map_location='cpu');y=torch.load(b/'curve_000002.pth',map_location='cpu')
    old=torch.load(BASE/'report44_e26_joint_cpu/curve_000002.pth',map_location='cpu')
    checks={key:equal(x[key],y[key]) for key in ['model','observer','optimizer','stage','rng','torch_rng','numpy_rng','python_rng','observer_rng','cuda_rng']}
    checks['observer_reference_canonical']=equal(canonical_references(a,x['observer_reference']),canonical_references(b,y['observer_reference']))
    checks['saved_sources_same']=json.loads((a/'sources.json').read_text())==json.loads((b/'sources.json').read_text())
    checks['golden_model']=equal(x['model'],old['model']);checks['golden_observer']=equal(x['observer'],old['observer'])
    checks['golden_losses_and_rd']=all(r[k]==s[k] for r,s in zip(x['records'],old['records']) for k in ['pg_loss','optimization_loss','d1','d2','j_bd','updated'])
    checks['primary_gradient_hashes_unchanged']=all(equal(r['primary_pg_audit'],s['primary_pg_audit']) for r,s in zip(x['records'],old['records']))
    for label,root in roots.items():
        d=torch.load(root/'latest.pth',map_location='cpu');initial=torch.load(root/'initial.pth',map_location='cpu');best=torch.load(root/'best.pth',map_location='cpu')
        checks[label+'_reference_restored_unchanged']=equal(initial['observer_reference'],d['observer_reference'])
        checks[label+'_scope']=all(r['trainable']==508102 for r in d['records'])
        checks[label+'_two_updates']=d['optimizer_updates']==2
        checks[label+'_best_initial_without_validation']=equal(best['model'],initial['model']) and equal(best['observer'],initial['observer'])
        checks[label+'_date_layout']=bool(re.fullmatch(r'\d{6}',root.name) and root.parent.name=='MyNet_train' and re.fullmatch(r'\d{8}',root.parent.parent.name))
        names=['Loss','Loss_components','Training_BD','Training_BD_Objective','Validation_BD','Validation_BD_Objective','Exploration','Action_distribution','Parameter_updates']
        for name in names:
            with Image.open(root/(name+'.png')) as im:im.verify()
        manifest=json.loads((root/'plot_manifest.json').read_text());checks[label+'_plot_positions']=manifest['training_steps']==[9,18] and manifest['loss_observations_per_episode']==1 and manifest['validation_positions']==[]
        checks[label+'_auxiliary_audits']=all('auxiliary_gradient_audit' in r for r in d['records'])
        checks[label+'_observer_primary_active']=any(r['primary_pg_audit']['observer.encoder']['nonzero']>0 and r['updates']['observer.encoder']>0 for r in d['records'])
        checks[label+'_scorer_supervised_not_pg']=all(r['primary_pg_audit']['second.scorer']['nonzero']==0 for r in d['records']) and any(r['auxiliary_gradient_audit']['second.scorer']['nonzero']>0 and r['updates']['second.scorer']>0 for r in d['records'])
        for i in [1,2]:
            c=json.loads((root/f'curve_{i:06d}.json').read_text());g=json.loads((BASE/f'report44_e26_joint_cpu/curve_{i:06d}.json').read_text())
            checks[label+f'_golden_physical_curve{i}']=all(p[k]==q[k] for p,q in zip(c['points'],g['points']) for k in ['q','bits','d1_psnr','d2_psnr','prune_hash','final_plan_sha256','streams_sha256','decoded_sha256','observer_candidate_order_sha256'])
    checks['split_console_appended']=(b/'console.log').read_text().count('START_JST ')==2
    result=dict(roots={k:str(v) for k,v in roots.items()},checks=checks,all_pass=all(checks.values()),scope='CPU actual/cached same-contract numerical checks, not new hybrid qualification')
    (OUT/'submission_verification.json').write_text(json.dumps(result,indent=2));assert result['all_pass'],checks
    evaluation=BASE/'report44_submission_best_evaluation'
    call('submission_best_evaluation',['--run-root',str(a),'--mode','evaluate','--checkpoint',str(a/'best.pth'),'--series',DEV,'--output',str(evaluation),'--budget','240',
         '--reuse-run',str(BASE/'report43_cpu_development_initial'),'--reuse-run',str(BASE/'report44_initial_cpu_v2')])
    v=json.loads((evaluation/'evaluation.json').read_text());initial=json.loads((BASE/'report44_development_initial_saved_cpu/evaluation.json').read_text())
    checks['best_evaluation_initial_equivalence']=all(v[k]==initial[k] for k in ['d1','d2','j_bd'])
    shape=BASE/'report44_submission_input_unregistered.ply';xyz=np.unique(np.random.RandomState(711).randint(0,64,(512,3)),axis=0)
    with shape.open('x') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(xyz))+'\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        for row in xyz:f.write(' '.join(map(str,row))+'\n')
    output=BASE/'report44_submission_inference'
    call('submission_inference',['--run-root',str(a),'--mode','infer','--checkpoint',str(a/'best.pth'),'--input-ply',str(shape),'--voxel-size','1.75','--peak','1023','--output',str(output),'--budget','50'])
    r=json.loads((output/'inference/result.json').read_text());checks['inference_no_teacher']=r['teacher_used'] is False
    checks['edited_ply_exists']=(output/'inference/edited_integer.ply').is_file()
    streams=[Path(p) for p in r['actual']['streams']]
    checks['inference_physical_bits']=all(p.is_file() for p in streams) and sum(8*p.stat().st_size for p in streams)==r['bits']
    checks['inference_decoded_exists']=Path(r['actual']['decoded_path']).is_file() and Path(r['actual']['decoded_path']).stat().st_size>0
    call('submission_replot',['--run-root',str(a),'--mode','plot','--output',str(BASE/'report44_submission_replot')])
    result.update(checks=checks,all_pass=all(checks.values()),best_evaluation=str(evaluation),inference=str(output))
    (OUT/'submission_verification.json').write_text(json.dumps(result,indent=2));assert result['all_pass'];print('Submission checks passed',len(checks))
if __name__=='__main__':main()
