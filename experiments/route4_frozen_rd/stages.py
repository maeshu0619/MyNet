"""Validation-only selection, frozen held-out evaluation, explicit oracle roles."""
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from experiments.route4_frozen_rd.runner import VALIDATION, TEST, VOXELS, PHASES, CHECKPOINTS
from utils.bdrate.io import read_vertices, write_geometry, save_json, sha256
from utils.bdrate.metrics import evaluate
from utils.bdrate.curves import bd_rate
from experiments.route4_frozen_rd.common import canonical

ALL = ('Add','Prune','Adjust')


def records(study, stage):
    if stage=='pilot' and (study.folder/'pilot_normals_v2.json').exists():
        return json.loads((study.folder/'pilot_normals_v2.json').read_text())
    unique={}
    for path in sorted(study.folder.glob(stage+'*records.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            key=tuple(str(r.get(k)) for k in ['gt','label','voxel_size','phase','strength','families','checkpoint','baseline','omit','postdecode'])
            unique[key]=r
    return list(unique.values())


def qscore(row, baseline):
    result=[]
    for metric in ('d1','d2'):
        b=sorted(baseline,key=lambda r:r[metric+'_psnr'])
        q=np.array([r[metric+'_psnr'] for r in b]);bits=np.array([r['bits'] for r in b])
        if not q[0]<=row[metric+'_psnr']<=q[-1]:return float('inf')
        result.append(math.log10(row['bits'])-float(PchipInterpolator(q,np.log10(bits))(row[metric+'_psnr'])))
    return float(np.mean(result))


def config(phase=(0,0,0),strength=1.,families=ALL,checkpoint='42',voxels=VOXELS):
    return dict(phase=list(phase),strength=strength,families=list(families),checkpoint=checkpoint,voxels=list(voxels))


def run_curve(study,gt,cfg,label,baseline=False):
    return [study.measure(gt,v,tuple(cfg['phase']),cfg['strength'],tuple(cfg['families']),cfg['checkpoint'],
        baseline=baseline,label=label) for v in cfg['voxels']]


def curve_results(base,mine):
    return {metric:{method:bd_rate([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],
        [r['bpp'] for r in mine],[r[metric+'_psnr'] for r in mine],method=method)
        for method in ('akima','pchip')} for metric in ('d1','d2')}


def curve_score(values):
    scores=[]
    for percloud in values:
        for metric in ('d1','d2'):
            r=percloud[metric]['akima']
            if r['status']!='ok':return float('inf')
            scores.append(r['mean_log10_rate_delta'])
    return float(np.mean(scores))


def verify_regression(study,pilot):
    # A fresh native roundtrip, not a cache hit: 100% captured legacy Plan must
    # match the pre-existing Route4 validation measurement before adaptation.
    from experiments.route4_frozen_rd.common import grid,compose
    gt=VALIDATION[0]
    plan=study.plan(gt,1.)
    coordinates,_=compose(grid(study.xyz(gt),1.,(0,0,0))[0],plan['candidates'])
    control=study.folder/'fresh_route4_regression';control.mkdir()
    source=control/'input.ply';write_geometry(source,coordinates)
    actual=study.native(dict(command='encode',source=str(source),folder=str(control/'codec'),voxel_size=1.,origin=[0.,0.,0.]))
    study.fresh['actual_encodes']+=1
    mf=control/'metrics';mf.mkdir()
    metric=evaluate(study.metric_gt(gt),actual['decoded_path'],mf,study.args.pc_error,1023.,str(study.normals(gt)))
    study.fresh['metric_pairs']+=1
    reference=next(r for r in pilot if r['gt']==gt and r['label']=='route4_curve' and r['voxel_size']==1.)
    identical=dict(bits=actual['bits']==reference['bits'],
        decoded_coordinates=bool(np.array_equal(canonical(read_vertices(actual['decoded_path'])[0]),canonical(read_vertices(reference['codec']['decoded_path'])[0]))),
        **{k:metric[k]==reference[k] for k in ['d1_psnr','d2_psnr','d1_mse','d2_mse']})
    save_json(control/'checks.json',identical)
    if not all(identical.values()):raise RuntimeError('Frozen Route4 regression failed: '+str(identical))


def select(study):
    pilot=records(study,'pilot')
    if (study.folder/'normal_convention_v2.json').exists():
        from experiments.route4_frozen_rd.normal_remeasure import remeasure
        pilot=remeasure(study,pilot)
    verify_regression(study,pilot)
    base={gt:[r for r in pilot if r['gt']==gt and r['label']=='baseline_curve'] for gt in VALIDATION}
    def average(cases):return float(np.mean([qscore(r,base[r['gt']]) for r in cases]))
    phase_scores=[]
    for phase in PHASES:
        cases=[r for r in pilot if r['label']=='B_phase' and r['phase']==list(phase) and not r['baseline']]
        phase_scores.append((average(cases),phase))
    phase_scores.sort()
    best_phase=phase_scores[0][1]
    baseline_phase_scores=[]
    for phase in PHASES:
        cases=[r for r in pilot if r['label']=='B_phase' and r['phase']==list(phase) and r['baseline']]
        baseline_phase_scores.append((average(cases),phase))
    baseline_phase_scores.sort()
    baseline_phase=baseline_phase_scores[0][1]
    strength_scores=[]
    for strength in [0.,.25,.5,.75,1.]:
        cases=[r for r in pilot if r['label']=='C_strength' and r['strength']==strength]
        strength_scores.append((average(cases),strength))
    strength_scores.sort()
    best_strength=strength_scores[0][1]
    family_scores=[]
    for families in [ALL,('Add',),('Prune',),('Adjust',),('Add','Prune'),('Add','Adjust'),('Prune','Adjust')]:
        cases=[r for r in pilot if r['label'] in ('C_family','C_strength') and tuple(r['families'])==families and r['strength']==1.]
        family_scores.append((average(cases),families))
    family_scores.sort()
    old=average([r for r in pilot if r['label']=='C_strength' and r['strength']==1.])
    cp25=average([r for r in pilot if r['label']=='checkpoint_comparison'])
    comparison=study.protocol['comparison_checkpoint']
    promising_cp=comparison if cp25<old else '42'
    # Only promising combinations from the separate screens, not full Cartesian search.
    combinations=[]
    for phase,families,strength in [(best_phase,ALL,best_strength),(best_phase,family_scores[0][1],1.),
            ((0,0,0),family_scores[0][1],best_strength)]:
        for cp in list(dict.fromkeys(['42',promising_cp])):
            cfg=config(phase,strength,families,cp)
            if cfg in [c for _,c in combinations]:continue
            cases=[study.measure(gt,2.,phase,strength,families,cp,label='promising_combination') for gt in VALIDATION]
            combinations.append((average(cases),cfg))
    combinations.sort(key=lambda t:t[0])
    combined=combinations[0][1]
    # Compare two PREDEFINED panels, both retaining endpoints 1 and 4.
    panels=[VOXELS,[1.,1.25,1.75,2.25,3.,4.]]
    panel_scores=[]
    for panel in panels:
        values=[]
        for gt in VALIDATION:
            b=run_curve(study,gt,config(voxels=panel),'A_panel_baseline',True)
            m=run_curve(study,gt,config(voxels=panel),'A_panel')
            values.append(curve_results(b,m))
        panel_scores.append((curve_score(values),panel))
    panel_scores.sort(key=lambda t:t[0])
    # Denser measurement is a sampling audit, not a new compressor. Do not
    # publish a validation-picked sparse panel as algorithmic BD improvement.
    dense_panel=sorted(set(VOXELS+[1.75,2.25,2.5]))
    combined['voxels']=list(VOXELS)
    methods=dict(route4=config(),A_steps=config(voxels=dense_panel),B_grid=config(phase=best_phase),
        C_strength=config(strength=best_strength),combined=combined)
    validation={}
    for name,cfg in methods.items():
        values=[]
        for gt in VALIDATION:
            mine=run_curve(study,gt,cfg,'validation_'+name)
            fair_cfg=dict(cfg,phase=list(baseline_phase)) if name in ('B_grid','combined') else cfg
            fair=run_curve(study,gt,fair_cfg,'validation_fair_'+name,True)
            conventional=run_curve(study,gt,config(voxels=cfg['voxels']),'validation_zero_origin',True)
            values.append(dict(gt=gt,fair=curve_results(fair,mine),conventional=curve_results(conventional,mine)))
        validation[name]=values
    nonzero=[s for _,s in strength_scores if s>0]
    candidate_phases=list(dict.fromkeys([(0,0,0),best_phase,baseline_phase]))
    if len(candidate_phases)<2:candidate_phases.append(phase_scores[1][1])
    candidate_strengths=list(dict.fromkeys([1.,nonzero[0]]))
    if len(candidate_strengths)<2:candidate_strengths.append(nonzero[1])
    candidate_profiles=[dict(strength=1.,families=list(ALL),checkpoint='42'),
        dict(strength=nonzero[0],families=list(ALL),checkpoint='42'),
        dict(strength=1.,families=list(family_scores[0][1]),checkpoint=promising_cp)]
    candidate_profiles=[p for i,p in enumerate(candidate_profiles) if p not in candidate_profiles[:i]]
    frozen=dict(methods=methods,phase_screen=phase_scores,baseline_phase_screen=baseline_phase_scores,
        baseline_fixed_phase=list(baseline_phase),strength_screen=strength_scores,family_screen=family_scores,
        checkpoint_screen=dict(primary=old,comparison_name=comparison,comparison_score=cp25,chosen=promising_cp),panel_screen=panel_scores,
        validation=validation,encoder_search=dict(phases=[list(p) for p in candidate_phases],strengths=candidate_strengths,
            checkpoints=list(dict.fromkeys(['42',promising_cp])),families=list(ALL),quality_drop_budget_db=dict(d1=.25,d2=.25),
            profiles=candidate_profiles,
            quantization_candidates={'2.0':[1.75,2.,2.25]},
            quality_definition='Explicit encoder target = baseline zero-origin PSNR minus 0.25 dB; BD uses actual measured qualities, never treats them as equal'),
        A_interpretation='Nine-point densification of the same Route4 mapping, NOT algorithmic gain from choosing a favorable sparse RD panel',
        decoder_translation=dict(method='one symmetric nearest-neighbour least-squares translation, L2 bound v/4',
            applied_equally_to='selected Encoder baseline AND selected Encoder MINE',new_information='origin float64 fields already charged'),
        projection_oracle=dict(method='GT-nearest point projection clipped to L2 v/4; no correction bits charged; NOT a realizable decoder'),
        frozen_before_test=True,test_frames=TEST)
    if (study.folder/'normal_convention_v2.json').exists():
        frozen['normal_convention_v2_sha256']=sha256(study.folder/'normal_convention_v2.json')
    save_json(study.folder/'selection.json',frozen)
    sources={str(p):sha256(p) for p in Path(__file__).parent.glob('*.py') if p.name!='report.py'}
    save_json(study.folder/'frozen_experiment_sources.json',sources)


def transform_decoded(study,gt,parent,kind):
    folder=study.folder/(study.stage+'_postdecode')/(kind+'_'+sha256(parent['file'])[:16])
    if (folder/'measurement.json').exists():
        row=json.loads((folder/'measurement.json').read_text())
        study.journal.write(json.dumps(row)+'\n');study.journal.flush()
        return row
    if folder.exists():folder=folder.with_name(folder.name+'_retry'+str(time.time_ns()))
    folder.mkdir(parents=True,exist_ok=False)
    rec=read_vertices(parent['codec']['decoded_path'])[0]
    raw=study.xyz(gt);v=parent['voxel_size'];tree=cKDTree(raw)
    distance,index=tree.query(rec,workers=2)
    if kind=='untransmitted_projection':
        delta=raw[index]-rec
        length=np.linalg.norm(delta,axis=1)
        corrected=rec+delta*np.minimum(1.,(v/4)/np.maximum(length,1e-12))[:,None]
        output=folder/'oracle_not_decodable.ply'
        write_geometry(output,corrected)
        codec=dict(parent['codec'],decoded_path=str(output),diagnostic='GT per-point corrections NOT serialized, NOT a valid codec output')
        movement=np.linalg.norm(corrected-rec,axis=1)
        extra=dict(oracle=True,correction_information_transmitted=False,physical_displacement_bound=v/4,
            corrected_points=int((movement>1e-12).sum()),decoded_points=len(rec),mean_displacement=float(movement.mean()),
            scope='Per-decoded-point correction; not the original sparse input-edit operation budget')
    else:
        # Minimize a fixed symmetric NN quadratic, not test-chosen D1/D2 weights.
        _,back=cKDTree(rec).query(raw,workers=2)
        delta=.5*((raw[index]-rec).mean(0)+(raw-rec[back]).mean(0))
        norm=np.linalg.norm(delta)
        if norm>v/4:delta*=v/4/norm
        import struct
        main,side=map(Path,parent['codec']['streams'])
        data=side.read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt);head=list(struct.unpack(fmt,data[:size]))
        head[4:7]=(np.asarray(head[4:7])+delta/v).tolist()
        target=folder/'geometry.translated_side.bin'
        with target.open('xb') as f:f.write(struct.pack(fmt,*head)+data[size:])
        # Decoder receives streams/codec weights ONLY; no GT enters this request.
        result=study.native(dict(command='decode',folder=str(folder/'decode'),main=str(main),side=str(target)))
        output=Path(result['decoded_path']);corrected=read_vertices(output)[0]
        if not np.allclose(canonical(corrected),canonical(rec+delta),rtol=0,atol=1e-10):
            raise RuntimeError('Serialized global correction decoder mismatch')
        codec=dict(parent['codec'],decoded_path=str(output),streams=[str(main),str(target)])
        if sum(Path(s).stat().st_size*8 for s in codec['streams'])!=parent['bits']:raise ValueError('Correction bytes not accounted')
        extra=dict(oracle=False,correction_information_transmitted=True,global_translation=delta.tolist(),additional_bits=0)
    mf=folder/'metrics';mf.mkdir();t=time.perf_counter()
    metric=evaluate(study.metric_gt(gt),output,mf,study.args.pc_error,1023.,str(study.normals(gt)))
    study.fresh['metric_pairs']+=1
    row=dict(parent,**metric,codec=codec,postdecode=kind,postdecode_info=extra,parent_file=parent['file'],
        file=str(folder/'measurement.json'),postdecode_seconds=time.perf_counter()-t)
    save_json(folder/'measurement.json',row)
    study.journal.write(json.dumps(row)+'\n');study.journal.flush()
    print('POSTDECODE',Path(gt).stem,v,kind,metric['d1_psnr'],metric['d2_psnr'],flush=True)
    return row


def test(study):
    while (study.folder/'fixed_prune_validation_started.json').exists() and not (study.folder/'fixed_prune_validation_completed.json').exists():
        time.sleep(5)
    frozen=json.loads((study.folder/'selection.json').read_text())
    protected=json.loads((study.folder/'frozen_experiment_sources.json').read_text())
    if any(sha256(p)!=h for p,h in protected.items()):
        raise RuntimeError('Experimental inference/selection source changed after Validation freeze')
    if frozen.get('normal_convention_v2_sha256') and sha256(study.folder/'normal_convention_v2.json')!=frozen['normal_convention_v2_sha256']:
        raise RuntimeError('GT normal convention changed after Validation freeze')
    save_json(study.folder/'test_selection_sha.json',dict(selection_sha256=sha256(study.folder/'selection.json'),
        test_started=True,settings_updates_after_test=False))
    outcomes=[]
    for gt in TEST:
        for name,cfg in frozen['methods'].items():
            mine=run_curve(study,gt,cfg,name)
            fair_cfg=dict(cfg,phase=frozen['baseline_fixed_phase']) if name in ('B_grid','combined') else cfg
            fair=run_curve(study,gt,fair_cfg,'fair_'+name,True)
            conventional=run_curve(study,gt,config(voxels=cfg['voxels']),'zero_origin',True)
            outcomes.append(dict(gt=gt,method=name,config=cfg,fair_anchor_config=fair_cfg,fair=curve_results(fair,mine),
                conventional=curve_results(conventional,mine),baseline=fair,mine=mine))
        search=frozen['encoder_search'];base_curve=[];mine_curve=[];translated_base=[];translated_mine=[];ideal=[]
        for v in VOXELS:
            anchor=study.measure(gt,v,baseline=True,label='encoder_target')
            targets={m:anchor[m+'_psnr']-search['quality_drop_budget_db'][m] for m in ('d1','d2')}
            allowed_v=search['quantization_candidates'].get(str(v),[v])
            base_candidates=[study.measure(gt,qv,tuple(p),baseline=True,label='encoder_baseline_candidate')
                for qv,p in itertools.product(allowed_v,search['phases'])]
            mine_candidates=list(base_candidates)
            for qv,phase,profile in itertools.product(allowed_v,search['phases'],search['profiles']):
                mine_candidates.append(study.measure(gt,qv,tuple(phase),profile['strength'],tuple(profile['families']),profile['checkpoint'],label='encoder_mine_candidate'))
            def choose(candidates):
                feasible=[r for r in candidates if all(r[m+'_psnr']>=targets[m] for m in targets)]
                if not feasible:raise RuntimeError('No candidate meets encoder targets (zero-origin Baseline must be present)')
                return min(feasible,key=lambda r:(r['bits'],-r['d1_psnr'],-r['d2_psnr']))
            b,m=choose(base_candidates),choose(mine_candidates)
            base_curve.append(b);mine_curve.append(m)
            save_json(study.folder/('encoder_choice_'+Path(gt).stem+'_'+str(v)+'.json'),dict(
                target=targets,baseline_candidates=len(base_candidates),mine_candidates=len(mine_candidates),
                baseline_measurements=[r['file'] for r in base_candidates],mine_measurements=[r['file'] for r in mine_candidates],
                chosen_baseline=b['file'],chosen_mine=m['file'],
                decoding='selected streams contain all voxel/origin/stage data; checkpoint/strength not decoder inputs'))
            translated_base.append(transform_decoded(study,gt,b,'serialized_translation'))
            translated_mine.append(transform_decoded(study,gt,m,'serialized_translation'))
            ideal.append(transform_decoded(study,gt,m,'untransmitted_projection'))
        outcomes.append(dict(gt=gt,method='encoder_search',fair=curve_results(base_curve,mine_curve),
            conventional=curve_results([study.measure(gt,v,baseline=True,label='encoder_old_baseline') for v in VOXELS],mine_curve),baseline=base_curve,mine=mine_curve))
        outcomes.append(dict(gt=gt,method='encoder_search_translation',fair=curve_results(translated_base,translated_mine),
            conventional=curve_results(base_curve,translated_mine),baseline=translated_base,mine=translated_mine))
        outcomes.append(dict(gt=gt,method='untransmitted_projection_oracle',fair=curve_results(base_curve,ideal),
            baseline=base_curve,mine=ideal,warning='NOT realizable; per-point GT corrections and their bits missing; optimistic diagnostic only'))
    save_json(study.folder/'test_outcomes.json',outcomes)


def execute(study,stage):
    if stage=='select':select(study)
    elif stage=='test':test(study)
    elif stage=='report':
        from experiments.route4_frozen_rd.report import generate
        generate(study)
