"""Training-only measured RD objective, with explicit unsupported-range fallback.

No evaluation GT or edited oracle Plan is imported. Only original training GT
measurements with matching geometry/codec/metric identities may be reused.
"""
import json
from pathlib import Path
import numpy as np


def seed_training_references(args,frames,root):
    source=str(getattr(args,'simple_training_rd_bank','') or '')
    if not source:return
    from .training_rd_curves import frame_key,frame_identity,TrainingRDCurves
    from utils.bdrate.io import sha256
    target=Path(args.conditional_rd_curve_root).resolve()
    automatic=source=='auto'
    if automatic:
        from ..config.args import _LOG_ROOT
        roots={Path(args.log_root).resolve(),Path(_LOG_ROOT).resolve()}
        originals={p.resolve() for root in roots if root.is_dir()
            for p in root.glob('*/MyNetwork_train/pretrained/*/training_gt_rd_v1') if p.resolve()!=target}
        originals=sorted(originals,key=lambda p:p.stat().st_mtime_ns,reverse=True)
    else:
        original=Path(source).resolve()
        if original==target:raise ValueError('Reference import must not write to its source bank')
        if not original.is_dir():raise FileNotFoundError(original)
        originals=[original]
    banks=[TrainingRDCurves(p) for p in originals];records=[];skipped=[]
    for frame in sorted({str(Path(f).resolve()) for f in frames}):
        for bank in banks:
            path=bank.root/(frame_key(frame)+'.json')
            if not path.is_file():continue
            previous=getattr(args,'_current_input_file',None);args._current_input_file=frame
            try:
                payload,reason=bank.get(args)
                if payload is None or payload.get('schema')!='training_GT_RD_v1' or payload['frame']!=frame_identity(frame):
                    raise ValueError('Invalid training GT reference: '+frame)
                if float(payload['resolution'])!=float(args.sparsepcgc_psnr_resolution):
                    raise ValueError('Training GT reference peak mismatch')
                raw=path.read_bytes()
                if json.loads(raw)!=payload:raise ValueError('Source training bank changed during import')
            except (ValueError,KeyError,FileNotFoundError) as error:
                if not automatic:raise
                skipped.append(dict(source=str(path),reason=str(error)))
                continue
            finally:
                if previous is None:delattr(args,'_current_input_file')
                else:args._current_input_file=previous
            target.mkdir(parents=True,exist_ok=True)
            with (target/path.name).open('xb') as handle:handle.write(raw)
            records.append(dict(frame=frame,source=str(path),sha256=sha256(target/path.name)))
            break
    with (Path(root)/'training_rd_import.json').open('x') as handle:
        json.dump(dict(role='original training GT only; no MINE labels, no evaluation frames',
            automatic=automatic,searched_banks=[str(p) for p in originals],records=records,skipped=skipped),handle,indent=2)


def ensure_lower_reference(args,codec,xyz,baseline,rd):
    """One cached extra GT point if the measured low-quality range is too short."""
    if getattr(args,'simple_objective','rate_aux')!='matched_rd' or rd['rd_reference']['available']:
        return False
    if not getattr(args,'_conditional_collect_training_curves',False):return False
    from .training_rd_curves import TrainingRDCurves
    from .compression_conditions import condition,set_condition
    bank=TrainingRDCurves(args.conditional_rd_curve_root)
    payload,_=bank.get(args)
    extra=dict(voxel_size=4.,scale_ae=0,scale_sr=3)
    if payload and any(r['condition']==extra for r in payload['measurements']):return False
    previous=condition(args)
    try:
        set_condition(args,extra)
        stats=dict(codec._get_actual_encoder(args).encode_bits(xyz[0]))
        bank.observe_training(args,stats)
    finally:set_condition(args,previous)
    return True


def policy_objective(args,rd,baseline,mine):
    if getattr(args,'simple_objective','rate_aux')!='matched_rd':return rd
    result=dict(rd)
    result['legacy_rate_aux_cost']=rd['cost']
    known=dict(rd['known_no_edit_reference'])
    g0=float(args.cp_lambda_geom)*max(float(known['geometry'])-float(args.cp_tau_geom),0.)
    if rd['rd_reference']['available']:
        # Measured log-rate interpolation, no equal-PSNR tolerance or extrapolation.
        rate=float(args.w_com)*float(rd['rd_loss'])
        ref=float(args.w_com)*float(known['rd_loss'])
        quality=0.;mode='matched_training_GT_RD'
    else:
        # This is a measured quality-constrained warmup, NOT an invented RD value.
        rate=float(args.w_com)*float(rd['actual_compression_percent']);ref=0.
        violation=np.asarray([float(mine['sparsepcgc_decoded_'+m+'_mse'])/float(baseline['sparsepcgc_decoded_'+m+'_mse'])-1 for m in ('d1','d2')])
        quality=float(args.w_com)*100.*float(np.maximum(violation,0.).mean())
        mode='quality_constrained_fallback_no_RD'
    cost=rate+float(rd['geometry_cost'])+quality
    known['cost']=ref+g0
    result.update(mode=mode,cost=cost,reference_relative_cost=cost-known['cost'],
        known_no_edit_reference=known,simple_objective='matched_rd',
        policy_rate_cost=rate-ref,policy_geometry_cost=float(rd['geometry_cost'])-g0,
        policy_quality_cost=quality)
    result['legacy_cost_ema']=result.pop('baseline_cost',None)
    return result
