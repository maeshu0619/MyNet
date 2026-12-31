"""Submission-only instrumentation; the Report43/44 optimizer is unchanged."""
import inspect,linecache,re
from pathlib import Path
from experiments.route12 import full_run
from reports.report46_route12_final import entry,protocol
from reports.report46_route12_final import formal_monitor
_INSTALLED=False

def install():
    global _INSTALLED
    if _INSTALLED:return
    # Add an independent auxiliary-gradient audit before backward. No extra loss,
    # backward into .grad, parameter change, action, cache or optimizer step.
    source=inspect.getsource(entry.BASE)
    old="pg_audit=audit_grad(groups,pg);gradients={};post_clip={};updates={};relative={}"
    new=("data['summary']['auxiliary_gradient_audit']=audit_grad(groups,data['aux']+.15*value_loss+.04*ranking_loss)\n                "
         "registered_ids={id(p) for opt in opts.values() for g in opt.param_groups for p in g['params']}\n                "
         "data['summary']['optimizer_registration']={k:sum(p.numel() for p in ps if id(p) in registered_ids) for k,ps in groups.items()}\n                "+old)
    if source.count(old)!=1:raise RuntimeError('Audited gradient instrumentation contract changed')
    source=source.replace(old,new)
    filename=str(Path(__file__).resolve())+':audited-main'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    namespace=dict(vars(full_run));exec(compile(source,filename,'exec'),namespace)
    entry.BASE=namespace['main']
    original_manifest=entry.manifest
    def manifest():
        import hashlib
        value=original_manifest();repo=Path(__file__).resolve().parents[2]
        for name in ['formal.py','formal_runtime.py','formal_monitor.py']:
            p=Path(__file__).with_name(name);value[str(p.relative_to(repo))]=hashlib.sha256(p.read_bytes()).hexdigest()
        return value
    entry.manifest=manifest
    original_json=full_run.atomic_json
    def atomic(path,value):
        if re.fullmatch(r'curve_\d{6}\.json',Path(path).name) and 'points' in value:
            points=value['points'];record=value['summary']
            if len(points)!=9:raise RuntimeError('Do not publish an incomplete curve as an Episode')
            sigmas={p['amount_sigma'] for p in points}
            if len(sigmas)!=1:raise RuntimeError('Amount noise changed within one policy transaction')
            record.update(amount_sigma=sigmas.pop(),episode=record['curve'],valid_training_steps=9,
                curve_loss_observations=1,loss_aggregation='one measured whole-curve loss, no invented point losses',
                total_preprocessing_parameters=644062)
            record['action_counts']=formal_monitor.action_counts(points)
            import math
            proposal=[h['entropy'] for p in points for d in p.get('report44_proposal_probability_audit',[]) for h in d['heads']]
            record['proposal_entropy']=sum(proposal)/len(proposal) if proposal else None
            record['unique_final_plans']=len(set(p['final_plan_sha256'] for p in points))
            eligible=[p for p in points if p['candidate_count']>0]
            record['eligible_additional_points']=len(eligible)
            record['selected_additional_edits']=sum(not p['keep'] for p in eligible)
            record['observer_amount_indices']={op:[p['observer_amount'][op]['index'] for p in points if p.get('observer_amount')] for op in ('Add','Prune','Adjust')}
        return original_json(path,value)
    full_run.atomic_json=atomic
    full_run.render=formal_monitor.render
    original_point=protocol.point_audit
    def point(*args,**kwargs):
        result=original_point(*args,**kwargs)
        observer=getattr(args[2],'where',None)
        result['amount_sigma']=float(observer.sigma) if observer is not None else None
        return result
    protocol.point_audit=point
    _INSTALLED=True
