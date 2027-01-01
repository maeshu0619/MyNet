"""Teacher-forced SELF-generated observer trajectories, recomputed at current weights.

This is supervised elite imitation, not replayed policy gradient. The measured
trajectory and legal pools must reproduce exactly. No Codec is called here.
"""
import contextlib,hashlib,types
from pathlib import Path
import numpy as np
import torch
from experiments.route12.full_observer import OPS,fingerprint
from models.utils.training.joint_voxel_policy import where_prefix_log_prob
from utils.bdrate.io import read_vertices
from experiments.route9.fast_environment import digest


class ReplayMismatch(ValueError):pass
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def capture(owner,args,result,numpy_rng=None,torch_rng=None):
    network,grid,source,context,q=args[:5]
    if not owner.stochastic or owner.amount_trace is None:return None
    value,_=owner.amount_trace;debug=result[1]
    amounts={op:dict(index=int(value['indices'][op]),sample=float(value['samples'][op].detach()),
                    ratio=float(value['ratios'][op].detach()))for op in OPS}
    traces={}
    for t in owner.trace:
        op=t['op'];n=len(debug['_joint_action']['where_prefix_ids'][op])
        traces[op]=dict(prefix=t['order'][:n].detach().cpu(),requested=t['requested'],attempted=n,
            tau=t['tau'],pool_sha256=fingerprint(debug['_joint_candidate_ids'][op]),pool_size=len(t['z']))
    return dict(source=str(source),source_sha256=file_sha(source),context=str(context),context_sha256=file_sha(context),
        grid_sha256=array_sha(grid),grid_dtype=str(grid.dtype),q=float(q),training=bool(args[5])if len(args)>5 else False,
        amounts=amounts,traces=traces,temperature=float(owner.temperature),sigma=float(owner.sigma),
        output_sha256=digest(result[0]),numpy_rng=numpy_rng,torch_rng=torch_rng)


def forced_amount(owner,record,selector,means,gate,bins,maximum,phase,training,*args,**kwargs):
    indices={};samples={};ratios={};logps={};logits={};entropy=[];basis=bins/float(maximum)
    for i,op in enumerate(OPS):
        item=record['amounts'][op];indices[op]=torch.tensor(int(item['index']),device=selector.device,dtype=torch.long);samples[op]=means[op].new_tensor(item['sample'])
        z=(selector[i]if selector.ndim==2 else selector)+means[op]*basis+gate[i]*(bins>0).to(selector)
        logits[op]=z;logall=(z/record['temperature']).log_softmax(0)
        fine=torch.distributions.Normal(means[op],record['sigma']).log_prob(samples[op])
        logps[op]=logall[indices[op]]+torch.where(bins[indices[op]]>0,fine,fine*0)
        ratios[op]=(bins[indices[op]]*samples[op].exp()).clamp(max=float(maximum))
        if float(ratios[op].detach())!=item['ratio']:raise ReplayMismatch('Amount realization differs')
        entropy.append(-(logall.exp()*logall).sum())
    result=dict(indices=indices,samples=samples,ratios=ratios,log_probs=logps,logits=logits,means=means,
        entropy=torch.stack(entropy).sum(),epsilon=0.,temperature=record['temperature'],stochastic=True)
    owner.amount_trace=(result,selector.sum()*0.)
    return result


def forced_order(owner,record,op,z,requested,*args,**kwargs):
    if op not in record['traces']:raise ReplayMismatch('New operation appeared')
    old=record['traces'][op]
    if len(z)!=old['pool_size'] or int(requested)!=old['requested']:raise ReplayMismatch('Pool/count changed')
    prefix=old['prefix'].to(device=z.device,dtype=torch.long)
    valid=torch.nonzero(torch.isfinite(z),as_tuple=False).flatten()
    if len(prefix) and (int(prefix.max())>=len(z)or not bool(torch.isfinite(z[prefix]).all())):
        raise ReplayMismatch('Recorded action is no longer legal')
    mask=torch.ones(len(z),device=z.device,dtype=torch.bool);mask[prefix]=False
    tail=valid[mask[valid]];order=torch.cat((prefix,tail))
    owner.trace.append(dict(op=op,z=z,order=order,subset=order,permutation=torch.arange(len(order),device=z.device),
        left=0,kl=z[valid].sum()*0.,tau=old['tau'],requested=int(requested)))
    return order


def loss(owner,record,temperature_floor=.001):
    """Current conditional NLL; average per attempted location is an AUX scale.

    The on-policy BD score sum is never divided by action count. Softened
    imitation likelihood is deliberately distinguished from behavior likelihood.
    """
    if file_sha(record['source'])!=record['source_sha256']or file_sha(record['context'])!=record['context_sha256']:
        raise ReplayMismatch('Immutable raw input/context changed')
    grid=read_vertices(record['source'])[0].astype(record['grid_dtype'],copy=False)
    if array_sha(grid)!=record['grid_sha256']:raise ReplayMismatch('Input rows/order changed')
    from models.route6.model import forward
    old={k:owner.__dict__.get(k)for k in ('amount','order')}
    state=(owner.stochastic,owner.capture,owner.temperature,owner.sigma,owner.network._full_need_grad)
    modes={m:m.training for m in owner.network.modules()}
    stats={k:v.detach().clone()for k,v in owner.network.named_buffers()if k.endswith(('running_mean','running_var','num_batches_tracked'))}
    rng=owner.rng.get_state();np_state=np.random.get_state()
    owner.__dict__['amount']=types.MethodType(lambda self,*a,**kw:forced_amount(self,record,*a,**kw),owner)
    owner.__dict__['order']=types.MethodType(lambda self,*a,**kw:forced_order(self,record,*a,**kw),owner)
    # attach() captured a bound method at construction time. Replacing only
    # owner.order leaves the executor sampling from the old method.
    actuator=owner.network.actuator;old_order=actuator.__dict__['_full_order']
    actuator.__dict__['_full_order']=owner.order
    owner.stochastic=True;owner.capture=False;owner.temperature=record['temperature'];owner.sigma=record['sigma']
    owner.network._full_need_grad=True;owner.network.point_transformer_feature_cache.clear()
    try:
        with torch.random.fork_rng(devices=[]),owner.active(),torch.enable_grad():
            if record.get('numpy_rng')is not None:np.random.set_state(record['numpy_rng'])
            else:np.random.seed(42)
            if record.get('torch_rng')is not None:torch.set_rng_state(record['torch_rng'])
            else:torch.manual_seed(42)
            value=forward(owner.network,grid,record['source'],record['context'],record['q'],record['training'])
            debug=value[1];amount=[];where=[];audit=[];behavior=[]
            for op in OPS:
                amount.append(-owner.amount_trace[0]['log_probs'][op])
            for t in owner.trace:
                op=t['op'];saved=record['traces'][op];ids=debug['_joint_candidate_ids'][op]
                if fingerprint(ids)!=saved['pool_sha256']:raise ReplayMismatch('Candidate identity/order changed')
                actual=debug['_joint_action']['where_prefix_ids'][op]
                expected=[ids[i]for i in saved['prefix'].tolist()]
                if actual!=expected:raise ReplayMismatch('Rejected/conflicting attempts changed: '+str((op,len(actual),len(expected),actual[:2],expected[:2],debug.get('operation_order'))))
                n=saved['attempted'];tau=max(saved['tau'],temperature_floor)
                lp=where_prefix_log_prob(t['z'],t['order'],n,1.,True,temperature_override=tau)
                with torch.no_grad():raw=where_prefix_log_prob(t['z'],t['order'],n,1.,True,temperature_override=saved['tau'])
                behavior.append(float(raw))
                if n:where.append(-lp/n)
                audit.append(dict(operation=op,attempted=n,behavior_temperature=saved['tau'],aux_temperature=tau,
                    conditional_log_probability=float(lp.detach()),behavior_log_probability=float(raw),mean_nll=float((-lp/max(1,n)).detach())))
            if digest(value[0])!=record['output_sha256']:raise ReplayMismatch('Forced edited point set changed despite equal pools/prefixes')
            a=torch.stack(amount).mean();w=torch.stack(where).mean()if where else a*0
            return a+w,dict(amount_nll=float(a.detach()),where_nll=float(w.detach()),where=audit,
                behavior_log_probability=-sum(float(v.detach())for v in amount)+sum(behavior),
                amount_categorical_entropy=float(owner.amount_trace[0]['entropy'].detach()),
                actual_calls=0,scope='Teacher-forced supervised self-imitation, not stale PG')
    finally:
        actuator.__dict__['_full_order']=old_order
        for k,v in old.items():
            if v is None:owner.__dict__.pop(k,None)
            else:owner.__dict__[k]=v
        owner.stochastic,owner.capture,owner.temperature,owner.sigma,owner.network._full_need_grad=state
        for module,mode in modes.items():module.training=mode
        current=dict(owner.network.named_buffers())
        if any(not torch.equal(v,current[k])for k,v in stats.items()):raise RuntimeError('Replay changed frozen BN statistics')
        owner.rng.set_state(rng);np.random.set_state(np_state);owner.network.point_transformer_feature_cache.clear()
