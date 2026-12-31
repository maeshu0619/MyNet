"""Train the inherited effective observer; fixed geometry, explicit action likelihoods.

No duplicate frozen encoder is used at inference. Reference distributions are
captured before updates for training KL/local exploration, not edited Plans.
"""
import inspect,textwrap,types,hashlib,copy
from contextlib import contextmanager
from unittest.mock import patch
import torch
from torch import nn
from .bd_features import differentiable_pool_score,differentiable_standardize,feature_rms
from models.utils.training import joint_voxel_policy as jp

OPS=('Add','Prune','Adjust')


def fingerprint(values):
    return hashlib.sha256(repr(values).encode()).hexdigest()


def clone_method(owner,name,replace):
    original=getattr(type(owner),name);source=textwrap.dedent(inspect.getsource(original))
    for old,new in replace:
        if old not in source:raise ValueError('Observer source contract changed: '+name+' / '+old)
        source=source.replace(old,new)
    space=dict(original.__globals__);exec(compile(source,inspect.getsourcefile(original),'exec'),space)
    owner.__dict__[name]=types.MethodType(space[original.__name__],owner)


class FullObserver(nn.Module):
    def __init__(self,network):
        super().__init__();self.network=network;self.refs={};self.capture=True
        self.rng=torch.Generator().manual_seed(247);self.stochastic=False;self.temperature=1.;self.sigma=.03
        self.band=32;self.global_fraction=.02;self.stage=1;self.trace=[];self.amount_trace=None;self.used=set()
        self._amount_original=jp.sample_joint_amounts
        self._allowed_heads=('drop_head.','add_head.','move_voxel_head.','add_voxel_head.','subtree_move_source_head.',
            'operation_gate_head.','algorithmic_amount_selector_head.',
            'drop_amount_head.','add_amount_head.','move_amount_head.','den6_candidate_proposal.')
        self.set_stage(1)
        for name,module in network.named_modules():
            if any(True for _ in module.parameters(recurse=False)):
                module.register_forward_hook(self._visit(name))
        self.attach()

    def _visit(self,name):
        def hook(module,args,result):
            for k,p in module.named_parameters(recurse=False):self.used.add(name+'.'+k if name else k)
        return hook

    def groups(self):
        out={'observer.encoder':list(self.network.encoder.parameters()),
             'observer.adapter':list(self.network.point_transformer_feature_adapter.parameters())}
        heads=[]
        for name,p in self.network.named_parameters():
            if name.startswith(('encoder.','point_transformer_feature_adapter.')):continue
            if self.allowed(name):heads.append(p)
        out['observer.heads']=heads
        return out

    def allowed(self,name):
        if name=='point_transformer_feature_gate':return True
        if not name.startswith('actuator.'):return False
        tail=name[len('actuator.'):]
        return tail.startswith(self._allowed_heads) or tail.startswith(('den6_candidate_actor.0.','den6_candidate_actor.2.')) or tail=='den6_candidate_actor.native_context_preference'

    def set_stage(self,stage):
        previous=self.stage
        self.stage=stage
        for name,p in self.network.named_parameters():
            p.requires_grad_(stage>=3 if name.startswith(('encoder.','point_transformer_feature_adapter.')) else stage>=2 and self.allowed(name))
        self.network.args.encoder_0grad=stage<3
        self.network.eval() # BN statistics are inherited, never updated on one cloud.
        if previous!=stage:
            self.network.point_transformer_feature_cache.clear();self.network._point_transformer_feature_cache_bytes=0

    def attach(self):
        m=self.network;a=m.actuator;owner=self
        m._full_need_grad=True
        clone_method(m,'_point_transformer_features_for_nodes',[('grad_enabled = not frozen_encoder', 'grad_enabled = not frozen_encoder and self._full_need_grad')])
        # Differentiate learned centering/scaling. These have the inherited forward values.
        original_normalize=a._normalize_candidate_network_score
        def normalize(_self,value,scored_mask=None,return_audit=False):
            base=original_normalize(value,scored_mask,return_audit=return_audit)
            v=value.float()
            if torch.is_tensor(scored_mask) and scored_mask.numel()==v.numel() and bool(scored_mask.any()):
                v=torch.where(scored_mask,v,v[scored_mask].mean())
            live=differentiable_pool_score(v,a.args)
            frozen=base[0] if return_audit else base
            exact=frozen.detach()+(live-live.detach())
            return (exact,base[1]) if return_audit else exact
        a.__dict__['_normalize_candidate_network_score']=types.MethodType(normalize,a)
        original_standardize=a._standardize_candidate_feature
        def standard(value):
            base=original_standardize(value);live=differentiable_standardize(value)
            return base.detach()+(live-live.detach())
        a.__dict__['_standardize_candidate_feature']=standard
        clone_method(a,'_gather_candidate_head_scores', [('direction_logit.detach().square()', 'direction_logit.square()'),(').sqrt(),',').clamp_min(1e-24).sqrt(),'),('network_score[scored_mask].mean().detach()', 'network_score[scored_mask].mean()')])
        # A zero-RMS tensor needs a finite derivative, unlike sqrt(0).clamp(...).
        original_adapt=m._adapt_point_transformer_features
        def adapt(_self,value):
            rms=feature_rms(value);scale=max(float(getattr(m.args,'point_transformer_node_feature_scale',.25)),0.)
            return m.point_transformer_feature_adapter((value/rms.to(value)).clamp(-8.,8.))*scale
        m.__dict__['_adapt_point_transformer_features']=types.MethodType(adapt,m)
        found=[]
        for name,method in inspect.getmembers(type(a),inspect.isfunction):
            source=textwrap.dedent(inspect.getsource(method))
            if 'order_tensor = sample_where_order(policy_logits,' in source:found.append((name,method,source))
        if len({id(v[1]) for v in found})!=1:raise ValueError('Expected one executed observer policy')
        name,method,source=found[0]
        source=source.replace('order_tensor = sample_where_order(policy_logits,',
            'order_tensor = self._full_order(operation, policy_logits, requested_counts[operation],')
        source=source.replace('actor_centered.detach().square().mean().sqrt().clamp_min(1.0)',
            'actor_centered.square().mean().clamp_min(1e-24).sqrt().clamp_min(1.0)')
        space=dict(method.__globals__);exec(compile(source,inspect.getsourcefile(method),'exec'),space)
        a.__dict__['_full_order']=self.order
        for alias,_,_ in found:a.__dict__[alias]=types.MethodType(space[method.__name__],a)

    @contextmanager
    def active(self):
        self.trace=[];self.amount_trace=None;self.used=set()
        self.key=fingerprint((self.network.args._current_input_file if hasattr(self.network.args,'_current_input_file') else None,))
        with patch.object(jp,'sample_joint_amounts',self.amount):yield

    def input_key(self):
        return fingerprint((self.network.args._current_input_file,self.network.args.route6_voxel_size))

    def amount(self,selector,means,gate,bins,maximum,phase,training,*args,**kwargs):
        key=self.input_key();self.key=key
        original=self._amount_original
        if self.capture:self.refs.setdefault(key,{}).setdefault('amount',dict(selector=selector.detach().clone(),means={k:v.detach().clone() for k,v in means.items()},gate=gate.detach().clone(),bins=bins.detach().clone()))
        stochastic=self.stochastic
        ref=self.refs.get(key,{}).get('amount')
        if stochastic and ref is None:raise ValueError('No initial observer distribution for this training input')
        adjusted=selector
        prior=selector.new_zeros((3,len(bins)))
        if stochastic:
            basis=bins/float(maximum)
            for i,op in enumerate(OPS):
                z=(ref['selector'][i] if ref['selector'].ndim==2 else ref['selector'])+ref['means'][op]*basis+ref['gate'][i]*(bins>0).to(selector)
                center=z.argmax();distance=torch.arange(len(bins),device=selector.device)-center
                prior[i]=-2.*distance.float().square()
            adjusted=selector[None,:]+prior if selector.ndim==1 else selector+prior
        state=torch.get_rng_state();torch.set_rng_state(self.rng.get_state())
        try:value=original(adjusted,means,gate,bins,maximum,1. if stochastic else 0.,stochastic,
                fine_sigma=self.sigma,uniform_fraction=0.,temperature_override=self.temperature,fine_std_override=self.sigma)
        finally:self.rng.set_state(torch.get_rng_state());torch.set_rng_state(state)
        kl=selector.sum()*0.
        if stochastic:
            base=original(ref['selector'],ref['means'],ref['gate'],bins,maximum,0.,False)
            for i,op in enumerate(OPS):
                p0=((base['logits'][op]+prior[i])/self.temperature).softmax(0)
                logp=((value['logits'][op])/self.temperature).log_softmax(0)
                kl=kl+(p0*(p0.clamp_min(1e-30).log()-logp)).sum()
                kl=kl+p0[bins>0].sum()*(means[op]-ref['means'][op]).square()/(2*self.sigma**2)
        self.amount_trace=(value,kl);return value

    def order(self,operation,z,requested,*args,**kwargs):
        key=self.input_key();ref=self.refs.setdefault(key,{}) if self.capture else self.refs.get(key,{})
        if self.capture:ref.setdefault(operation,dict(logits=z.detach().clone(),order=jp.sample_where_order(z,0.,False)))
        sample=self.stochastic
        if sample:
            if operation not in ref:raise ValueError('Missing initial Where distribution')
            initial=ref[operation];indices=initial['order'];n=len(indices)
            if initial['logits'].shape!=z.shape:raise ValueError('Where pool dimensions changed')
            if n>1:
                edge=max(0,min(int(requested),n-1));lo=max(0,edge-self.band);hi=min(n-1,edge+self.band)
                spread=(initial['logits'][indices[lo]]-initial['logits'][indices[hi]]).abs().detach()
                tau=max(float(spread)/6.,1e-6)*self.temperature
            else:tau=self.temperature
            if float(torch.rand((),generator=self.rng))<self.global_fraction:tau*=10.
            # Every legal candidate retains support. Only the noise scale uses
            # the frozen initial boundary; no reference prefix is forced.
            subset=torch.nonzero(torch.isfinite(z),as_tuple=False).flatten()
            if not torch.equal(subset.sort().values,indices.sort().values):raise ValueError('Legal Where support changed')
            noise=torch.rand((len(subset),),generator=self.rng).to(z).clamp(1e-7,1-1e-7)
            permutation=torch.argsort(z[subset]/tau-torch.log(-torch.log(noise)),descending=True)
            order=subset[permutation];left=0;kl=z[subset].sum()*0.
        else:
            order=jp.sample_where_order(z,0.,False);tau=1.;left=0;subset=order;permutation=torch.arange(len(order),device=order.device);kl=z[torch.isfinite(z)].sum()*0.
        self.trace.append(dict(op=operation,z=z,order=order,subset=subset,permutation=permutation,left=left,kl=kl,tau=tau,requested=int(requested)))
        return order

    def score(self,debug):
        terms=[];kls=[];audit=[];key=self.key
        self.last_amount_audit=None
        if self.amount_trace is not None:
            value,kl=self.amount_trace;terms.extend(value['log_probs'].values());kls.append(kl)
            self.last_amount_audit={}
            for op in OPS:
                if int(value['indices'][op])!=debug['_joint_action']['amount_indices'][op]:raise ValueError('Amount sample and execution differ')
                if float(value['samples'][op].detach())!=debug['_joint_action']['fine_samples'][op]:raise ValueError('Fine sample and execution differ')
                self.last_amount_audit[op]=dict(index=int(value['indices'][op]),ratio=float(value['ratios'][op].detach()),
                    mean=float(value['means'][op].detach()),fine_sample=float(value['samples'][op].detach()),
                    log_probability=float(value['log_probs'][op].detach()),logits=value['logits'][op].detach().tolist(),
                    stochastic=self.stochastic,temperature=value['temperature'],sigma=self.sigma if self.stochastic else 0.)
        for trace in self.trace:
            op=trace['op'];ids=debug['_joint_candidate_ids'][op];actual=debug['_joint_action']['where_prefix_ids'][op];n=len(actual)
            expected=[ids[i] for i in trace['order'][:n].tolist()]
            if expected!=actual:raise ValueError('Where sample and executor attempts differ')
            ref=self.refs.get(key,{}).get(op)
            if self.capture:ref['pool_sha256']=fingerprint(ids)
            elif self.stochastic and ref.get('pool_sha256')!=fingerprint(ids):raise ValueError('Reference/current pool order differs')
            attempted=max(0,min(len(trace['subset']),n-trace['left']))
            terms.append(jp.where_prefix_log_prob(trace['z'][trace['subset']],trace['permutation'],attempted,1.,self.stochastic,temperature_override=trace['tau']))
            if self.stochastic and len(trace['order']):
                remaining=trace['order'][max(0,min(n-1,len(trace['order'])-1)):]
                p0=(ref['logits'][remaining]/trace['tau']).softmax(0)
                trace['kl']=(p0*(p0.clamp_min(1e-30).log()-(trace['z'][remaining]/trace['tau']).log_softmax(0))).sum()
            kls.append(trace['kl']);audit.append(dict(operation=op,pool=len(ids),requested=trace['requested'],attempted=n,sampled_band=len(trace['subset']) if self.stochastic else 0,where_temperature=trace['tau'],scored_attempts=attempted if self.stochastic else 0,pool_sha256=fingerprint(ids),log_probability=float(terms[-1].detach())))
        self.last_trace=audit
        self.kl=torch.stack(kls).mean() if kls else next(self.network.parameters()).sum()*0.
        return torch.stack(terms).sum() if terms else self.kl*0.
