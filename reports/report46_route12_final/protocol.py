"""Report44: sampling controls and read-only conditional probability diagnostics."""
import math,copy
from pathlib import Path
import torch
from experiments.route12 import full_run, full_point
from experiments.route12.full_observer import FullObserver
from models.utils.training.joint_voxel_policy import where_prefix_log_prob
ORIGINAL_PROPOSALS=full_point.proposals


def proposals(corpus,*args,**kwargs):
    options,draws=ORIGINAL_PROPOSALS(corpus,*args,**kwargs)
    corpus.report44_options={o['id']:o for o in options}
    return options,draws


def schedule(args,cycle,training):
    if not training:return 0.,1.,.04
    progress=min(1.,cycle/max(1,args.horizon_curves//2))
    blend=.5+.5*math.cos(math.pi*progress)
    epsilon=args.epsilon_floor+(args.epsilon-args.epsilon_floor)*blend
    if args.epsilon==0:epsilon=0.
    if args.exploration_profile=='legacy':
        fraction=epsilon/args.epsilon if args.epsilon else 0.
    else:
        # Same conditional noise law in A/B/C: epsilon changes the coin only.
        fraction=(.08+.18*blend)/.26
    return epsilon,max(.6,args.temperature*(.6+.4*fraction)),(.015+.025*fraction)*getattr(args,'amount_sigma_scale',1.)


def prepare(model,observer,args):
    if args.learn=='none':
        model.requires_grad_(False)
        if observer is not None:
            observer.network.requires_grad_(False)
            observer.network.args.encoder_0grad=True
            observer.report44_frozen=True
    return full_run.parameter_groups(model,observer)


def install_frozen_stage():
    old=FullObserver.set_stage
    def stage(self,value):
        old(self,value)
        if getattr(self,'report44_frozen',False):
            self.network.requires_grad_(False)
            self.network.args.encoder_0grad=True
    FullObserver.set_stage=stage


def install_baseline_cache():
    # CPU native_curve runs before the usual point collector installs reuse.
    # Install the SAME guarded physical lookup first; learned outputs are absent.
    from experiments.route12.cpu_diagnostic import Corpus
    from experiments.route12.integrated_training import install_reuse
    old=Corpus.native_curve
    def curve(self,name):
        if name not in self.curves:install_reuse(self.envs.get(self.records[name]))
        return old(self,name)
    Corpus.native_curve=curve


def point_audit(*args,**kwargs):
    value=full_point._update(*args,**kwargs)
    rng_after_action=torch.get_rng_state()
    model,_,corpus=args[:3]
    if not hasattr(model,'_report44_scorer_reference'):
        from experiments.route12.joint_run import ORIGINAL
        reference=copy.deepcopy(model.second['scorer']).eval().requires_grad_(False)
        reference.load_state_dict(torch.load(ORIGINAL,map_location='cpu')['scorer'])
        # Training-only reference; excluded from deployed parameters/optimizers.
        model._report44_scorer_reference=(reference,)
    for c in value['candidate_details']:
        o=corpus.report44_options[c['id']]
        with torch.no_grad():c['report44_reference_predicted_gain']=model._report44_scorer_reference[0](o['features'],o['x']).tolist()
    conditionals=[]
    temperature=value['temperature'] if value['proposal_exploration_branch'] else 1.
    for draw in getattr(corpus,'last_decisions',[]):
        head_values=[]
        for h,x,i in draw.trace:
            with torch.no_grad():
                p=model.second['actor'].distribution(h,x,0.,temperature)
                ref=model.second['actor']._joint_reference[0].distribution(h,x,0.,temperature)
            head_values.append(dict(head=int(h),index=int(i),support=len(p),
                probability=float(p[i]),reference_probability=float(ref[i]),
                entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
                rank=int((p>p[i]).sum())+1,reference_rank=int((ref>ref[i]).sum())+1,
                total_variation=float((p-ref).abs().sum()/2)))
        conditionals.append(dict(heads=head_values,
            log_probability=sum(math.log(max(v['probability'],1e-30)) for v in head_values),
            reference_log_probability=sum(math.log(max(v['reference_probability'],1e-30)) for v in head_values)))
    value['report44_proposal_probability_audit']=conditionals
    # Assign only where the emitter/draw correspondence is unambiguous.
    if len(conditionals)==len(value['candidate_details']):
        for candidate,probe in zip(value['candidate_details'],conditionals):
            if abs(math.exp(probe['log_probability'])-candidate['proposal_probability'])>1e-5:
                raise ValueError('Conditional probability trace does not match emitted proposal')
            candidate['report44_probability_audit']=probe
    observer=getattr(corpus,'where',None)
    if observer is not None:
        traces=[]
        for t in observer.trace:
            op=t['op'];n=len(corpus.observer_debug['_joint_action']['where_prefix_ids'][op])
            reference=observer.refs.get(observer.key,{}).get(op)
            if reference is None:continue
            if observer.stochastic:
                order=t['order'];temperature=t['tau']
                before=where_prefix_log_prob(reference['logits'],order,n,1.,True,temperature_override=temperature)
                now=where_prefix_log_prob(t['z'].detach(),order,n,1.,True,temperature_override=temperature)
                traces.append(dict(operation=op,attempted=n,temperature=temperature,
                    start_entropy=float(-(t['z'].detach().div(temperature).softmax(0)*t['z'].detach().div(temperature).log_softmax(0)).nan_to_num().sum()),
                    reference_log_probability=float(before),log_probability=float(now)))
        value['report44_where_probability_audit']=traces
    if not torch.equal(rng_after_action,torch.get_rng_state()):
        raise RuntimeError('Read-only probability/scorer diagnostics changed sampling RNG')
    return value
