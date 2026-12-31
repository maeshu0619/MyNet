"""Same-state teacher-forced KL for the independent staged-joint process."""
import copy
import torch
from unittest.mock import patch
from experiments.route11.inherited_policy import Decisions
from experiments.route9_precision.learner import select
from experiments.route9_precision.edits import Edits, identity
from experiments.route9_toprefine.candidates import CandidateSet, MARGIN as FINE_MARGIN
from experiments.route9_toprefine.actual import order_rows
from experiments.route9_toprefine.model import choose as choose_top, GATE
from experiments.route9_selector.candidates import ViewFeatures
from experiments.route9_selector.train import MARGIN
from experiments.route11.inherited_policy import Dispersed


def categorical_kl(p0,p):
    return (p0*(p0.clamp_min(1e-30).log()-p.clamp_min(1e-30).log())).sum()

class JointDraw(Decisions):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.kls=[];self.audit_probs=[]
    def pick_ref(self,name,logits,reference):
        p=(1-self.epsilon)*(logits/self.temperature).softmax(0)+self.epsilon/len(logits)
        p0=(1-self.epsilon)*(reference/self.temperature).softmax(0)+self.epsilon/len(logits)
        self.kls.append(categorical_kl(p0.detach(),p))
        self.audit_probs.append(dict(head=name,tv=float((p-p0).abs().sum().detach()/2),choices=len(p)))
        return self.pick(name,logits)

class DispersedJoint(Dispersed):
    def scores(self,x):
        with torch.set_grad_enabled(self.decisions.learn):
            logits=self.model.scores(x)
            with torch.no_grad():ref=self.model._joint_reference[0].scores(x)
            j=self.decisions.pick_ref('dispersed_prune',logits,ref)
        return torch.nn.functional.one_hot(torch.tensor(j),len(logits))

def refinement(pool,model,draw):
    edits=pool.edits
    if not draw.learn:return select(model,edits,'fine_plus',FINE_MARGIN)[0]
    rows=list(edits.generate('fine_plus'))
    if len(rows)==1:return edits.anchor
    x=torch.from_numpy(edits.encode(rows));logits=model.utility(x)
    with torch.no_grad():ref=model._joint_reference[0].utility(x)
    margins=logits.new_full(logits.shape,FINE_MARGIN);margins[0]=0.
    j=draw.pick_ref('fine',logits-margins,ref-margins);focused=rows[j]
    if not j or not focused.get('scope') or focused.get('variant') in ('add','count'):return focused
    visited={identity(r) for r in rows}
    extra=[r for r in edits.generate('fine_plus',around=focused) if identity(r) not in visited]
    if not extra:return focused
    x=torch.from_numpy(edits.encode(extra))
    new=model.utility(x)
    with torch.no_grad():rnew=model._joint_reference[0].utility(x)
    j2=draw.pick_ref('fine_neighborhood',torch.cat((logits[j:j+1],new)),torch.cat((ref[j:j+1],rnew)))
    return [focused,*extra][j2]

def group_pool(env,models,draw):
    r=models.foundation
    if not draw.learn:return CandidateSet(env,r.config['structural_budget'],r.prune,r.fine)
    pool=CandidateSet.__new__(CandidateSet)
    pool.edits=Edits(env,r.config['structural_budget'],DispersedJoint(r.prune,draw));pool.protected=r.fine
    row=refinement(pool,r.fine,draw);pool.anchor=dict(row,variant=row.get('variant','anchor'))
    pool.rows,pool.geometry,pool._backup=[],{},None
    return pool

def top_decision(pool,model,trial,draw):
    if not draw.learn:return choose_top(pool,model,*trial)[0]
    rich,parent_moves=(*trial,False)[:2];rows=pool.generate(rich,parent_moves)
    if not rich and len(rows)>1:pool.backup_geometry()
    x=pool.encode(rows);ids=[i for i in order_rows(rows,x) if rich or rows[i]['proposer']=='existing'];ids=ids[:9] if rich else ids[:3]
    if not ids:return pool.anchor
    x=torch.from_numpy(x[ids]);scores=-model(x).amax(1)
    with torch.no_grad():ref=-model._joint_reference[0](x).amax(1)
    gate=scores.new_tensor([getattr(model,'gate',GATE)])
    return [pool.anchor,*(rows[i] for i in ids)][draw.pick_ref('top',torch.cat((gate,scores)),torch.cat((gate,ref)))]

class LocalJoint:
    def __init__(self,actor,draw):self.actor,self.draw=actor,draw
    def propose(self,view,start,settings,rank):
        if not self.draw.learn or rank>0:return self.actor.propose(view,start,settings,rank)
        import experiments.route9_stability.proposal as mod
        original_cat,original_normal=mod.categorical,mod.Normal
        recorded=[];normals=[]
        class Dist:
            def __init__(self,d,index=None):self.d,self.index=d,index
            @property
            def probs(self):return self.d.probs
            def sample(self):
                i=self.d.sample() if self.index is None else self.index
                if self.index is None:recorded.append((self.d,i))
                return i
            def log_prob(self,x):return self.d.log_prob(x)
        def cat_current(*a,**kw):return Dist(original_cat(*a,**kw))
        class NDist:
            def __init__(self,d,sample=None):self.d,self.value=d,sample
            def sample(self):
                v=self.d.sample() if self.value is None else self.value
                if self.value is None:normals.append((self.d,v))
                return v
            def log_prob(self,x):return self.d.log_prob(x)
        def normal_current(*a,**kw):return NDist(original_normal(*a,**kw))
        settings=dict(settings,epsilon=self.draw.epsilon,temperature=self.draw.temperature)
        with patch.object(mod,'categorical',cat_current),patch.object(mod,'Normal',normal_current):
            row,parts,audit=self.actor.propose(view,start,settings)
        ci=iter(recorded);ni=iter(normals)
        def cat_ref(*a,**kw):
            actual,i=next(ci);reference=original_cat(*a,**kw)
            with torch.enable_grad():self.draw.kls.append(categorical_kl(reference.probs.detach(),actual.probs))
            return Dist(reference,i)
        def normal_ref(*a,**kw):
            actual,v=next(ni);reference=original_normal(*a,**kw)
            with torch.enable_grad():self.draw.kls.append(torch.distributions.kl_divergence(reference,actual).sum())
            return NDist(reference,v)
        with torch.no_grad(),patch.object(mod,'categorical',cat_ref),patch.object(mod,'Normal',normal_ref):
            self.actor._joint_reference[0].propose(view,start,settings)
        if parts:self.draw.logp.append(torch.stack(tuple(parts.values())).sum())
        self.draw.audit.append(dict(head='local_proposal',**audit))
        return row,parts,audit

def select_first(pool,start,selector,draw):
    view=ViewFeatures(pool,start)
    try:
        rows=view.shortlist(LocalJoint(selector.actor,draw))
        if not rows:return start,[]
        x=view.vectors(rows);values,_=selector.model(x)
        with torch.no_grad():ref,_=selector.model._joint_reference[0](x)
        gains=-(values+values.new_tensor(selector.offset)).amax(1)
        rg=-(ref+ref.new_tensor(selector.offset)).amax(1)
        if not torch.isfinite(gains).all():return start,rows
        gate=gains.new_tensor([MARGIN]);logits=torch.cat((gate,gains))
        j=draw.pick_ref('first_selector',logits,torch.cat((gate,rg))) if draw.learn else draw.pick('first_selector',logits)
        return [start,*rows][j],rows
    finally:view.close()

def install(model):
    for name,module in model.first.items():
        if name=='root' and hasattr(model,'reference_root'):
            module._joint_reference=model.reference_root
        else:
            module._joint_reference=(copy.deepcopy(module).eval().requires_grad_(False),)
