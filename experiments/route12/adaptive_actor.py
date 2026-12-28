"""Independent, zero-initialized action-head residuals over inference features."""
import torch
from torch import nn
from experiments.route10.proposal import Actor,HEADS,FEATURES

class AdaptiveActor(Actor):
    def __init__(self):
        super().__init__()
        self.delta=nn.Parameter(torch.zeros(len(HEADS),FEATURES))

    @classmethod
    def inherit(cls,old,core_trainable=False):
        with torch.random.fork_rng(devices=[]):result=cls()
        result.load_state_dict(old.state_dict(),strict=False)
        for name,p in result.named_parameters():p.requires_grad_(core_trainable or name=='delta' or name.startswith('delta.'))
        return result

    def distribution(self,head,features,epsilon=0.,temperature=1.,exploration=None):
        x=torch.as_tensor(features,dtype=torch.float32)
        z=self.trunk(x)
        basis=z if getattr(self,'trunk_basis',False) else x
        residual=basis@self.delta[head]
        support=getattr(self,'support_widths',())
        if support:
            # Never extrapolate a newly learned residual into quantization
            # conditions that provided no training signal. The original actor
            # remains active there; no GT, shape ID or stored Plan is consulted.
            widths=x.new_tensor(support).log()
            mask=(x[:,11,None]-widths).abs().min(dim=1).values<1e-6
            residual=torch.where(mask,residual,torch.zeros_like(residual))
        logits=self.head(z)[:,head]+residual
        prior=.18*x[:,0]-.25*x[:,2]-.12*x[:,3]-.6*x[:,13]
        p=torch.softmax((logits+prior+.8*x[:,18])/temperature,0)
        if exploration is None:return (1-epsilon)*p+epsilon/len(p)
        weights=torch.as_tensor(exploration,dtype=p.dtype,device=p.device)
        return (1-epsilon)*p+epsilon*(weights/weights.sum())


class IsolatedActor(AdaptiveActor):
    """Separate Parameters also isolate Adam moments for unvisited heads."""
    def __init__(self):
        super().__init__()
        del self.delta
        self.delta=nn.ParameterList([nn.Parameter(torch.zeros(FEATURES)) for _ in HEADS])


class ContextActor(IsolatedActor):
    """Inherited nonlinear features provide state/action interactions per head."""
    trunk_basis=True
    def __init__(self):
        super().__init__()
        self.delta=nn.ParameterList([nn.Parameter(torch.zeros(24)) for _ in HEADS])
