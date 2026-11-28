"""A small joint policy: categorical Amounts and continuous Where coefficients.

One shared exploration draw broadens ALL three Amounts together. Its exact
joint mixture likelihood is used for the fresh score estimator. Replay is
explicit supervised likelihood fitting of the base policy, not on-policy PG.
"""
import math
import torch
from torch.distributions import Categorical,Normal


class CategoricalVoxelAction:
    def __init__(self,amount_logits,where_mean,where_std,ratios,exploration,where_location=None):
        self.logits=amount_logits.reshape(-1,3,len(ratios))
        self.ratios=torch.as_tensor(ratios,device=where_mean.device,dtype=torch.float64)
        self.where_mean,self.where_std=where_mean,where_std
        self.exploration=torch.as_tensor(exploration,device=where_mean.device,dtype=where_mean.dtype).reshape(-1)
        self.base_log_probs=self.logits.log_softmax(-1)
        self.where_location_function=where_location
        self.stddev=torch.cat((torch.zeros_like(self.logits.argmax(-1),dtype=where_mean.dtype),where_std),1)
        self.amount_probabilities=(1-self.exploration[:,None,None])*self.base_log_probs.exp()+self.exploration[:,None,None]/len(ratios)

    def where_location(self,amount_indices):
        if self.where_location_function is None:return self.where_mean
        # Categorical choices are observations in the conditional score, not
        # a fictitious reparameterized path through a discrete Amount.
        return self.where_location_function(amount_indices.detach().long())

    @property
    def mean(self):
        indices=self.logits.argmax(-1)
        return torch.cat((indices.to(self.where_mean.dtype),self.where_location(indices)),1)

    def sample(self):
        chosen=Categorical(logits=self.logits).sample()
        explore=torch.rand((len(chosen),1),device=chosen.device)<self.exploration[:,None]
        broad=torch.randint(len(self.ratios),chosen.shape,device=chosen.device)
        # Half the broad proposals preserve Add/Prune counts; half remain
        # fully independent. This is exploration support, never a forced Plan.
        balanced=torch.rand((len(chosen),),device=chosen.device)<.5
        broad[:,1]=torch.where(balanced,broad[:,0],broad[:,1])
        indices=torch.where(explore,broad,chosen)
        return torch.cat((indices.to(self.where_mean.dtype),
                          Normal(self.where_location(indices),self.where_std).sample()),1)

    def _amount_log_prob(self,action,mixed):
        index=action[:,:3].to(torch.long)
        if not torch.equal(index.to(action.dtype),action[:,:3]) or (index<0).any() or (index>=len(self.ratios)).any():
            raise ValueError('Invalid categorical Amount indices')
        base=self.base_log_probs.expand(index.shape[0],-1,-1).gather(-1,index[:,:,None]).squeeze(-1).sum(1)
        if not mixed:return base
        e=self.exploration
        k=len(self.ratios)
        broad=.5/k**3+.5*(index[:,0]==index[:,1]).to(action.dtype)/k**2
        return torch.logaddexp(torch.log1p(-e)+base,e.log()+broad.log())

    def log_prob(self,action,where_mask=None):
        where=Normal(self.where_location(action[:,:3]),self.where_std).log_prob(action[:,3:])
        if where_mask is not None:where=where*where_mask
        return self._amount_log_prob(action,True)+where.sum(1)

    def regression_log_prob(self,action,where_mask=None):
        where=Normal(self.where_location(action[:,:3]),self.where_std).log_prob(action[:,3:])
        if where_mask is not None:where=where*where_mask
        return self._amount_log_prob(action,False)+where.sum(1)

    def selected_ratios(self,action):
        return self.ratios[action[:,:3].long()]
