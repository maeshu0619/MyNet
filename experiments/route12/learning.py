"""Route10 updates with an additional non-underflowing probability diagnostic."""
import torch
from experiments.route10.learning import Learner as BaseLearner


class Learner(BaseLearner):
    def sample(self, corpus, preview, state, decision, group, prefer):
        result=super().sample(corpus,preview,state,decision,group,prefer)
        self.sample_log_probability=float(torch.stack(decision.logp).sum().detach())
        return result

    def update(self,*args,**kwargs):
        result=super().update(*args,**kwargs)
        result['policy_log_probability']=self.sample_log_probability
        return result
