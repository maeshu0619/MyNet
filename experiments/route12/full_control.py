"""Research unfreezing is not permission to adopt a model."""
from dataclasses import dataclass
from .bd_control import StageGate,admissible

@dataclass
class ResearchGate(StageGate):
    def effective(self):
        if self.stage==1:return any(self.evidence.get(k,False) for k in self.evidence if k.startswith('first.')) and self.evidence.get('second.actor',False)
        return self.evidence.get('observer.heads' if self.stage==2 else 'observer.encoder',False)
    def research(self,cycle,data_valid):
        if self.stage>=self.maximum or not data_valid or cycle-self.entered<self.minimum or not self.effective():return False
        old=self.stage;self.stage+=1;self.entered=cycle;self.evidence={}
        self.transitions.append(dict(curve=cycle,training_step=9*cycle,previous=old,stage=self.stage,reason='bounded_research_scope_expansion_not_model_adoption'))
        return True
    def consider(self,initial,value,cycle,gradient_effective,edits_changed,plateau=False):
        previous=self.best.get(str(self.stage),initial)
        improved=admissible(initial,value) and value['j_bd']<previous['j_bd']-1e-8
        if improved:self.best[str(self.stage)]=dict(value)
        return dict(improved=improved,advance=False,reason='development_best_only_research_gate_separate')
