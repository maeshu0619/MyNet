"""Predeclared development-only selection and stage gates."""
from dataclasses import dataclass, field


def admissible(initial, value, tolerance=1e-8):
    return (value['d1'] <= initial['d1'] + tolerance and
            value['d2'] <= initial['d2'] + tolerance)


@dataclass
class StageGate:
    stage: int = 1
    maximum: int = 4
    minimum: int = 2
    entered: int = 0
    best: dict = field(default_factory=dict)
    transitions: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    entry_metric: dict = field(default_factory=dict)
    observer_entry: list = field(default_factory=list)
    confirmation_count: int = 0
    confirmation_cycle: int = -1

    def observe(self, primary, gradients, updates):
        for name, count in updates.items():
            source = gradients if name == 'second.scorer' else primary
            if count > 0 and source.get(name, {}).get('nonzero', 0) > 0:
                self.evidence[name] = True

    def effective(self):
        required = {1: ['first.root', 'first.prune', 'first.fine', 'first.top',
                        'first.local_actor', 'first.selector', 'second.actor', 'second.scorer'],
                    2: ['observer.where'], 3: ['observer.adapter'], 4: ['observer.fusion']}[self.stage]
        return all(self.evidence.get(name, False) for name in required)

    def consider(self, initial, value, cycle, gradient_effective, edits_changed, plateau=False):
        key = str(self.stage)
        previous = self.best.get(key, initial)
        reference = self.entry_metric or initial
        safe = admissible(initial, value) and admissible(reference, value)
        improved = safe and value['j_bd'] < previous['j_bd'] - 1e-8
        if improved:
            self.best[key] = dict(value)
        reason = 'validation_not_improved'
        eligible = safe and value['j_bd'] < reference['j_bd'] - 1e-8 and value['j_bd'] <= self.best.get(key, initial)['j_bd'] + 1e-8
        qualified = eligible and gradient_effective and edits_changed
        if self.stage >= 2 and cycle > self.confirmation_cycle:
            self.confirmation_count = self.confirmation_count + 1 if qualified else 0
            self.confirmation_cycle = cycle
        confirmed = self.stage == 1 or self.confirmation_count >= 2
        advance = (qualified and confirmed and
                   cycle - self.entered >= self.minimum and self.stage < self.maximum)
        safe_plateau = (plateau and self.stage==1 and self.maximum>1 and safe and
                        value['j_bd']<=reference['j_bd']+1e-8 and gradient_effective and
                        not edits_changed and cycle-self.entered>=max(8,self.minimum))
        advance = advance or safe_plateau
        if advance:
            old = self.stage
            self.stage += 1
            self.entered = cycle
            self.entry_metric = {k:value[k] for k in ('d1','d2','j_bd')}
            self.evidence = {}
            self.confirmation_count = 0
            self.confirmation_cycle = -1
            self.transitions.append(dict(curve=cycle, training_step=9*cycle, previous=old, stage=self.stage))
            reason = ('validated_safe_stage1_plateau_expand_where' if safe_plateau else
                      'both_axes_safe_bd_improved_gradient_and_edit_effect')
        elif improved:
            reason = 'improved_but_gradient_edit_or_minimum_gate_pending'
        if qualified and not confirmed:
            reason = 'safe_improvement_pending_second_development_validation'
        return dict(improved=improved, advance=advance, reason=reason)
