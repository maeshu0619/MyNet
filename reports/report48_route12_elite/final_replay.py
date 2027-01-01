"""Replay fixes: no Adam drift without Actor supervision; honor ablations."""
import inspect,textwrap
from . import elite
from .guarded_replay import GuardedReplay


# Preserve the tested loss exactly, except its neutral zero must not create a
# spurious zero Actor gradient when the batch contains no positive Actor label.
source=textwrap.dedent(inspect.getsource(elite.EliteReplay.head_loss))
old='zero=next(actor.parameters()).sum()*0.'
if source.count(old)!=1:raise RuntimeError('Head replay source contract changed')
space=dict(elite.EliteReplay.head_loss.__globals__)
exec(compile(source.replace(old,'zero=next(scorer.parameters()).sum()*0.'),__file__+':head-loss','exec'),space)


class FinalReplay(GuardedReplay):
    head_loss=space['head_loss']

    def step(self,kind,event,opts,groups):
        if ((self.args.learn=='first'and kind=='heads')or
            (self.args.learn=='second'and kind=='observer')):
            return dict(kind=kind,updated=False,reason='Replay honors the declared module ablation',new_actual=0)
        if kind=='heads':
            labels={c['id']for c in event['bd_teacher'].get('candidates',[])if 'invalid'not in c}
            if not any(c['id']in labels for c in event['candidates']):
                return dict(kind=kind,updated=False,reason='No valid measured BD label; no momentum-only step',new_actual=0)
        return super().step(kind,event,opts,groups)


def setup(root,source_root,model,observer,args,state=None):
    if args.mode in ('evaluate','infer'):state=None
    elite.CURRENT=FinalReplay(root,source_root,model,observer,args,state)
    return elite.CURRENT
