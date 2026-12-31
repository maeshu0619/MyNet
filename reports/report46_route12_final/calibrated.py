"""Bounded scorer-calibration comparison over the SAME measured BD experiences.

The sampler, physical objective, PG and entire joint parameter scope are R46.
Extra updates fit only the Scorer to this curve's measured examples: no reused
policy log probabilities, extra Codec calls, teacher Plans or reference swaps.
"""
import hashlib,inspect,linecache,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from reports.report46_route12_final import entry,formal,formal_runtime,learning
from experiments.route12 import full_run


def refit(model,opts,corpus,name,data,args):
    traces=[]
    labelled=sum('true_gains' in c for q in data['summary'].get('bd_teachers',[]) for c in q.get('candidates',[]))
    if args.learn not in ('joint','second') or not data['summary']['valid'] or not labelled:
        return dict(extra_steps=0,traces=[],reason='no eligible measured scorer supervision or fixed control')
    params=list(model.second['scorer'].parameters());opt=opts['second']
    for i in range(args.scorer_steps-1):
        # Setting actor gradients to None excludes them from Adam moment and
        # step-counter updates as well as from parameter changes.
        opt.zero_grad(set_to_none=True)
        huber_sign,rank,_=learning.scorer_losses(model.second['scorer'],corpus.native_curve(name),data['rows'],data['teachers'])
        loss=.15*huber_sign+.04*rank;loss.backward()
        raw=float(torch.nn.utils.clip_grad_norm_(params,args.clip,error_if_nonfinite=True))
        before=[p.detach().clone() for p in params]
        opt.step()
        traces.append(dict(index=i+2,loss=float(loss.detach()),scorer_loss=float(huber_sign.detach()),
                           ranking_loss=float(rank.detach()),raw_norm=raw,clipped_norm=min(raw,args.clip),
                           updated=sum(int(torch.count_nonzero(p.detach()-b)) for p,b in zip(params,before))))
    return dict(extra_steps=len(traces),traces=traces,policy_replayed=False,new_actual=0,
                labels='same completed physical curve, supervised scorer only')


def install():
    original_parser=entry.parser
    def parser():
        p=original_parser();p.add_argument('--scorer-steps',type=int,default=8)
        return p
    entry.parser=parser
    original_manifest=entry.manifest
    def manifest():
        value=original_manifest();p=Path(__file__).resolve();repo=p.parents[2]
        value[str(p.relative_to(repo))]=hashlib.sha256(p.read_bytes()).hexdigest()
        return value
    entry.manifest=manifest
    original_install=formal_runtime.install
    def runtime():
        original_install()
        source=inspect.getsource(entry.BASE)
        old='for opt in opts.values():opt.step()\n                    update_count+=1'
        new=old+"\n                    data['summary']['scorer_refit']=report46_refit(model,opts,corpus,name,data,a)"
        if source.count(old)!=1:raise RuntimeError('Scorer calibration runner contract changed')
        source=source.replace(old,new)
        filename=str(Path(__file__).resolve())+':calibrated-main'
        linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
        full_run.report46_refit=refit
        namespace=dict(vars(full_run));exec(compile(source,filename,'exec'),namespace)
        entry.BASE=namespace['main']
    formal_runtime.install=runtime


def main(argv=None):
    install()
    args=formal.parser().parse_args(argv)
    if not 1<=args.scorer_steps<=32:raise ValueError('Bounded supervised scorer steps must be 1..32')
    return formal.main(argv)

if __name__=='__main__':raise SystemExit(main())
