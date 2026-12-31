"""BD-gain-weighted scorer supervision; unchanged sampler and primary BD-PG.

D improved recall but introduced costlier false acceptances. Weighting by the
measured gain magnitude targets that imbalance, rather than classification
counts alone. The 0.1 pp scale is the existing scorer temperature, not a target
performance value. Primary rewards and likelihoods are never clipped/rescaled.
"""
import hashlib,inspect,linecache,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from reports.report46_route12_final import calibrated,entry,formal,learning


def make_losses():
    source=inspect.getsource(learning.scorer_losses)
    edits=[(
        'signs.append(tau*torch.nn.functional.softplus(\n                    -target[active].sign()*pred[active]/tau).mean())',
        'weights=(target[active].abs()/tau).clamp(max=10.)\n                signs.append(tau*(weights*torch.nn.functional.softplus(\n                    -target[active].sign()*pred[active]/tau)).mean())'),(
        'ranking.append(tau*torch.nn.functional.softplus((scores[b]-scores[a])/tau))',
        'ranking.append((truth[a]-truth[b]).clamp(max=1.)*torch.nn.functional.softplus((scores[b]-scores[a])/tau))')]
    for old,new in edits:
        if source.count(old)!=1:raise RuntimeError('Gain-weighted scorer contract changed')
        source=source.replace(old,new)
    filename=str(Path(__file__).resolve())+':gain-weighted-scorer'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    namespace=dict(vars(learning));exec(compile(source,filename,'exec'),namespace)
    result=namespace['scorer_losses'];result.__doc__=__doc__
    return result


def main(argv=None):
    learning.scorer_losses=make_losses()
    calibrated.install()
    original_parser=entry.parser
    def parser():
        p=original_parser();p.add_argument('--scorer-supervision',choices=['bd-gain-weighted'],default='bd-gain-weighted')
        return p
    entry.parser=parser
    original_manifest=entry.manifest
    def manifest():
        value=original_manifest();p=Path(__file__).resolve();repo=p.parents[2]
        value[str(p.relative_to(repo))]=hashlib.sha256(p.read_bytes()).hexdigest();return value
    entry.manifest=manifest
    args=formal.parser().parse_args(argv)
    if not 1<=args.scorer_steps<=32:raise ValueError('Bounded supervised scorer steps must be 1..32')
    return formal.main(argv)

if __name__=='__main__':raise SystemExit(main())
