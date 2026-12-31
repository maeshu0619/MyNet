"""Report44 experiment adapter. Original Report43 files are never edited.

The materialized runner and adapter source hashes are saved in every new Run.
Only noise scheduling, read-only telemetry and the fixed-weight control change.
"""
import inspect,hashlib,sys,textwrap
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route12 import full_run
from reports.report46_route12_final import protocol, learning

BASE=full_run.main
PARSER=full_run.parser
MANIFEST=full_run.source_manifest
SCHEDULE='''fraction=min(1.,cycle/max(1,a.horizon_curves//2))
                epsilon=a.epsilon_floor+(a.epsilon-a.epsilon_floor)*(.5+.5*np.cos(np.pi*fraction)) if training else 0.
                if a.epsilon==0:epsilon=0.
                temperature=max(.6,a.temperature*(.6+.4*(epsilon/a.epsilon if a.epsilon else 0.))) if training else 1.'''


def parser():
    p=PARSER()
    p.add_argument('--exploration-profile',choices=['controlled','legacy'],default='controlled')
    p.add_argument('--amount-sigma-scale',type=float,default=1.,help='Independent conditional Amount noise multiplier; default unchanged')
    p.add_argument('--scorer-lr-scale',type=float,default=10.)
    p.add_argument('--lr-floor',type=float,default=.2)
    return p


def manifest():
    value=MANIFEST();repo=Path(__file__).resolve().parents[2]
    for name in ('entry.py','protocol.py','learning.py'):
        path=Path(__file__).resolve().with_name(name)
        value[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return value


def main(argv=None):
    args=parser().parse_args(argv)
    if not (0<args.amount_sigma_scale<100):raise ValueError('Amount sigma scale must be finite and positive')
    protocol.install_frozen_stage()
    protocol.install_baseline_cache()
    protocol.full_point.proposals=protocol.proposals
    source=textwrap.dedent(inspect.getsource(BASE))
    edits=[(SCHEDULE,'epsilon,temperature,sigma=report44_schedule(a,cycle,training)'),
        ('observer.sigma=.015+.025*(epsilon/a.epsilon if a.epsilon else 0.)','observer.sigma=sigma'),
        ('groups=parameter_groups(model,observer)','groups=report44_prepare(model,observer,a)'),
        ('gate=StageGate(stage=', 'report46_configure(opts,model,a)\n            gate=StageGate(stage='),
        ('data=collect(name,True,cycle)', 'lr_factor=report46_rates(cfg,opts,a,cycle)\n                data=collect(name,True,cycle)\n                data[\'summary\'][\'lr_factor\']=lr_factor'),
        ("pg=policy_loss(data['first_logps'],data['second_logps'],av1,av2)",
         "pg,variance_audit=report46_policy(data,av1,av2,baselines,name)\n                        data['summary']['variance_control']=variance_audit")]
    for old,new in edits:
        if source.count(old)!=1:raise ValueError('Report43 runner source contract changed: '+old[:70])
        source=source.replace(old,new)
    namespace=dict(vars(full_run),parser=parser,source_manifest=manifest,
        report44_schedule=protocol.schedule,report44_prepare=protocol.prepare,_update=protocol.point_audit,
        report46_configure=learning.configure_optimizers,report46_rates=learning.prepare_rates,
        report46_policy=learning.controlled_policy_loss,scorer_losses=learning.scorer_losses)
    exec(compile(source,str(Path(__file__).resolve())+':materialized','exec'),namespace)
    # The entry/protocol plus immutable original full_run are captured by manifest.
    return namespace['main'](argv)


if __name__=='__main__':main()
