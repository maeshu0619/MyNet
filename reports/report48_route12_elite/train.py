"""Independent fresh BD-PG + measured elite self-imitation entry (CPU runtime)."""
import functools,hashlib,inspect,linecache,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from reports.report46_route12_final import entry,protocol
    from reports.report47_route12_scratch import train as fresh,cached_cpu
    from reports.report46_route12_final import formal
    from reports.report48_route12_elite import elite,monitor
    parser_before=entry.parser
    def parser():
        p=parser_before()
        p.add_argument('--elite-observer-updates',type=int,default=1)
        p.add_argument('--elite-head-updates',type=int,default=4)
        p.add_argument('--elite-capacity',type=int,default=32)
        p.add_argument('--elite-fraction',type=float,default=.25)
        p.add_argument('--elite-weight',type=float,default=.05)
        p.add_argument('--elite-aux-temperature',type=float,default=.001)
        p.add_argument('--elite-observer-lr-scale',type=float,default=10.)
        return p
    entry.parser=parser
    old_replot=formal.replot
    def replot(root,destination):
        import json
        result=old_replot(root,destination)
        monitor.render(lambda *args:None,Path(destination)if destination else root,
            json.loads((Path(root)/'history.json').read_text()),json.loads((Path(root)/'validation_history.json').read_text()))
        return result
    formal.replot=replot
    original_install=fresh.install
    def install():
        original_install()
        from experiments.route12 import full_run
        source=inspect.getsource(entry.BASE)
        edits=[
            ('groups=parameter_groups(model,observer)',
             "elite=report48_setup(root,source_root,model,observer,a,d.get('elite_replay') if a.resume or a.mode in ('evaluate','infer') else None)\n            groups=parameter_groups(model,observer)"),
            ("return dict(schema='route12-full-bd-v1',model=model.state_dict()",
             "return dict(schema='route12-full-bd-v1',elite_replay=elite.state(),model=model.state_dict()"),
            ("details.append(json_safe(dict(q=q,**value)))",
             "elite.capture_point(value.pop('_elite_event',None))\n                    details.append(json_safe(dict(q=q,**value)))"),
            ('update_count+=1\n                for key,ps in groups.items():',
             "update_count+=1\n                replay_audit=elite.after_curve(name,data,opts,groups,cycle+1,teacher_audit,baselines[name]['bd'])\n                update_count+=replay_audit['optimizer_rounds']\n                data['summary']['elite_replay']=replay_audit\n                data['summary']['pg_optimizer_updates']=cycle+1 if a.learn!='none' else 0\n                data['summary']['replay_optimizer_updates']=elite.steps\n                for key,ps in groups.items():")]
        for old,new in edits:
            if source.count(old)!=1:raise RuntimeError('Elite runner source contract changed: '+old[:75])
            source=source.replace(old,new)
        filename=str(Path(__file__).resolve())+':elite-main'
        linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
        full_run.report48_setup=elite.setup
        namespace=dict(vars(full_run),report48_setup=elite.setup)
        exec(compile(source,filename,'exec'),namespace);entry.BASE=namespace['main']
        previous=protocol.point_audit
        protocol.point_audit=functools.partial(elite.point_wrapper,previous)
        original_render=full_run.render
        full_run.render=full_run.preserve_rng(functools.partial(monitor.render,original_render))
        before_manifest=entry.manifest
        def manifest():
            value=before_manifest();repo=Path(__file__).resolve().parents[2]
            for name in ('train.py','elite.py','observer_replay.py','monitor.py'):
                path=Path(__file__).resolve().with_name(name);value[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
            return value
        entry.manifest=manifest
    fresh.install=install
    options=list(sys.argv[1:]if argv is None else argv)
    check=parser();next(x for x in check._actions if x.dest=='run_root').required=False
    a=check.parse_known_args(options)[0]
    if not(0<=a.elite_observer_updates<=8 and 0<=a.elite_head_updates<=32 and 2<=a.elite_capacity<=256
           and 0<a.elite_fraction<=1 and 0<=a.elite_weight<=1 and 0<a.elite_aux_temperature<=1
           and 0<a.elite_observer_lr_scale<=100):raise ValueError('Invalid bounded elite configuration')
    return cached_cpu.main(options)


if __name__=='__main__':raise SystemExit(main())
