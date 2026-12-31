"""Report46 independent stabilized full BD joint training, dated logs and recovery."""
import argparse,contextlib,datetime,fcntl,hashlib,json,os,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from reports.report46_route12_final import entry
JST=datetime.timezone(datetime.timedelta(hours=9))
EXTRA={'log_root','diagnostic','dry_run'}
TRANSIENT={'run_root','resume','curves','budget','mode','output','checkpoint','reuse_run'}

def parser():
    p=entry.parser();p.description=__doc__
    next(a for a in p._actions if a.dest=='run_root').required=False
    p.set_defaults(curves=32,horizon_curves=32,series='loot,redandblack,david',observer_stage='full',
        validation_every=4,checkpoint_every=4,budget=3000,learn='joint',objective='bd',credit='rb',observer_lr=1e-6)
    p.add_argument('--log-root',type=Path,default=Path(os.environ.get('ROUTE12_LOG_ROOT','/data/maejima/log')),
        help='New runs: LOG_ROOT/YYYYMMDD/MyNet_train/HHMMSS, JST; resume keeps its original root')
    p.add_argument('--diagnostic',action='store_true',help='Permit bounded controls/validation-disabled tests; never labels them a formal model')
    p.add_argument('--dry-run',action='store_true',help='Print resolved settings without creating a run or starting Codec/training')
    return p

def dated_path(log_root,now=None):
    now=(now or datetime.datetime.now(JST)).astimezone(JST)
    return Path(log_root).expanduser().resolve()/now.strftime('%Y%m%d')/'MyNet_train'/now.strftime('%H%M%S')

def reserve(log_root):
    while True:
        root=dated_path(log_root)
        try:root.mkdir(parents=True,exist_ok=False);return root
        except FileExistsError:time.sleep(.05) # next actual second, no invented timestamp/suffix

def explicit_destinations(p,argv):
    options=p._option_string_actions
    return {options[t.split('=',1)[0]].dest for t in argv if t.startswith('--') and t.split('=',1)[0] in options}

def encode(p,settings):
    result=[];actions={a.dest:a for a in p._actions}
    for k,v in settings.items():
        if k in EXTRA or v is None or k=='help':continue
        a=actions.get(k)
        if a is None:raise ValueError('Unknown saved setting: '+k)
        option=next(x for x in a.option_strings if x.startswith('--'))
        if isinstance(a,argparse._StoreTrueAction):
            if v:result.append(option)
        elif isinstance(a,argparse._AppendAction):
            for x in v:result.extend([option,str(x)])
        else:result.extend([option,str(v)])
    return result

def resolve(p,a,argv):
    explicit=explicit_destinations(p,argv);settings=vars(a).copy()
    existing=a.resume or a.mode in ('evaluate','infer','plot','plot-csv')
    if existing:
        if a.run_root is None:p.error('Resume/evaluation/inference/plot requires --run-root of the same run')
        root=a.run_root.expanduser().resolve()
        if not (root/'submission.json').is_file():p.error('This is not a submission-revision run; use its saved Report43/44 runtime, never bypass source guards')
        old=json.loads((root/'submission.json').read_text());config=json.loads((root/'config.json').read_text())
        if 'diagnostic' not in explicit:settings['diagnostic']=old['diagnostic']
        allowed=set(TRANSIENT)|EXTRA
        if a.mode in ('evaluate','infer','plot','plot-csv'):allowed|={'series','input_ply','voxel_size','peak'}
        for k in explicit-allowed:
            if k in config and settings[k]!=config[k]:p.error('Saved configuration is immutable on resume: '+k)
        for k,v in config.items():
            if k not in allowed or k not in explicit:settings[k]=v
        settings['curves']=a.curves if 'curves' in explicit else old['planned_curves']
        settings['budget']=a.budget if 'budget' in explicit else old['budget_cap']
        if 'reuse_run' not in explicit:settings['reuse_run']=old.get('reuse_runs',[])
    else:
        root=a.run_root.expanduser().resolve() if a.run_root is not None else dated_path(a.log_root)
        if a.run_root is not None and root.exists():p.error('New training requires a NEW run directory; use --resume for an existing run')
    if a.checkpoint is not None and a.mode in ('evaluate','infer'):
        if a.checkpoint.expanduser().resolve().parent!=root:p.error('--checkpoint must belong to --run-root; select its own saved runtime for a foreign checkpoint')
    settings['run_root']=root
    if not (0<settings['curves']<=settings['horizon_curves']) or not (0<=settings['epsilon_floor']<=settings['epsilon']<1):p.error('Invalid horizon/count/exploration configuration')
    if not (0<settings['amount_sigma_scale']<100) or settings['temperature']<=0:p.error('Noise scale and temperature must be positive and finite')
    if not (0<settings['lr_floor']<=1) or not (0<settings['scorer_lr_scale']<100):p.error('Invalid LR schedule/scorer scale')
    if a.mode in ('train','initialize') and not settings['diagnostic']:
        if settings['observer_stage']!='full' or settings['learn']!='joint' or settings['objective']!='bd' or settings['credit']!='rb':
            p.error('Submission training uses the full 508,102-element joint BD/RB path; controls require --diagnostic')
        if settings['validation_every']<=0:p.error('Formal training requires greedy development validation; disabling it requires --diagnostic')
        if settings['cache_only_hybrid']:p.error('Cache-only hybrid is a diagnostic, never new physical qualification')
    return root,settings,existing

class Tee:
    def __init__(self,terminal,log):self.terminal=terminal;self.log=log
    def write(self,text):self.terminal.write(text);self.log.write(text);self.flush();return len(text)
    def flush(self):self.terminal.flush();self.log.flush()
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'

def replot(root,destination):
    from reports.report46_route12_final.formal_monitor import render
    records=json.loads((root/'history.json').read_text())
    validations=json.loads((root/'validation_history.json').read_text())
    if destination is not None:
        destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=False)
    else:destination=root
    render(destination,records,validations)
    return 0

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv);p=parser();a=p.parse_args(argv)
    root,settings,existing=resolve(p,a,argv)
    if a.mode=='plot-csv':p.error('Use --mode plot: history.json + validation_history.json preserve module/action details without inventing losses')
    if a.dry_run:
        print(json.dumps(dict(run_root=str(root),settings={k:str(v) if isinstance(v,Path) else v for k,v in settings.items() if k not in EXTRA},
            starts_training=False,parameters=dict(total=644062,maximum_trainable=508102)),indent=2,default=str));return 0
    if a.mode=='plot':return replot(root,a.output)
    if a.mode in ('evaluate','infer') and (a.output is None or Path(a.output).exists()):p.error('Evaluation/inference requires a NEW --output directory')
    if not existing:
        if a.run_root is None:root=reserve(a.log_root);settings['run_root']=root
        else:root.mkdir(parents=True,exist_ok=False)
    inner=encode(p,{k:v for k,v in settings.items() if k not in EXTRA})
    started=datetime.datetime.now(JST).isoformat();new=a.mode in ('train','initialize') and not a.resume
    with (root/'.submission.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This run already has an active submission process')
        log_path=(root/'console.log') if a.mode in ('train','initialize') else Path(a.output).resolve().with_suffix('.console.log')
        log_path.parent.mkdir(parents=True,exist_ok=True)
        with log_path.open('a' if a.resume else 'x',encoding='utf-8',buffering=1) as log:
            with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                print('ROUTE12_RUN_ROOT',root,flush=True);print('START_JST',started,flush=True)
                info=dict(schema='report46-submission-v1',started_JST=started,run_root=str(root),planned_curves=settings['curves'],
                    planned_training_steps=9*settings['horizon_curves'],horizon_curves=settings['horizon_curves'],budget_cap=settings['budget'],
                    reuse_runs=[str(x) for x in settings['reuse_run']],argv=inner,diagnostic=settings['diagnostic'],
                    parameters=dict(total=644062,maximum_trainable=508102,external_codec='excluded and frozen'),
                    selection='Greedy development mean D1/D2 both initial-nondegrading, J strictly improves; no Test selection',
                    loss_observations='One actual full-curve PG/total loss per Episode; no fabricated nine-point losses')
                if new:
                    with (root/'submission.json').open('x') as f:json.dump(info,f,indent=2)
                else:
                    with (root/'execution_history.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
                from reports.report46_route12_final.formal_runtime import install
                install()
                try:entry.main(inner)
                except BaseException:
                    traceback.print_exc();raise
                print('FINISHED_JST',datetime.datetime.now(JST).isoformat(),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
