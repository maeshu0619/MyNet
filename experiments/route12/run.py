"""Route12 single-stage Merge/Restore research and Actual learning."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile
import time

import torch
import numpy as np
from experiments.route9.log_paths import JST
from experiments.route9.run import atomic_json
from experiments.route9_online.run import lock
from experiments.route10.learning import task
from .learning import Learner
from experiments.route10.preview import Preview
from .evaluation import evaluate
from experiments.route10.monitor import log, save_csv, episodes, plot, repair_log
from experiments.route10.unified_replay import REFERENCE
from utils.bdrate.io import sha256
from .data import Corpus

INITIAL=REFERENCE/"frozen_candidate/route10_000016.pth"


def main(argv=None):
    import sys
    options=list(sys.argv[1:] if argv is None else argv)
    if '--full-bd-policy' in options:
        from .full_run import main as full_main
        return full_main([v for v in options if v!='--full-bd-policy'])
    if '--bd-curve-policy' in options:
        from .bd_run import main as bd_main
        return bd_main([v for v in options if v!='--bd-curve-policy'])
    if '--staged-joint-policy' in options:
        from .joint_entry import main as joint_main
        return joint_main([v for v in options if v!='--staged-joint-policy'])
    if '--broad-rd-policy' in options:
        from .shared_run import main as shared_main
        defaults=['--update-design','counterfactual','--cf-adapter','--cf-isolated-heads',
            '--cf-basis','trunk','--cf-width-support','--learn','second','--cf-learn','actor',
            '--second-lr','.01','--schedule-profile','half','--lock-first-exploration',
            '--exploration-mode','stage','--exploration','.85','--probe-every','1',
            '--observer-every','0','--cf-sampled-prefix','--cf-greedy-teacher']
        return shared_main(defaults+[v for v in options if v!='--broad-rd-policy'])
    if '--half-rd-policy' in options:
        from .shared_run import main as shared_main
        defaults=['--update-design','counterfactual','--cf-adapter','--cf-isolated-heads',
            '--cf-basis','trunk','--learn','second','--cf-learn','actor','--second-lr','.01',
            '--schedule-profile','half','--lock-first-exploration','--exploration-mode','stage',
            '--probe-every','1','--observer-every','0','--cf-greedy-prefix']
        return shared_main(defaults+[v for v in options if v!='--half-rd-policy'])
    if '--counterfactual-policy' in options:
        from .shared_run import main as shared_main
        return shared_main([v for v in options if v!='--counterfactual-policy']+['--update-design','counterfactual'])
    if '--shared-policy' in options:
        from .shared_run import main as shared_main
        return shared_main([v for v in options if v!='--shared-policy'])
    if '--integrated-reference' in options:
        from .integrated_reference import main as reference_main
        return reference_main([v for v in options if v!='--integrated-reference'])
    if '--integrated-plan' in options:
        from .integrated_run import main as integrated_main
        return integrated_main([v for v in options if v!='--integrated-plan'])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("train","evaluate","inspect","plot"),default="train")
    p.add_argument("--run-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--steps-per-episode",type=int,default=4)
    p.add_argument("--seed",type=int,default=247)
    p.add_argument("--budget",type=int,default=48)
    p.add_argument("--expanded",action="store_true")
    p.add_argument("--amounts",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--restore-radius",type=float,default=3.)
    p.add_argument("--min-width",type=float,default=1.75)
    p.add_argument("--max-updates",type=int,help="Stop early without changing planned run length")
    p.add_argument("--reuse-run",type=Path,action='append',default=[])
    p.add_argument("--group",choices=("train","calibration","internal","fixed","development"),default="train")
    p.add_argument("--series",nargs="+")
    p.add_argument("--train-widths",type=float,nargs="+",default=[2.25,3.])
    a=p.parse_args(argv)
    if not set(a.train_widths)<={1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.}:
        p.error("Unsupported quantization width")
    if not a.amounts or min(a.amounts)<1 or max(a.amounts)>64 or a.restore_radius<=0:
        p.error("Amounts must be 1..64; restore radius must be positive")
    if min(a.episodes,a.steps_per_episode,a.budget)<1:p.error("Positive limits are required")
    if a.mode=="evaluate" and not a.output:p.error("--output is required")
    if a.resume and not a.run_root:p.error("--resume requires --run-root")
    if a.run_root:
        root=a.run_root.resolve()
        root.mkdir(parents=True,exist_ok=True)
    else:
        parent=Path("/data/maejima/log")/datetime.now(JST).strftime("%Y%m%d/MyNetwork_train/SparsePCGC")
        parent.mkdir(parents=True,exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix=datetime.now(JST).strftime("%H%M%S_route12_"),dir=parent))
    with lock(root):
        cfg=dict(schema="route12-A-v1",seed=a.seed,steps=a.steps_per_episode,
                 widths=a.train_widths,expanded=a.expanded,amounts=a.amounts,restore_radius=a.restore_radius,min_width=a.min_width,lr=0.00005,exploration=.45,
                 schedule_steps=a.episodes*a.steps_per_episode,objective="hybrid",
                 rank_every=0,initial_sha256=sha256(INITIAL))
        config=root/"config.json"
        if config.exists():
            if not a.resume and a.mode=="train":p.error("Use a new run or --resume")
            cfg=json.loads(config.read_text())
        else:
            atomic_json(config,cfg)
        if cfg.get("schema")!="route12-A-v1" or sha256(INITIAL)!=cfg["initial_sha256"]:
            p.error("Route12 configuration or protected initial weights differ")
        agent=Learner(cfg["seed"],cfg["lr"])
        if a.resume or (root/"latest.pth").exists():
            agent.load_state_dict(torch.load(root/"latest.pth",map_location="cpu"))
        else:
            weights=torch.load(INITIAL,map_location="cpu")
            agent.actor.load_state_dict(weights["actor"],strict=True)
            agent.scorer.load_state_dict(weights["scorer"],strict=True)
            torch.save(agent.state_dict(),root/"initial.pth")
        print(f"Route12 logs={root} first_stage=False initial={cfg['initial_sha256']}",flush=True)
        if a.mode=='plot':
            repair_log(root,agent.history)
            save_csv(root/'training.csv',agent.history)
            save_csv(root/'episodes.csv',episodes(agent.history,cfg['steps']))
            plot(root,episode_averages=True)
            return
        if a.mode=='train':
            from .logging import publish
            publish(root)
        c=Corpus(root,a.budget,cfg["expanded"],reuse=a.reuse_run,inspection=a.mode=="inspect", amounts=cfg.get("amounts",[1,2,4]), restore_radius=cfg.get("restore_radius",3.))
        c.min_width=cfg.get("min_width",1.75)
        preview=Preview(root,reuse=a.reuse_run)
        try:
            if a.mode=="inspect":
                from experiments.route10.proposal import Decision
                from experiments.route9.array_ops import unique_rows
                from experiments.route9_rd_explore.run import get_grid

                names=a.series or list(c.groups[a.group])
                output=[]
                for name in names:
                    if name not in c.groups.get(a.group,{}):
                        p.error("Inspection series must belong to its split")
                    for q in c.records[name]["entry"]["voxels"]:
                        state=c.state(name,q,cfg["seed"])
                        space=state.actions()
                        before=get_grid(state.anchor)
                        for index in range(4):
                            decision=Decision(agent.actor,agent.rng,0.,1.,greedy=index<2)
                            value=space.propose(decision,allow_keep=False)
                            if value is None:continue
                            points,plan,x=value
                            if len(unique_rows(points))!=len(points):
                                raise ValueError("Duplicate edited voxels")
                            if len(points)!=len(before) or len(unique_rows(points//2))!=len(unique_rows(before//2)):
                                raise ValueError("The second-stage count contract changed")
                            output.append(dict(series=name,q=q,candidate=index,plan=plan,
                                before=[len(unique_rows(before//(2**l))) for l in range(8)],
                                after=[len(unique_rows(points//(2**l))) for l in range(8)],
                                probability=float(torch.stack(decision.logp).sum().exp())))
                atomic_json(root/"inspection.json",output)
                print(f"Inspected {len(output)} legal candidates",flush=True)
                return
            if a.mode=="evaluate":
                names=a.series or (c.formal[a.group] if a.group in c.formal else list(c.groups[a.group]))
                if not set(names)<=set(c.formal.get(a.group,c.groups.get(a.group,{}))):
                    p.error("Series do not belong to the requested split")
                evaluate(a.output,c,preview,agent.actor,agent.scorer,names,cfg["seed"])
                return
            repair_log(root,agent.history)
            for step in range(len(agent.history),min(a.episodes*cfg["steps"],a.max_updates or a.episodes*cfg["steps"])):
                start=time.perf_counter()
                name,q=task(c.groups["train"],step,cfg["seed"],cfg["widths"])
                state=c.state(name,q,cfg["seed"])
                used,hits=c.budget.used,c.hits
                value=agent.update(c,preview,state,cfg)
                row=dict(step=step+1,episode=step//cfg["steps"]+1,series=name,q=q,
                         seconds=time.perf_counter()-start,new_actual=c.budget.used-used,cache_hits=c.hits-hits,**value)
                agent.history.append(row)
                tmp=root/"latest.tmp"
                torch.save(agent.state_dict(),tmp)
                tmp.replace(root/"latest.pth")
                log(root,row)
                save_csv(root/"training.csv",agent.history)
                if (step+1)%cfg["steps"]==0:
                    torch.save(agent.state_dict(),root/f"episode_{(step+1)//cfg['steps']:04d}.pth")
                    save_csv(root/"episodes.csv",episodes(agent.history,cfg["steps"]))
                    plot(root,episode_averages=True)
        finally:
            preview.close()
            c.close()


if __name__=="__main__":
    main()
