"""候補を確定した後にだけActualを測る、Actorと採点器の交差対照。"""
import argparse
import os
from pathlib import Path
import statistics
import time

import torch

from experiments.route9_actor.probe import measured
from experiments.route9_integrated.learning import key
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json,worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import lock,Budget
from experiments.route9.run import atomic_json
from .bank import context,reference,SOURCES
from .fit import load
from .model import candidate_order,data,legal_order,select


def arm_names(arms):
    return {
        "frozen":("legal0","frozen",None),
        "margin02":("legal0","frozen",0.02),
        "margin08":("legal0","frozen",0.08),
        **{f"{name}:{kind}":(actor,kind,name)
           for name in arms if name!="legal0" for kind in ("frozen","regression","rank","calibrated")
           for actor in (name,)},
        **{f"legal0:{name}:{kind}":("legal0",kind,name)
           for name in arms if name!="legal0" for kind in ("regression","rank","calibrated")},
    }


def comparison(row,arms,ref,view,state,base):
    c = context(view,ref)
    assert row["keys"]==[r.fingerprint for r in c["pool"]]
    specs = arm_names(arms)
    chosen = {}
    for name,(actor,mode,source) in specs.items():
        models,_ = arms[actor]
        risk = arms[source][1] if mode=="calibrated" else None
        scorer = arms[source][0]["regression" if mode=="regression" else "rank"] if mode!="frozen" else None
        chosen[name] = select(row,models.get("actor"),scorer,mode,risk,
                              margin=source if isinstance(source,float) else 0.04)
    tops = {name:candidate_order(row,m.get("actor")) for name,(m,_) in arms.items()}
    retained_tops = {name:legal_order(row,m.get("actor"),exclude_incumbent=False)[:2] for name,(m,_) in arms.items()}
    need = {i for v in (*tops.values(),*retained_tops.values()) for i in v}
    need.update(j for j in chosen.values() if j is not None)
    obs = dict(row["obs"])
    known = {key(view.anchor):base}
    for i in sorted(need-obs.keys()):
        rd,gain,axes = measured(view.env,state,base,known,c["pool"][i].plan)
        obs[i] = dict(
            gain=gain,axes=axes,
            delta=[a-b for a,b in zip(axes,row["old_axes"])] if axes is not None and row["old_axes"] is not None else None,
            bits=rd["bits"],d1=rd["d1_psnr"],d2=rd["d2_psnr"],
        )
    old = set(row["old_keys"])
    old_good = {i for i,v in obs.items() if row["keys"][i] in row["old_actor"] and v["gain"] is not None and v["gain"]>0}
    def reward(i):
        a = obs[i]["delta"]
        return -max(a) if a is not None else None
    usable = [reward(i) for i in obs if row["keys"][i] not in old and reward(i) is not None]
    oracle = max([0.0]+usable)
    candidates = {}
    for name, indices in tops.items():
        candidates[name] = dict(
            top=indices,challenger_keys=[row["keys"][i] for i in indices],
            novel=[row["keys"][i] not in old for i in indices],
            rewards=[reward(i) for i in indices],anchor=[obs[i]["gain"] for i in indices],
            retained=len(set(retained_tops[name])&old_good),old_good=len(old_good),
            slots=len(indices),
            shortlist_old=[row["keys"][i] for i in retained_tops[name]],
        )
    scoring = {}
    for name,j in chosen.items():
        reward_value = reward(j) if j is not None else 0.0
        scoring[name] = dict(index=j,reward=reward_value,oracle=oracle,
                             regret=oracle-reward_value if reward_value is not None else None,
                             axes=obs[j]["delta"] if j is not None else [0.0,0.0])
    p = data(row)[1]
    error_rows = [
        dict(index=i,old=row["keys"][i] in old,
             predicted=p[i].tolist(),actual=v["delta"],geometry=row["geometry"][i])
        for i,v in obs.items() if v["delta"] is not None and row["keys"][i]!=row["source"]
    ]
    return dict(group=row["group"],frame=row["frame"],voxel=row["voxel"],source=row["source"],
                candidates=candidates,scoring=scoring,labels=error_rows,
                catalog=row["legal_count"],actual_formations=len(obs))


def flatten(rows):
    def mean(a):
        return statistics.mean(a) if a else None
    actors,scorers = {},{}
    for name in rows[0]["candidates"]:
        cases = [r["candidates"][name] for r in rows]
        reward = [v for c in cases for v in c["rewards"] if v is not None]
        actors[name] = dict(n=sum(c["slots"] for c in cases),valid=len(reward),
                            positive=sum(x>0 for x in reward),mean=mean(reward),
                            best=max(reward,default=None),diversity=len({k for c in cases for k in c["challenger_keys"]}),
                            retained=sum(c["retained"] for c in cases),old_good=sum(c["old_good"] for c in cases))
    for name in rows[0]["scoring"]:
        cases = [r["scoring"][name] for r in rows]
        rewards = [v["reward"] for v in cases if v["reward"] is not None]
        scorers[name] = dict(wrong=sum(r<0 for r in rewards),correct=sum(r>0 for r in rewards),
                             accepted=sum(v["index"] is not None for v in cases),
                             regret=mean([v["regret"] for v in cases if v["regret"] is not None]),
                             mean=mean(rewards),unknown=sum(v["reward"] is None for v in cases))
    return dict(actor=actors,scorer=scorers)


def run(a):
    f = Foundation(a.run)
    ref = reference(a.run,f)
    worker = worker_for(a.run/f"native_{time.time_ns()}")
    budget = Budget(a.run/"probe_actual.json",a.actual_budget)
    envs = Environments(a.run,worker,budget,[*SOURCES,a.bank])
    arms={"legal0":({},[0,0])}
    for item in a.arm:
        name,p = item.split("=",1)
        m,risk,_ = load(Path(p))
        arms[name] = (m,risk)
    roster = {r["entry"]["id"]:r for r in f.groups["train"]}
    groups={}
    try:
        for group in ("fit","holdout"):
            reports=[]
            for p in sorted((a.bank/group).glob("*.pth")):
                row = torch.load(p,map_location="cpu")
                output = a.run/group/(p.stem+".json")
                if not output.exists():
                    output.parent.mkdir(exist_ok=True)
                    env = envs.get(roster[row["frame"]])
                    view,base,_ = env.training_view(f,row["voxel"])
                    _,_,_,state = env.prepared
                    answer = comparison(row,arms,ref,view,state,base)
                    atomic_json(output,answer)
                    print(group,row["frame"],budget.used,flush=True)
                reports.append(read_json(output))
            groups[group]=flatten(reports)
        atomic_json(a.run/"summary.json",dict(groups,actual=budget.used))
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--arm",action="append",default=[])
    p.add_argument("--actual-budget",type=int,default=75)
    a = p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB","6144")
    with lock(a.run),torch.no_grad():
        run(a)


if __name__ == "__main__":
    main()
