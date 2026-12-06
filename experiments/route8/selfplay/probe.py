"""少数のActual軌跡で入口と勾配を確認する。教師ラベルは読まない。"""
import argparse,json
from pathlib import Path
from experiments.route8.selfplay.environment import Environment
from experiments.route8.selfplay.learning import Learner,rollout
from utils.bdrate.io import save_json

OLD=Path('/data/maejima/log/independent_experiments/route8_20261205_0700')
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['prefix','critic'],default='prefix');a=p.parse_args()
    record=json.loads((OLD/'registry.json').read_text())[0];env=Environment(a.root/'observations',record)
    learner=Learner(OLD/'best_policy.pth',a.mode)
    try:
        rolls=[rollout(learner.model,env,2.,max_actions=3) for _ in range(2)]
        stats=learner.update(rolls);save_json(a.root/'probe.json',dict(stats=stats,rollouts=[r for _,r in rolls]))
        learner.save(a.root/'probe.pth',dict(max_actions=3));print(stats,flush=True)
    finally:env.close()

if __name__=='__main__':main()
