"""Old Route10 timing control; only this independent output directory is written."""
import argparse
from pathlib import Path
import time
import torch
from experiments.route10.data import Corpus
from experiments.route10.preview import Preview
from experiments.route10.learning import Learner
from experiments.route12.integrated_reference import ORIGINAL
from experiments.route9.run import atomic_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    a=p.parse_args(argv);r=a.run_root.resolve();r.mkdir(parents=True,exist_ok=False)
    corpus=Corpus(r,16,True);preview=Preview(r)
    results=[]
    try:
        for repeat in range(2):
            learner=Learner(247,5e-5)
            w=torch.load(ORIGINAL,map_location='cpu')
            learner.actor.load_state_dict(w['actor']);learner.scorer.load_state_dict(w['scorer'])
            for step,(name,q) in enumerate((('loot',3.),('david',1.75),('loot',1.75),('david',3.))):
                start=time.perf_counter();used=corpus.budget.used;hits=corpus.hits
                state=corpus.state(name,q,247)
                metrics=learner.update(corpus,preview,state,dict(schedule_steps=4,exploration=.45,rank_every=0,objective='hybrid'))
                learner.history.append(metrics)
                row=dict(repeat=repeat,step=step+1,series=name,q=q,seconds=time.perf_counter()-start,
                         new_actual=corpus.budget.used-used,cache_hits=corpus.hits-hits,**metrics)
                results.append(row);atomic_json(r/'timing.json',results)
                print(repeat,name,q,row['seconds'],row['new_actual'],flush=True)
    finally:preview.close();corpus.close()


if __name__=='__main__':main()
