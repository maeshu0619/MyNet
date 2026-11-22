"""Read-only checkpoint inference with Amount probability diagnostics.

The optional aggregate decision is an independently labelled diagnostic
alternative. It does not train, rewrite weights, or alter production policy.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--aggregate',action='store_true')
    opt=p.parse_args()
    request=json.loads(opt.request.read_text());folder=Path(request['folder'])
    import torch
    from models.utils.training import joint_voxel_policy as policy
    from utils.bdrate import inference_worker
    original=policy.sample_joint_amounts
    def observed(*a,**kw):
        result=original(*a,**kw)
        bins=a[3];records={}
        for op,logits in result['logits'].items():
            probabilities=logits.detach().softmax(0)
            greedy=int(result['indices'][op]);selected=greedy
            if opt.aggregate:
                if result['stochastic']:raise ValueError('Aggregate diagnostic is eval-only')
                selected=1+int(probabilities[1:].argmax()) if probabilities[1:].sum()>probabilities[0] else 0
                result['indices'][op]=torch.tensor(selected,device=logits.device)
                result['ratios'][op]=(bins[selected]*result['means'][op].exp()).clamp(max=float(a[4]))
            records[op]=dict(noop_probability=float(probabilities[0]),edit_probability=float(probabilities[1:].sum()),
                highest_positive_probability=float(probabilities[1:].max()),map_bin=greedy,selected_bin=selected,
                positive_bins=bins[1:].detach().cpu().tolist(),fine_mean=float(result['means'][op].detach()),
                selected_ratio=float(result['ratios'][op].detach()))
        with (folder/'amount_probabilities.jsonl').open('a') as f:
            f.write(json.dumps(dict(aggregate_diagnostic=opt.aggregate,operations=records))+'\n')
        return result
    policy.sample_joint_amounts=observed
    sys.argv=['inference_worker.py',str(opt.request)]
    inference_worker.main()


if __name__=='__main__':main()
