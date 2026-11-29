"""Pre-registered finite-pool matched-RD encoder selector; no new measurements.

Uses the encoder's Original GT curve and the SAME already measured candidates
as the target-constrained encoder. This is multiple-Actual encoder search, not
a single Network inference, and not a global optimum over voxel edits.
"""
import argparse
import json
from pathlib import Path
import sys
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,sha256
from experiments.route4_frozen_rd.stages import curve_results
from experiments.route4_frozen_rd.runner import VOXELS


def cost(row,anchor):
    values=[]
    for metric in ('d1','d2'):
        ordered=sorted(anchor,key=lambda r:r[metric+'_psnr'])
        q=np.array([r[metric+'_psnr'] for r in ordered]);bits=np.array([r['bits'] for r in ordered])
        if np.any(np.diff(q)<=0) or np.any(np.diff(bits)<=0):raise ValueError('Nonmonotonic GT curve; no silent repair')
        query=row[metric+'_psnr']
        if not q[0]<=query<=q[-1]:return float('inf')
        values.append(math.log10(row['bits'])-float(PchipInterpolator(q,np.log10(bits))(query)))
    return float(np.mean(values))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    folder=args.root/'rd_pool_oracle';folder.mkdir()
    registered=json.loads((args.root/'rd_oracle_preregistration.json').read_text())
    frozen=json.loads((args.root/'frozen_experiment_sources.json').read_text())
    if frozen.get(str(Path(__file__).resolve()))!=sha256(__file__):raise RuntimeError('RD selector source was not frozen before Test')
    if (args.root/'rd_oracle_preregistration.json').stat().st_mtime_ns>=(args.root/'test_selection_sha.json').stat().st_mtime_ns:
        raise RuntimeError('Oracle definition was not registered before Test')
    outcomes=json.loads((args.root/'test_outcomes.json').read_text());result=[];choices=[]
    for gt in sorted({r['gt'] for r in outcomes}):
        anchor=next(r for r in outcomes if r['gt']==gt and r['method']=='A_steps')['baseline']
        base=[];mine=[]
        for nominal in VOXELS:
            case=json.loads((args.root/('encoder_choice_'+Path(gt).stem+'_'+str(nominal)+'.json')).read_text())
            selected=[]
            for field in ('baseline_measurements','mine_measurements'):
                candidates=[json.loads(Path(path).read_text()) for path in dict.fromkeys(case[field])]
                feasible=[r for r in candidates if math.isfinite(cost(r,anchor))]
                if not feasible:raise RuntimeError('No finite matched-quality candidate; cannot fabricate a result')
                row=min(feasible,key=lambda r:(cost(r,anchor),r['bits']))
                selected.append(row)
            base.append(selected[0]);mine.append(selected[1])
            choices.append(dict(gt=gt,nominal_voxel=nominal,baseline=selected[0]['file'],mine=selected[1]['file'],
                baseline_log_RD_cost=cost(selected[0],anchor),mine_log_RD_cost=cost(selected[1],anchor),
                baseline_candidate_count=len(set(case['baseline_measurements'])),mine_candidate_count=len(set(case['mine_measurements'])),
                no_extrapolation=True))
        result.append(dict(gt=gt,method='encoder_matched_RD_search',baseline=base,mine=mine,
            fair=curve_results(base,mine),conventional=curve_results(anchor,mine),
            role='Implemented encoder-side finite Actual candidate search; no new Network learning',
            preregistration=registered,
            warning='Pointwise mean D1/D2 log-rate cost is not an exhaustive global BD optimization'))
    save_json(folder/'choices.json',choices);save_json(folder/'outcomes.json',result)
    print(json.dumps([dict(gt=r['gt'],fair=r['fair']) for r in result],indent=2))


if __name__=='__main__':main()
