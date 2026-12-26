"""Four-way saved-Actual comparison, with full nine-point curves."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from experiments.route9.array_ops import unique_rows
from experiments.route10.unified_replay import grid, REFERENCE
from experiments.route8.rd import curves
from experiments.route9_count_joint.collect import signature
from experiments.route9.run import atomic_json
from .data import SOURCE


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args(argv)
    summary,rows={},[]
    for name in ('loot','david'):
        raw={k:[] for k in ('unedited','stage1','stage2','both')}
        for q in (1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.):
            base=json.loads((SOURCE/'baselines'/name/str(q)/'baseline.json').read_text())
            sources=dict(unedited=base['native'],stage1=base['anchor'],
                         stage2=json.loads((a.root/'A1_results/points'/name/str(q)/'network/result.json').read_text())['row'],
                         both=json.loads((REFERENCE/'final_allseries/points'/name/str(q)/'network/result.json').read_text())['row'])
            original=grid(sources['unedited'])
            for method,row in sources.items():
                signature(row)  # validates both physical streams and side counts
                if any(row[k]!=sources['unedited'][k] for k in ('native_contract','quality_contract')):
                    raise ValueError('Incomparable codec/metric contracts')
                edited=grid(row)
                item=dict(series=name,q=q,method=method,bits=row['bits'],d1=row['d1_psnr'],d2=row['d2_psnr'],
                          n0=row['n0'],n1=row['n1'],
                          added=int(np.count_nonzero(RowIndex(original).find(edited)<0)),
                          removed=int(np.count_nonzero(RowIndex(edited).find(original)<0)))
                item.update({f'X{level}':len(unique_rows(edited//2**level)) for level in range(8)})
                rows.append(item);raw[method].append(row)
        summary[name]={k:curves(raw['unedited'],v) for k,v in raw.items()}
    atomic_json(a.root/'four_conditions.json',summary)
    with (a.root/'four_conditions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name,value in summary.items():
        for method,result in value.items():
            print(name,method,[(m,result[m]['akima'].get('bd_rate_percent')) for m in ('d1','d2')])


if __name__=='__main__':main()
