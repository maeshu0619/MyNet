"""Paired CPU-only Codec benchmark; no policy training or old cache rewriting."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from experiments.route9.fast_worker import FastWorker


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrays_equal(a,b):
    with np.load(a) as x, np.load(b) as y:
        return set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--blas-one',action='store_true',help='Candidate worker uses BLAS=1, sparse/Torch threads=8')
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    chosen={}
    for p in sorted(a.inputs.rglob('request.json')):
        x=json.loads(p.read_text());q=x.get('voxel')
        if x.get('command')=='encode' and q in (1.,1.75,4.) and q not in chosen:
            chosen[q]=x
        if len(chosen)==3:break
    if len(chosen)!=3:raise ValueError('Missing requested input widths')
    plan=[(q,'cold') for q in sorted(chosen)]+[(1.,'warm')]
    report=dict(inputs={str(q):dict(source=v['source'],sha256=digest(v['source'])) for q,v in chosen.items()},
                plan=plan,backend='CPU only',pairs=[],purpose='Threads change only; no model/training change. No cross-contract cache reuse.')
    (a.output/'plan.json').write_text(json.dumps(report,indent=2))
    workers={}
    try:
        for n in (2,8):
            if n==8 and a.blas_one:
                from .blas_worker import BlasWorker
                workers[n]=BlasWorker(a.output/('worker'+str(n)),threads=n)
            else:
                workers[n]=FastWorker(a.output/('worker'+str(n)),backend='cpu',threads=n)
        report['candidate_blas_one']=a.blas_one
        report['contracts']={str(n):w.contract for n,w in workers.items()}
        for index,(q,mode) in enumerate(plan):
            values={};walls={}
            for n in ((2,8) if index%2==0 else (8,2)):
                tick=time.perf_counter()
                values[n]=workers[n].request('encode',a.output/('case%d_threads%d'%(index,n)),
                    source=chosen[q]['source'],voxel=q)
                walls[n]=time.perf_counter()-tick
            x,y=values[2],values[8]
            checks=dict(bits=x['bits']==y['bits'],
                physical_streams=[digest(p) for p in x['streams']]==[digest(p) for p in y['streams']],
                decoded_ply=digest(x['decoded_path'])==digest(y['decoded_path']),
                ordered_X2=np.array_equal(np.load(x['low']),np.load(y['low'])),
                SR_logits=arrays_equal(x['logits'],y['logits']),
                SOPA_context=arrays_equal(x['native_context'],y['native_context']))
            row=dict(q=q,mode=mode,wall=walls,timing={str(n):v['timing'] for n,v in values.items()},
                     checks=checks,all_exact=all(checks.values()),speedup=walls[2]/walls[8])
            report['pairs'].append(row)
            (a.output/'results.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(dict(q=q,mode=mode,wall=walls,exact=row['all_exact'],speedup=row['speedup'])),flush=True)
    finally:
        for w in workers.values():w.close()


if __name__=='__main__':main()
