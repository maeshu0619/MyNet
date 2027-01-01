"""Cold/warm exact SR memoization check against saved, measured BLAS=1 outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .cached_sr_worker import CachedSRWorker
from .codec_threads_benchmark import arrays_equal,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();ref=json.loads((a.reference/'results.json').read_text());a.output.mkdir(parents=True,exist_ok=False)
    out=dict(reference=str(a.reference),adapter_sha256=digest(Path(__file__).with_name('cached_sr_worker.py')),rows=[])
    worker=CachedSRWorker(a.output/'worker')
    try:
        if worker.contract!=ref['contracts']['8']:raise ValueError('Underlying Codec computation contract changed')
        out['native_contract']=worker.contract
        for index,q in [(0,1.),(1,1.75)]:
            reference=json.loads((a.reference/('case%d_threads8'%index)/'result.json').read_text())
            for mode in ['cold','warm']:
                tick=time.perf_counter();value=worker.request('encode',a.output/('q%s_%s'%(q,mode)),source=ref['inputs'][str(q)]['source'],voxel=q);wall=time.perf_counter()-tick
                checks=dict(bits=value['bits']==reference['bits'],streams=[digest(f) for f in value['streams']]==[digest(f) for f in reference['streams']],decoded=digest(value['decoded_path'])==digest(reference['decoded_path']),X2=np.array_equal(np.load(value['low']),np.load(reference['low'])),SR_logits=arrays_equal(value['logits'],reference['logits']),SOPA_context=arrays_equal(value['native_context'],reference['native_context']))
                row=dict(q=q,mode=mode,wall_seconds=wall,checks=checks,all_exact=all(checks.values()),sr_cache_hit=value['sr_exact_cache_hit'],sr_forward_calls=value['sr_forward_calls'],timing=value['timing'])
                out['rows'].append(row);(a.output/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:row[k] for k in ['q','mode','wall_seconds','all_exact','sr_cache_hit']}),flush=True)
    finally:worker.close()


if __name__=='__main__':main()
