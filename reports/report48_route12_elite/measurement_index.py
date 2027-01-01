"""Read-only link from emitted proposal identity to its saved physical RD row."""
import hashlib,json
from pathlib import Path
import numpy as np
from experiments.route9.array_ops import unique_rows
from experiments.route9_count_joint.collect import signature


def read(p):return json.loads(p.read_text())


def build(root,series,quality):
    entry=read(root/'split.json')['train'][series]['entry'];contract=read(root/'runtime_guard.json')['native_contract']
    roots=[root];visited=set();index={};ambiguous=set();inputs={}
    while roots:
        folder=roots.pop(0).resolve()
        if folder in visited:continue
        visited.add(folder)
        submission=folder/'submission.json'
        if submission.exists():roots.extend(Path(x)for x in read(submission).get('reuse_runs',[]))
        base=folder/'actual_cache'/contract/entry['source_sha256']
        for path in base.glob('*/*/*/row.json'):
            row=read(path)
            if 'd1_psnr'not in row or row.get('quality_contract')!=quality:continue
            if row['native_contract']!=contract:raise ValueError('Physical contract mismatch')
            s=signature(row);coords=unique_rows(np.load(row['actual']['low'])[:,1:].astype(np.int64))
            identity=hashlib.sha256(coords.tobytes()+np.asarray(s['counts'],np.int64).tobytes()+np.asarray(s['origin'],np.int64).tobytes()).hexdigest()
            key=(float(row['voxel_size']),identity)
            value=dict(path=str(path),row=row,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if key in index:
                a,b=index[key]['row'],row
                if any(a[k]!=b[k]for k in ('bits','d1_psnr','d2_psnr')):ambiguous.add(key)
            else:index[key]=value
    for key in ambiguous:index.pop(key,None)
    return index,dict(native_contract=contract,quality_contract=quality,roots_checked=list(map(str,visited)),
        ambiguous=[dict(q=q,identity=i)for q,i in sorted(ambiguous)])
