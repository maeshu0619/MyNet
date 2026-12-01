"""Native physical stream structure and saved-CDF costs; no codec mutations."""
import hashlib
import json
from pathlib import Path

import numpy as np


def unpack(raw):
    if len(raw)<4:raise ValueError('Missing Native block count')
    count=int(np.frombuffer(raw[:4],dtype='<u4')[0]);header=4*(1+count)
    if header>len(raw):raise ValueError('Truncated Native block header')
    sizes=np.frombuffer(raw[4:header],dtype='<u4');blocks=[];start=header
    for size in sizes:blocks.append(raw[start:start+int(size)]);start+=int(size)
    if start!=len(raw):raise ValueError('Native block sizes do not close')
    return blocks,header*8


def breakdown(actual):
    blocks,outer=unpack(Path(actual['streams'][0]).read_bytes())
    cdf={}
    with np.load(actual['native_context'],allow_pickle=False)as z:
        for stage in json.loads(str(z['sopa_stages'])):
            level=int(stage['level']);cdf[level]=cdf.get(level,0.)+float(stage['integer_cdf_nll_bits'])
    levels=[]
    for level,raw in enumerate(blocks[:-1]):
        stages,header=unpack(raw);payload=sum(len(b)*8 for b in stages)
        levels.append(dict(level=level,X0_level=level+2,physical_bits=len(raw)*8,header_bits=header,
            arithmetic_stage_bits=[len(b)*8 for b in stages],arithmetic_bits=payload,
            integer_CDF_NLL=cdf[level],coding_residual_bits=payload-cdf[level],
            block_sha256=hashlib.sha256(raw).hexdigest()))
    seed=np.frombuffer(blocks[-1],dtype='<i2').reshape(-1,3)
    coordinates=seed[1:].astype(np.int64)+seed[0]
    canonical=np.unique(coordinates,axis=0)
    side=sum(Path(f).stat().st_size*8 for f in actual['streams'][1:])
    result=dict(physical_bits=sum(Path(f).stat().st_size*8 for f in actual['streams']),outer_header_bits=outer,
        side_bits=side,coarsest_bits=len(blocks[-1])*8,coarsest_points=len(coordinates),
        coarsest_set_sha256=hashlib.sha256(canonical.tobytes()).hexdigest(),
        coarsest_bytes_sha256=hashlib.sha256(blocks[-1]).hexdigest(),levels=levels,
        total_integer_CDF_NLL=sum(cdf.values()),total_arithmetic_bits=sum(x['arithmetic_bits']for x in levels),
        total_stage_header_bits=sum(x['header_bits']for x in levels))
    if result['physical_bits']!=outer+side+result['coarsest_bits']+sum(x['physical_bits']for x in levels):raise ValueError('Physical bit accounting mismatch')
    return result


def canonical(points):
    points=np.asarray(points)
    if not np.isfinite(points).all()or not np.array_equal(points,np.rint(points)):raise ValueError('Unit integer coordinates required')
    return np.unique(points.astype(np.int64),axis=0)


def coordinate_hash(points):return hashlib.sha256(canonical(points).tobytes()).hexdigest()
