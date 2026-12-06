"""Original GTやPolicyを使わず、保存streamだけから復号を照合する。"""
import json,time
from pathlib import Path
import numpy as np
from experiments.route8.recovery import ResumableWorker as Worker
from experiments.route8.adapter import physical_record
from utils.bdrate.io import read_vertices,save_json,sha256

def verify(root):
    root=Path(root);out=root/'decoder_verification';out.mkdir(exist_ok=True)
    if(out/'results.json').exists():return json.loads((out/'results.json').read_text())
    records=[];seen=set();worker=Worker(out/('native_worker_'+str(time.time_ns())))
    try:
        for p in sorted((root/'evaluations/test_core').glob('*/completed.json')):
            d=json.loads(p.read_text());dataset=d['entry']['dataset']
            if dataset in seen:continue
            seen.add(dataset);row=d['methods']['Route8_Network'][4];actual=row['actual']
            measured=worker.request('profile',out/dataset,main=actual['streams'][0],side=actual['streams'][1])
            same=np.array_equal(np.unique(read_vertices(measured['decoded_path'])[0],axis=0),np.unique(read_vertices(actual['decoded_path'])[0],axis=0))
            if not same:raise RuntimeError('独立Decoderの座標集合が不一致')
            records.append(dict(dataset=dataset,exact_coordinates=True,stream_sha256=[sha256(p) for p in actual['streams']],
                bits=row['bits'],decoder_seconds=measured['seconds'],GT_required=False,policy_required=False))
            # 既存の73-byte sideに任意の物理原点を格納し、Native復号でも確認する。
            translated=physical_record(actual,dict(origin=[10.25,-3.5,1.75]),out/(dataset+'_origin'))
            m=worker.request('profile',out/(dataset+'_origin_decode'),main=translated['streams'][0],side=translated['streams'][1])
            exact=np.array_equal(np.unique(read_vertices(m['decoded_path'])[0],axis=0),np.unique(read_vertices(translated['decoded_path'])[0],axis=0))
            if not exact:raise RuntimeError('物理原点sideのNative逆変換が不一致')
            records[-1].update(translated_origin_exact=True,translated_bits=translated['bits'])
    finally:worker.close()
    save_json(out/'results.json',records);return records
