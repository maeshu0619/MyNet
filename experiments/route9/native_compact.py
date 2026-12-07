"""Nativeの演算は変えず、終了したSparse座標managerをSR前に解放する。"""
import gc
import hashlib
from pathlib import Path
import struct
import time
import numpy as np


def independent_decode(encoder,streams,sr_device):
    import torch
    import MinkowskiEngine as ME
    main,side=streams;raw=Path(side).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt);fields=struct.unpack(fmt,raw[:size])
    if fields[:3]!=(b'MYSP0001',0,2):raise ValueError('AE0/SR2専用')
    h=dict(voxel=fields[3],origin=fields[4:7],counts=np.frombuffer(raw[size:size+16],dtype='<u8').tolist())
    basic=encoder.coder.basic_coder
    low=basic.decode(basic.unpack_bitstream(str(main)))
    coords=low.C.cpu().clone();features=low.F.cpu().clone();stride=low.tensor_stride;del low
    x=ME.SparseTensor(features=features.to(sr_device),coordinates=coords,tensor_stride=stride,device=sr_device)
    out=encoder.coder.upscale(x,None,h['counts'])
    return (out.C[:,1:].cpu().numpy()+np.asarray(h['origin']))*h['voxel']


def encode(encoder,source,folder,voxel,profile=True,sr_device=None,fused=False,sopa_cache=None):
    import torch
    import MinkowskiEngine as ME
    from utils.bdrate.io import write_geometry,sha256
    from utils.bdrate.learned_worker import _same_sparse_coordinates
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    basic=encoder.coder.basic_coder;device=str(encoder.coder.device);sr_device=sr_device or device;timing={}
    def clock():
        if device.startswith('cuda') or sr_device.startswith('cuda'):torch.cuda.synchronize()
        return time.perf_counter()
    t=clock();x=basic.load_data(str(source),voxel_size=1.,posQuantscale=1)
    ref=getattr(basic,'ref_point',None);origin=np.zeros(3) if ref is None else ref[1:].cpu().numpy().astype(float)
    low,ae,counts=encoder.coder.downscale(x,scale_AE=0,scale_SR=2)
    if ae is not None or len(counts)!=2:raise RuntimeError('AE0/SR2専用')
    expected=low.C.cpu().clone();del x
    timing['load_downscale']=clock()-t;t=clock()
    main=folder/'occupancy.bin';fusion={};cached=None
    # Decoderの入力を完全に特定する。X2集合に加え、最粗headerの行順も保持する。
    # Countによってpooling直後の並びだけ変わっても、Decoderに渡すheaderが違えば再利用しない。
    from .fused_sopa import pyramid
    structure=pyramid(basic,low) if fused else None
    order=np.lexsort(expected.numpy().T[::-1]);header=b'' if structure is None else structure[1]
    key=hashlib.sha256(expected.numpy()[order].tobytes()+low.F.cpu().numpy()[order].tobytes()+
        str(low.tensor_stride).encode()+header).hexdigest()
    if sopa_cache is not None:cached=sopa_cache.get(key)
    if cached is not None:
        main.write_bytes(cached['stream']);(folder/'native_context.npz').write_bytes(cached['context'])
        coordinates=cached['coordinates'].clone();features=cached['features'].clone();stride=cached['stride']
        fusion=dict(cached['fusion']);sopa_cache.move_to_end(key)
    elif fused:
        from .fused_sopa import encode_decode
        streams,decoded,fusion=encode_decode(basic,low,folder/'native_context.npz',structure);basic.pack_bitstream(streams,str(main))
    else:basic.pack_bitstream(basic.encode(low),str(main))
    del low,structure
    timing['SOPA_encode']=clock()-t;t=clock()
    if cached is None:
        if not fused:decoded=basic.decode(basic.unpack_bitstream(str(main)))
        if not _same_sparse_coordinates(decoded.C,expected):raise RuntimeError('Native lossless X2 roundtrip不一致')
        coordinates=decoded.C.cpu().clone();features=decoded.F.cpu().clone();stride=decoded.tensor_stride
        del decoded
        if sopa_cache is not None and fused:
            sopa_cache[key]=dict(stream=main.read_bytes(),context=(folder/'native_context.npz').read_bytes(),
                coordinates=coordinates.clone(),features=features.clone(),stride=stride,fusion=fusion)
            while len(sopa_cache)>16:sopa_cache.popitem(last=False)
    gc.collect()
    if device.startswith('cuda') or sr_device.startswith('cuda'):torch.cuda.empty_cache()
    # Native decoderの座標順・特徴・strideを保ち、過去SOPAのkernel mapを持ち越さない。
    fresh=ME.SparseTensor(features=features.to(sr_device),coordinates=coordinates,tensor_stride=stride,device=sr_device)
    if not torch.equal(fresh.C.cpu(),coordinates) or not torch.equal(fresh.F.cpu(),features):
        raise RuntimeError('座標manager再構築で順序/特徴が変化')
    np.save(folder/'ordered_X2.npy',coordinates.numpy());timing['SOPA_decode_compact']=clock()-t;t=clock()
    captures=[]
    def capture(m,i,o):
        captures[:] = [dict(coordinates=o.C.cpu().numpy(),logits=o.F.cpu().numpy(),
            row_indices=o._batchwise_row_indices[0].cpu().numpy())]
    hook=encoder.coder.model_SR.upsampler.classifier.register_forward_hook(capture) if profile else None
    try:reconstructed=encoder.coder.upscale(fresh,None,counts)
    finally:
        if hook is not None:hook.remove()
    xyz=(reconstructed.C[:,1:].cpu().numpy()+origin)*float(voxel)
    timing['SR']=clock()-t;t=clock();write_geometry(folder/'decoded.ply',xyz)
    if profile:
        if not captures:raise RuntimeError('Native classifier観測なし')
        np.savez(folder/'final_logits.npz',**captures[-1])
    side=folder/'geometry.side.bin'
    with side.open('xb') as handle:
        handle.write(struct.pack('<8sBId3dIQ',b'MYSP0001',0,2,float(voxel),*origin,len(counts),0))
        handle.write(np.asarray(counts,dtype='<u8').tobytes())
    timing['save']=clock()-t
    return dict(streams=[str(main),str(side)],decoded_path=str(folder/'decoded.ply'),low=str(folder/'ordered_X2.npy'),
        **({'logits':str(folder/'final_logits.npz')} if profile else {}),
        bits=8*(main.stat().st_size+side.stat().st_size),sopa_main_bits=main.stat().st_size*8,
        wrapper_bits=side.stat().st_size*8,slne_side_bits=0,scale_ae=0,scale_sr=2,
        serialized_output_voxel_size=float(voxel),route=4,encode_count=1,decode_count=1,
        checkpoint_sha256=sha256(encoder.args.ckptdir) if hasattr(encoder,'args') and hasattr(encoder.args,'ckptdir') else None,
        timing=timing,coordinate_manager_compacted=True,sopa_fused=fused,sopa_exact_cache_hit=cached is not None,
        **({'native_context':str(folder/'native_context.npz')} if fused else {}),**fusion)
