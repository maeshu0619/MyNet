"""SRの局所CNNをhalo付きslabで実行し、全体top-kとNative座標順を保つ。"""
import types


def _finish(up,cm,key,logits,device):
    import torch
    import MinkowskiEngine as ME
    from data_utils.sparse_tensor import istopk
    # Native istopkはCPUでtop-kを計算する。座標managerは元の全体mapを使う。
    cls=ME.SparseTensor(features=logits.to(device),coordinate_map_key=key,coordinate_manager=cm,device=device)
    return cls,istopk


def _select(up,cm,key,logits,device,num_points):
    import torch
    import MinkowskiEngine as ME
    cls,istopk=_finish(up,cm,key,logits,device)
    selected=up.pruning(cls,istopk(cls,[num_points]))
    return ME.SparseTensor(features=torch.ones(len(selected),1),coordinate_map_key=selected.coordinate_map_key,
        coordinate_manager=selected.coordinate_manager,device=device)


def reference(up,x,num_points):
    import torch
    import MinkowskiEngine as ME
    out=up.upsampler(x);cm=out.coordinate_manager;key=out.coordinate_map_key
    cpu=ME.SparseTensor(features=out.F.cpu(),coordinates=out.C.cpu(),tensor_stride=out.tensor_stride,device='cpu')
    if not torch.equal(cpu.C,out.C.cpu()):raise RuntimeError('CPU classifierへ渡す座標順が不一致')
    logits=up.classifier(cpu).F
    return _select(up,cm,key,logits,out.device,num_points)


def tiled(up,x,num_points):
    import gc
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    if torch.is_grad_enabled():raise RuntimeError('固定Native SRの推論専用')
    net=up.upsampler
    out=net.relu(net.deconv(net.block0(x)))
    coords=out.C.cpu().clone();features=out.F.cpu().clone();stride=out.tensor_stride
    cm,key,device=out.coordinate_manager,out.coordinate_map_key,out.device
    del out;gc.collect();torch.cuda.empty_cache()
    xyz=coords[:,1:].numpy();axis=int(np.ptp(xyz,axis=0).argmax());values=xyz[:,axis]
    positions,counts=np.unique(values,return_counts=True);total=0;cuts=[int(positions[0])]
    for p,n in zip(positions,counts):
        if total>=getattr(up,'_route9_slab_limit',200000):cuts.append(int(p));total=0
        total+=int(n)
    cuts.append(int(positions[-1])+1);merged=torch.empty_like(features)
    for lo,hi in zip(cuts,cuts[1:]):
        # block1: Inception(最大半径2)×3＋最後の3x3 convで半径7。
        ids=np.flatnonzero((values>=lo-7)&(values<hi+7));core=(values[ids]>=lo)&(values[ids]<hi)
        local=ME.SparseTensor(features=features[ids].to(device),coordinates=coords[ids],tensor_stride=stride,device=device)
        processed=net.block1(local)
        if not torch.equal(processed.C.cpu(),coords[ids]):raise RuntimeError('slab内の座標順が不一致')
        merged[ids[core]]=processed.F[torch.from_numpy(core).to(device)].cpu()
        del local,processed
    # 大きな1x1 MLPはCPUで全体の順序を維持して実行する。FP32・重みは同じ。
    cpu=ME.SparseTensor(features=merged,coordinates=coords,tensor_stride=stride,device='cpu')
    if not torch.equal(cpu.C,coords):raise RuntimeError('全体classifierの座標対応不一致')
    logits=up.classifier(cpu).F
    return _select(up,cm,key,logits,device,num_points)


def install_and_verify(encoder):
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    up=encoder.coder.model_SR.upsampler
    stack,last=up.upsampler.block1
    if stack.__class__.__name__!='ResNetBlock' or len(stack.layers)!=3 or any(
        b.__class__.__name__!='InceptionResNet' for b in stack.layers):raise ValueError('SR haloの対応構造でない')
    if list(last.kernel_generator.kernel_size)!=[3,3,3]:raise ValueError('SR最後のkernelが3でない')
    up.classifier.to('cpu');original=up.upsample;captures=[]
    coords=torch.tensor([[0]+list(np.array(c)*2) for c in np.ndindex(4,4,4)],dtype=torch.int32)
    low=ME.SparseTensor(features=torch.ones(len(coords),1),coordinates=coords,device='cuda')
    hook=up.classifier.register_forward_hook(lambda m,i,o:captures.append((o.C.clone(),o.F.clone())))
    with torch.inference_mode():
        up.upsample=types.MethodType(reference,up)
        before=encoder.coder.upscale(low,None,[1024,256]).C.cpu().clone();expected=list(captures);captures.clear()
        up.upsample=types.MethodType(tiled,up)
        up._route9_slab_limit=256
        actual=encoder.coder.upscale(low,None,[1024,256]).C.cpu().clone()
        del up._route9_slab_limit
    hook.remove()
    detail=[dict(coords=bool(torch.equal(a,c)),max_logit_error=float((b-d).abs().max()),logits_bitexact=bool(torch.equal(b,d)))
        for (a,b),(c,d) in zip(expected,captures)]
    if not torch.equal(before,actual) or len(expected)!=len(captures) or not all(
        x['coords'] for x in detail) or not all(torch.isfinite(b).all() for _,b in captures):
        up.upsample=original;raise RuntimeError('slab SRの復号座標/対応が不一致: '+str(detail))
    # 内部丸め差と復号点群の一致は別に保存する。品質同値の許容幅には使わない。
    up._route9_tiling_verification=dict(output_coordinates_exact=True,classifier=detail,
        note='FP32 reduction order can differ; no PSNR tolerance or rounding is applied')
    return original
