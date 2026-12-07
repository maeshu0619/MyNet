"""SOPAのEncoder/Decoderが共有するCNNを一度だけ計算する。"""


def pyramid(basic,x):
    """Nativeのpooling階層と、行順を含む最粗headerをそのまま構築する。"""
    import torch
    import MinkowskiEngine as ME
    levels=[];cur=x
    while len(cur)>basic.min_num:
        levels.append(cur);low=basic.model.downsampler(cur)
        cur=ME.SparseTensor(features=torch.ones((len(low),1)).float(),
            coordinates=torch.div(low.C,2,rounding_mode='floor'),device=low.device)
    return levels,basic.num2bits(cur.C[:,1:].cpu().numpy().astype('int16'))


def encode_decode(basic,x,context_path=None,structure=None):
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    from data_utils.sparse_tensor import sort_sparse_tensor,isin
    # 関数をNative decoderと同じmoduleから取り、CDFやbyte packingを変更しない。
    import importlib
    native=importlib.import_module(basic.model.upsampler.__class__.__module__)
    BAC=native.BinaryArithmeticCoding;up=basic.model.upsampler
    if up.stage!=8 or basic.model.enc_type!='pooling':raise ValueError('Native pooling・8-stage専用')
    levels,header=pyramid(basic,x) if structure is None else structure
    coords=torch.from_numpy(basic.bit2num(header).astype('int32'))
    coords,feats=ME.utils.sparse_collate([coords],[torch.ones(len(coords),1).float()])
    decoded=ME.SparseTensor(features=feats,coordinates=coords,tensor_stride=1,device=basic.device)
    coarse_to_fine=[header];decoded_symbols=0;context_coords=[];context_prob=[]
    for gt in reversed(levels):
        low=ME.SparseTensor(features=decoded.F,coordinates=decoded.C*2,tensor_stride=2,device=decoded.device)
        slices=up.split(up.block_in(low));out=None;streams=[]
        for block,slice_ in zip(up.block_list,slices):
            # Native encode.forwardとdecode.basic_decode_moduleの同じCNN・pruning規則。
            out,cls=up.basic_module(block,up.classifier,slice_,out,gt)
            cls=sort_sparse_tensor(cls);prob=torch.sigmoid(cls.F).detach().cpu()
            occupancy=isin(cls.C,gt.C).short().cpu();coder=BAC();stream=coder.encode(prob,occupancy)
            recovered=coder.decode(prob,stream)
            if not torch.equal(occupancy,recovered):raise RuntimeError('SOPA実byte列の算術復号が不一致')
            decoded_symbols+=len(occupancy);streams.append(stream)
            if context_path is not None and gt is levels[0]:
                context_coords.append(cls.C[:,1:].cpu().numpy());context_prob.append(prob.reshape(-1).numpy())
        decoded=ME.SparseTensor(features=torch.ones((len(out),1)).float(),coordinate_map_key=out.coordinate_map_key,
            coordinate_manager=out.coordinate_manager,device=out.device)
        if not isin(decoded.C,gt.C).all() or len(decoded)!=len(gt):raise RuntimeError('SOPA占有復元が不一致')
        coarse_to_fine.append(up.pack_bitstream(streams))
    if context_path is not None:
        np.savez(context_path,coords=np.concatenate(context_coords) if context_coords else np.empty((0,3),np.int32),
            probability=np.concatenate(context_prob) if context_prob else np.empty(0,np.float32))
    return list(reversed(coarse_to_fine)),decoded,dict(CNN_passes_shared=True,arithmetic_decoded_symbols=decoded_symbols)
