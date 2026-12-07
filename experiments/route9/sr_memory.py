"""固定SRの残差加算で、不要なcatと加算出力の巨大な同時保持を避ける。"""
import types


def forward(block,x):
    import torch
    if torch.is_grad_enabled():raise RuntimeError('固定Native SRの推論専用')
    # 両分岐の入力射影は、残差入力を書き換える前に必ず計算する。
    a=block.conv0_0(x);b=block.conv1_0(x)
    out0=block.conv0_1(block.relu(a));width=out0.F.shape[1]
    if x.F.shape[1]!=2*width or out0.coordinate_map_key!=x.coordinate_map_key:
        raise RuntimeError('Native Inception残差の構造不一致')
    x.F[:,:width].add_(out0.F);del a,out0
    out1=block.conv1_2(block.relu(block.conv1_1(block.relu(b))))
    if out1.coordinate_map_key!=x.coordinate_map_key:raise RuntimeError('残差の座標対応不一致')
    x.F[:,width:].add_(out1.F)
    return x


def install(model):
    changed=[]
    for module in model.modules():
        if module.__class__.__name__=='InceptionResNet':
            previous=module.forward;module.forward=types.MethodType(forward,module);changed.append((module,previous))
        elif module.__class__.__name__=='ResNetBlock':
            previous=module.forward;module.forward=types.MethodType(stack_forward,module);changed.append((module,previous))
    if not changed:raise ValueError('対応するNative SR残差blockがない')
    return changed


def stack_forward(stack,x):
    import torch
    if torch.is_grad_enabled():raise RuntimeError('固定Native SRの推論専用')
    # Native ResNetBlock自体の長いskipを保持する。子blockのin-place更新と混同しない。
    skip=x.F.detach().cpu().clone() if len(stack.layers)>1 else None
    out=x
    for layer in stack.layers:out=layer(out)
    if skip is not None:out.F.add_(skip.to(out.F.device))
    return out


def restore(changed):
    for module,previous in changed:module.forward=previous


def verify(encoder,device):
    import numpy as np
    import torch
    import MinkowskiEngine as ME
    coords=torch.tensor([[0]+list(c) for c in np.ndindex(4,4,4)],dtype=torch.int32)
    low=ME.SparseTensor(features=torch.ones(len(coords),1),coordinates=coords,device=device)
    captures=[]
    def observe(m,i,o):captures.append((o.C.cpu().clone(),o.F.cpu().clone()))
    hook=encoder.coder.model_SR.upsampler.classifier.register_forward_hook(observe)
    with torch.inference_mode():
        reference=encoder.coder.upscale(low,None,[1024,256]).C.cpu().clone();before=list(captures);captures.clear()
        changed=install(encoder.coder.model_SR)
        actual=encoder.coder.upscale(low,None,[1024,256]).C.cpu().clone()
    hook.remove()
    if not torch.equal(reference,actual) or len(before)!=len(captures) or not all(
        torch.equal(a,c) and torch.equal(b,d) for (a,b),(c,d) in zip(before,captures)):
        restore(changed);raise RuntimeError('SRメモリ最適化のNative座標・classifier特徴が不一致')
    return changed
