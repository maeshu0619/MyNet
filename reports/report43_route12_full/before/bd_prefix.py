"""Exact pre-fusion cache utility; not enabled in the live observer until causal tests pass."""
import hashlib
from collections import OrderedDict
import torch
class _PrefixReady(Exception):
 def __init__(self,value):self.value=value
class FusionPrefix:
 def __init__(self,encoder,capacity=4):self.encoder=encoder;self.capacity=capacity;self.cache=OrderedDict()
 def __call__(self,pts,feat=None,suffix=None):
  prefix=[(n,p) for n,p in self.encoder.named_parameters() if not n.startswith('fuse_mlp.')]
  if self.encoder.training or any(p.requires_grad for n,p in prefix):raise ValueError('Prefix must be frozen and eval')
  versions=tuple((n,p.data_ptr(),p._version) for n,p in prefix)+tuple((n,b.data_ptr(),b._version) for n,b in self.encoder.named_buffers() if not n.startswith('fuse_mlp.'))
  h=hashlib.sha256()
  for x in (pts,feat):
   if x is not None:h.update(str((tuple(x.shape),x.dtype)).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
   else:h.update(b'None')
  key=(h.hexdigest(),versions)
  if key not in self.cache:
   def capture(mod,inputs):raise _PrefixReady(inputs[0].detach())
   hook=self.encoder.fuse_mlp.register_forward_pre_hook(capture)
   try:
    with torch.no_grad():self.encoder(pts,feat=feat)
   except _PrefixReady as ready:value=ready.value
   else:raise RuntimeError('Encoder did not visit fusion')
   finally:hook.remove()
   if value.shape[1]!=384:raise ValueError('Expected exact 384-channel pre-fusion representation')
   self.cache[key]=value.cpu()
   while len(self.cache)>self.capacity:self.cache.popitem(last=False)
  value=self.cache.pop(key);self.cache[key]=value
  # Honor the caller's grad mode. Only fusion suffix is recomputed.
  return (self.encoder.fuse_mlp if suffix is None else suffix)(value.to(pts.device))
