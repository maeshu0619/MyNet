"""CUDA observer with the ORIGINAL CPU per-q sampling stream preserved."""
import types
import torch
from reports.report47_route12_scratch.broad_amount import FreshAmountObserver


class CPUNoise:
    def __getattr__(self,name):return getattr(torch,name)
    def rand_like(self,x,**kwargs):return torch.rand(x.shape,dtype=x.dtype,device='cpu',**kwargs).to(x.device)
    def randn_like(self,x,**kwargs):return torch.randn(x.shape,dtype=x.dtype,device='cpu',**kwargs).to(x.device)
    def rand(self,*args,**kwargs):
        device=kwargs.pop('device','cpu');return torch.rand(*args,device='cpu',**kwargs).to(device)
    def randint(self,*args,**kwargs):
        device=kwargs.pop('device','cpu');return torch.randint(*args,device='cpu',**kwargs).to(device)


def move_references(value,device):
    if torch.is_tensor(value):return value.to(device)
    if isinstance(value,dict):return {k:move_references(v,device)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(move_references(v,device)for v in value)
    return value


class CudaObserver(FreshAmountObserver):
    def __setattr__(self,name,value):
        if name=='refs':value=move_references(value,torch.device('cuda:0'))
        super().__setattr__(name,value)

    def __init__(self,network):
        super().__init__(network)
        original=self._amount_original
        # Only noise tensors are sampled on CPU, using FullObserver.amount's
        # existing scoped CPU generator. Scores/likelihood/gradients stay CUDA.
        namespace=dict(original.__globals__,torch=CPUNoise())
        self._amount_original=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
        self._amount_original.__kwdefaults__=original.__kwdefaults__
