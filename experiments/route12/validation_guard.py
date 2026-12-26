"""Evaluation must not advance training RNGs or mutate NN state."""
from functools import wraps
import random
import numpy as np
import torch


def preserve(function):
    @wraps(function)
    def wrapped(model,*args,**kwargs):
        py=random.getstate();npstate=np.random.get_state();cpu=torch.get_rng_state()
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        modes={m:m.training for m in model.modules()}
        before={k:v.detach().clone() for k,v in model.state_dict().items()}
        try:
            model.eval()
            result=function(model,*args,**kwargs)
            if any(not torch.equal(v,model.state_dict()[k]) for k,v in before.items()):
                raise RuntimeError('Validation modified Network parameters or buffers')
            return result
        finally:
            for m,training in modes.items():m.training=training
            random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
            if cuda is not None:torch.cuda.set_rng_state_all(cuda)
    return wrapped


def preserve_rng(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        py=random.getstate();npstate=np.random.get_state();cpu=torch.get_rng_state()
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        try:return function(*args,**kwargs)
        finally:
            random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
            if cuda is not None:torch.cuda.set_rng_state_all(cuda)
    return wrapped
