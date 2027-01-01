"""Check CPU sampling-stream preservation with CUDA likelihood arithmetic."""
import json,types
import torch
from models.utils.training.joint_voxel_policy import sample_joint_amounts
from reports.report48_route12_elite.gpu_noise import CPUNoise

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    f=sample_joint_amounts
    cuda_f=types.FunctionType(f.__code__,dict(f.__globals__,torch=CPUNoise()),f.__name__,f.__defaults__,f.__closure__)
    records=[]
    for seed in (247,438,1001):
        def evaluate(device,fn):
            torch.manual_seed(seed)
            z=torch.linspace(-.1,.2,16,device=device,requires_grad=True)
            means={op:torch.tensor(.1,device=device,requires_grad=True)for op in ('Add','Prune','Adjust')}
            out=fn(z,means,torch.zeros(3,device=device),torch.linspace(0,.03,16,device=device),.03,1.,True,temperature_override=1.,fine_std_override=.04)
            (-sum(out['log_probs'].values())).backward()
            return out,torch.get_rng_state(),z.grad.cpu()
        a,ar,ag=evaluate('cpu',f);b,br,bg=evaluate('cuda:0',cuda_f)
        indices=all(int(a['indices'][op])==int(b['indices'][op])for op in a['indices'])
        samples=all(torch.equal(a['samples'][op],b['samples'][op].cpu())for op in a['samples'])
        logits=all(torch.allclose(a['log_probs'][op],b['log_probs'][op].cpu(),atol=1e-6,rtol=1e-6)for op in a['log_probs'])
        rng=torch.equal(ar,br);grad=torch.allclose(ag,bg,atol=1e-6,rtol=1e-6)
        assert indices and samples and logits and rng and grad,(seed,indices,samples,logits,rng,grad)
        records.append(dict(seed=seed,indices_equal=indices,samples_equal=samples,rng_equal=rng,likelihood_close=logits,gradient_close=grad))
    print(json.dumps(records,indent=2))

if __name__=='__main__':main()
