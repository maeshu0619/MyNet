"""One shared Editing Policy for cardinality/Keep and legal Add/Prune events."""
import math
import torch
from torch import nn

from .hierarchical_sparse_encoder import HierarchicalSparseEncoder
from ..utils.pointcloud.route5_actions import amount_choices,sample_legal_plan
from ..utils.pointcloud.hierarchical_occupancy import coordinate_lookup


class Route5VoxelEditor(nn.Module):
    phase=2
    supports_editing=True
    compression_condition=(1.,0,2)

    def __init__(self):
        super().__init__()
        self.encoder=HierarchicalSparseEncoder()  # Phase1 unchanged: 7,296 params.
        # No scalar output bias: it would cancel in every categorical softmax.
        self.policy=nn.Sequential(nn.Linear(5*32*2+16,32),nn.GELU(),nn.Linear(32,1,bias=False))
        nn.init.normal_(self.policy[-1].weight,std=.01)

    def distribution(self,encoded,menu,amount_mode='fractional'):
        device=encoded.level_features[0].device
        global_features=encoded.global_features[0].flatten()
        counts=amount_choices(menu.maximum_charge,amount_mode)
        desc=global_features.new_zeros((len(counts),16));desc[:,0]=1
        desc[:,15]=menu.maximum_charge/max(int(encoded.hierarchy.counts[0,0]),1)
        def amount_feature(values):
            values=torch.as_tensor(values,device=device,dtype=global_features.dtype)
            if amount_mode=='multiscale':return torch.log1p(values)/math.log1p(max(menu.maximum_charge,1))
            return values/max(menu.maximum_charge,1)
        desc[:,13]=amount_feature(counts)if amount_mode=='multiscale'else torch.tensor(counts,device=device)/max(menu.maximum_charge,1)
        desc[:,14]=desc[:,13]==0
        local=global_features.new_zeros((len(counts),160))
        budget_logits=self.policy(torch.cat((local,global_features.expand(len(counts),-1),desc),1)).flatten()
        h=encoded.hierarchy;anchors=torch.tensor(menu.anchors,device=device)
        index=anchors;parts=[]
        for l in range(5):
            v=encoded.level_features[l][index]
            if l==0:
                # The unit embedding for a bundle includes its complete children.
                for level in (1,2):
                    mask=torch.tensor(menu.levels==level,device=device)
                    parent=anchors
                    for depth in range(level):parent=h.levels[depth].parent_index[parent]
                    v=torch.where(mask[:,None],encoded.level_features[level][parent],v)
            # For Add, include the target parent's known/unknown state too.
            if l>0 and len(anchors):
                q=torch.tensor(menu.targets,device=device,dtype=torch.long)
                q=torch.cat((q.new_zeros((len(q),1)),torch.div(q,2**l,rounding_mode='floor')),1)
                target=coordinate_lookup(h.levels[l].coordinates,q);valid=target>=0
                tv=encoded.level_features[l][target.clamp_min(0)]*valid[:,None]
                add=torch.tensor([not len(x)for x in menu.removes],device=device)
                v=torch.where(add[:,None],(v+tv)/2,v)
            parts.append(v)
            if l<4:index=h.levels[l].parent_index[index]
        local=torch.cat(parts,1);base=menu.descriptors.to(device)
        def action_logits(budget):
            desc=base.clone();desc[:,13]=amount_feature(budget)if amount_mode=='multiscale'else budget/max(menu.maximum_charge,1)
            return self.policy(torch.cat((local,global_features.expand(len(local),-1),desc),1)).flatten()
        return budget_logits,action_logits

    def act(self,coordinates,menu,generator,native_context=None,hierarchy=None,observation=None,greedy=False,amount_mode='fractional'):
        encoded=self.encoder(coordinates,native_context=native_context,hierarchy=hierarchy,observation=observation)
        bl,al=self.distribution(encoded,menu,amount_mode)
        return sample_legal_plan(bl,al,menu,generator,greedy,amount_mode),encoded
