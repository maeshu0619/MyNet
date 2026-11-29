"""Observe frozen controller locals without changing its returned Plan or RNG."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    import numpy as np
    import torch
    from models.modules.voxel_edit_controller import VoxelEditController
    from utils.bdrate.io import save_json
    from experiments.route4_frozen_rd.capture_worker import main as legacy
    request=json.loads(Path(sys.argv[1]).read_text());folder=Path(request['folder'])
    target=VoxelEditController.build_joint_voxel_edit_plan.__code__
    def observe(frame,event,arg):
        if event!='return' or frame.f_code is not target or arg is None:return
        local=frame.f_locals;pools=local.get('pools',{})
        inventory=[];arrays={};diagnostic={}
        for operation in ('Add','Prune','Adjust'):
            pool=pools.get(operation,[]) if isinstance(pools,dict) else []
            if not isinstance(pool,(list,tuple)):
                diagnostic[operation]='Pool is not a candidate list';continue
            for index,c in enumerate(pool):
                if not isinstance(c,dict):continue
                inventory.append(dict(operation=operation,pool_index=index,candidate_id=str(c.get('candidate_id','')),
                    remove_coords=c.get('remove_coords',[]),add_coords=c.get('add_coords',[])))
            for name in ('network_scores','candidate_value_scores','candidate_critic_values','combined_logits'):
                d=local.get(name,{})
                value=d.get(operation) if isinstance(d,dict) else None
                if torch.is_tensor(value) and value.numel()==len(pool):
                    arrays[name+'_'+operation]=value.detach().reshape(-1).cpu().numpy()
        def plain(x):
            if torch.is_tensor(x):return x.detach().cpu().tolist()
            if isinstance(x,np.ndarray):return x.tolist()
            if isinstance(x,dict):return {k:plain(v)for k,v in x.items()}
            if isinstance(x,(list,tuple)):return [plain(v)for v in x]
            return x
        np.savez_compressed(folder/'candidate_scores.npz',**arrays)
        save_json(folder/'candidate_inventory.json',dict(candidates=plain(inventory),arrays=list(arrays),diagnostic=diagnostic,
            selected_pool_indices=[dict(operation=o,index=int(i),candidate_id=str(c.get('candidate_id','')))for o,i,c in local.get('selected',[])],
            observer='Read-only Python return-frame observer; original controller return unchanged'))
    old=sys.getprofile();sys.setprofile(observe)
    try:legacy()
    finally:sys.setprofile(old)


if __name__=='__main__':main()
