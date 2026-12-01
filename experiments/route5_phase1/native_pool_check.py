"""Execute native LossyCoderDense.downscale with its actual ME pooling, no coder."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import MinkowskiEngine as ME

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy
from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder


def main():
    torch.set_num_threads(2)
    native=ROOT.parent/'compress/octree/SparsePCGC/test/coder.py'
    spec=importlib.util.spec_from_file_location('route5_native_coder',native)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # This is the exact downsampler in native models/model.py PCCModel(enc_type=pooling).
    pool=ME.MinkowskiMaxPooling(kernel_size=2,stride=2,dimension=3)
    coder=module.LossyCoderDense(None,None,SimpleNamespace(downsampler=pool))
    torch.manual_seed(11);device='cuda' if torch.cuda.is_available()else'cpu'
    fixtures=[torch.cartesian_prod(torch.arange(8),torch.arange(8),torch.arange(8)),
              torch.randint(-8,16,(256,3)),torch.tensor([[3,0,0,0],[3,1,1,1],[7,0,0,0],[7,5,1,2]])]
    results=[]
    for i,points in enumerate(fixtures):
        h=build_hierarchy(points,max_level=4);c=h.levels[0].coordinates
        all_counts=[]
        # Production Native is one cloud/request. Its downscale divides the
        # entire C tensor (including batch ids); arbitrary nonzero batch ids
        # are NOT a valid Native contract. Test each cloud with native batch0,
        # then restore its external id for comparison to the batch-safe graph.
        for batch_id in h.batch_ids.tolist():
            local=c[c[:,0]==batch_id].clone();local[:,0]=0
            x=ME.SparseTensor(features=torch.ones(len(local),1,device=device),coordinates=local.to(torch.int32),device=device)
            encoder=HierarchicalSparseEncoder(width=8).to(device).eval()
            f=x.C[:,1:].to(device).float().sum(1,keepdim=True)/100.
            featured=ME.SparseTensor(features=f,coordinate_map_key=x.coordinate_map_key,coordinate_manager=x.coordinate_manager)
            with torch.no_grad():
                a=encoder(featured);b=encoder(featured.C,featured.F)
                torch.testing.assert_close(a.input_features,b.input_features,rtol=1e-6,atol=1e-6)
            first=pool(x);first_coords=torch.div(first.C,2,rounding_mode='floor').cpu().long();first_coords[:,0]=batch_id
            expected_first=h.levels[1].coordinates;expected_first=expected_first[expected_first[:,0]==batch_id]
            assert {tuple(v)for v in first_coords.tolist()}=={tuple(v)for v in expected_first.tolist()}
            low,ae_bytes,counts=coder.downscale(x,scale_AE=0,scale_SR=2)
            assert ae_bytes is None
            expected_counts=h.counts[h.batch_ids==batch_id,:2].flatten().tolist()
            assert counts==expected_counts;all_counts.append(counts)
            for l in (2,3,4):
                if l>2:
                    p=pool(low)
                    low=ME.SparseTensor(features=torch.ones(len(p),1,device=device),
                        coordinates=torch.div(p.C,2,rounding_mode='floor'),device=device)
                actual=low.C.cpu().long();actual[:,0]=batch_id
                expected=h.levels[l].coordinates;expected=expected[expected[:,0]==batch_id]
                assert {tuple(v)for v in actual.tolist()}=={tuple(v)for v in expected.tolist()}
        results.append(dict(fixture=i,counts=h.counts.tolist(),batch_ids=h.batch_ids.tolist(),native_saved_counts=all_counts,
                            X0_X1_X2_X3_X4_equal=True,real_Minkowski_C_F_adapter_equal=True))
    out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x')as f:json.dump(dict(device=device,cases=results,Actual_encodes=0,Actual_decodes=0,
        native_function='SparsePCGC/test/coder.py:LossyCoderDense.downscale',weights_loaded=False,
        batching_contract='Native one cloud/batch0 per call; Route5 preserves external batch ids and matches per-cloud Native outputs'),f,indent=2)
    print('PASS native floor-pooling X0..X4; three fixtures, zero Actual encodes')


if __name__=='__main__':main()
