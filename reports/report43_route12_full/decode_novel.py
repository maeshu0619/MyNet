"""Original SparsePCGC decoder against the novel PLY inference bitstreams, CPU."""
import sys,json,time,importlib.util,contextlib
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch,numpy as np
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import read_vertices,sha256
from experiments.route9.native_compact import independent_decode
root=Path('/data/maejima/log/independent_experiments/report43_cpu_novel_ply/inference')
v=json.loads((root/'result.json').read_text());torch.set_num_threads(2);torch.manual_seed(0);settings=default_settings('cpu');tick=time.perf_counter()
with contextlib.redirect_stdout(sys.stderr):
 spec=importlib.util.spec_from_file_location('independent_encoder',Path(__file__).resolve().parents[3]/'compress/octree/SparsePCGC/encoder_multiple.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 encoder=module.SparsePCGCEncoder(SimpleNamespace(device='cpu',mode='dense_lossy',ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
 for model in (encoder.coder.basic_coder.model,encoder.coder.model_SR,encoder.coder.model_AE):model.eval();model.requires_grad_(False)
 with torch.no_grad():points=independent_decode(encoder,v['actual']['streams'],'cpu')
 reference=read_vertices(v['actual']['decoded_path'])[0];order=lambda x:x[np.lexsort(x.T[::-1])]
result=dict(exact_coordinate_set=np.array_equal(order(points),order(reference)),physical_bits=8*sum(Path(p).stat().st_size for p in v['actual']['streams']),declared_bits=v['bits'],teacher_used=False,backend='CPU original decoder; no optimized SR residual',seconds=time.perf_counter()-tick,weights={k:sha256(p) for k,p in settings.items() if k.endswith('checkpoint')})
result['external_models']={name:dict(parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),executed=name!='AE') for name,m in [('SOPA',encoder.coder.basic_coder.model),('SR',encoder.coder.model_SR),('AE',encoder.coder.model_AE)]}
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2));print(result);assert result['exact_coordinate_set'] and result['physical_bits']==result['declared_bits']
