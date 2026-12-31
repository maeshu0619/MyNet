import sys,json,importlib.util,contextlib
from pathlib import Path
from types import SimpleNamespace
root=Path.cwd();sys.path.insert(0,str(root))
from utils.bdrate.route5_actual import default_settings
settings=default_settings('cpu')
with contextlib.redirect_stdout(sys.stderr):
 spec=importlib.util.spec_from_file_location('audit_native',root.parent/'compress/octree/SparsePCGC/encoder_multiple.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 e=module.SparsePCGCEncoder(SimpleNamespace(device='cpu',mode='dense_lossy',ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
result={}
for name,m in [('SOPA',e.coder.basic_coder.model),('SR',e.coder.model_SR),('AE_saved_inactive_AE0',e.coder.model_AE)]:
 m.requires_grad_(False);result[name]=dict(parameters=sum(p.numel() for p in m.parameters()),buffers=sum(p.numel() for p in m.buffers()),trainable=0)
Path('reports/report38_route12/codec_parameters.json').write_text(json.dumps(result,indent=2));print(result)
