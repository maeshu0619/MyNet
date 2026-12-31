"""Trace the previously quoted D2 value without new training/Codec evaluation."""
import sys,json,hashlib,csv
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from types import SimpleNamespace
from experiments.route9_online.evaluate import baseline_rows
from experiments.route11.inherited_training import outcome
from experiments.route12.bd_objective import measured,WIDTHS
from experiments.route9_count_joint.collect import signature
from utils.bdrate.io import sha256
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
old=Path('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b')
old_checkpoint=old/'episode_0060.pth';current=B/'report42_compare_C_8_v2'
a=torch.load(old_checkpoint,map_location='cpu')['model'];b=torch.load(current/'initial.pth',map_location='cpu')['model']
first_keys=[k for k in b if k.startswith('first.')]
weight_equal=all(k in a and torch.equal(v,a[k]) for k,v in b.items() if k in first_keys)
protocol=json.loads((current/'protected/protocol.json').read_text());records={r['entry']['id']:r for r in protocol['train']}
initial_files=list((B/'report42_full_dev_initial_other3').glob('evaluation_*.json'))+list(current.glob('initial_development_*.json'))
comparisons=[];metrics=[];teacher_contract=[]
for f in initial_files:
 data=json.loads(f.read_text());name=data['summary']['series'];record=records[name.split('/',1)[1]];base=baseline_rows(record);anchors=[]
 for point in data['points']:
  q=point['q'];old_file=old/'validation/006000/development/points'/name/str(q)/'result.json'
  saved=json.loads(old_file.read_text());anchor=saved['anchor'];anchors.append(dict(anchor,voxel_size=q))
  score=outcome(SimpleNamespace(q=q,gt=base),anchor);counts=signature(anchor)['counts']
  checks=dict(bits=point['first_bits']==anchor['bits'],n0=point['first_n0']==counts[0],n1=point['first_n1']==counts[1],
   d1_cost=abs(point['first_d1_cost']-score['d1_cost'])<1e-12,d2_cost=abs(point['first_d2_cost']-score['d2_cost'])<1e-12)
  comparisons.append(dict(series=name,q=q,checks=checks,old_anchor_bits=anchor['bits'],old_anchor_psnr=[anchor['d1_psnr'],anchor['d2_psnr']],source=str(old_file)))
  teacher_contract.append(dict(series=name,q=q,native_contract=anchor.get('native_contract'),bpp=anchor['bpp'],gt_source_sha=record['entry']['source_sha256']))
 metric=measured(base,anchors);metrics.append(dict(series=name,**{k:metric[k] for k in ('d1','d2','j_bd','pchip')}))
config=json.loads((old/'config.json').read_text())
result=dict(quoted_values_scope='Route12 half 6000-update basic-only ANCHOR, arithmetic mean of four 8i development frames; not loot1102 single-series final model',
 old_run=str(old),checkpoint=str(old_checkpoint),checkpoint_sha256=sha256(old_checkpoint),update=6000,episode=60,
 current_initial=str(current/'initial.pth'),current_initial_sha256=sha256(current/'initial.pth'),first_state_dict_equal=weight_equal,first_state_elements=sum(b[k].numel() for k in first_keys),
 old_config={k:config[k] for k in ('learn','seed','pipeline','steps','horizon','widths','first_lr','second_lr','native_backend')},
 old_quoted_anchor_recomputed=dict(d1=sum(v['d1'] for v in metrics)/len(metrics),d2=sum(v['d2'] for v in metrics)/len(metrics)),
 series=metrics,all_36_current_forward_anchor_cost_bits_counts_match=all(all(r['checks'].values()) for r in comparisons),points=comparisons,contracts=teacher_contract,
 limitation='This reuses completed real Forward logs and reaggregates existing 36 physical RD rows. It is not a new 36-point encode/decode or full stream-by-stream replay of half6000.')
(O/'d2_provenance.json').write_text(json.dumps(result,indent=2))
print({k:v for k,v in result.items() if k in ('first_state_dict_equal','old_quoted_anchor_recomputed','all_36_current_forward_anchor_cost_bits_counts_match','checkpoint_sha256')})
