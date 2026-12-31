from pathlib import Path
import hashlib,json,csv,subprocess,re,shutil
p=Path(__file__).parent;b=p.parents[2];primary=p.parent
manifest={}
for f in list((b/'experiments/route12').glob('*.py'))+[primary/'report.md',primary/'issues_C1_C17_No1_No80.csv']:
 manifest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(p/'protected_before.json').write_text(json.dumps(manifest,indent=2))
refs=Path('/home/maejima/MasterEx/reference');assets=[]
for n in ['最新の修士論文.pdf','修士論文チェック報告.pdf']:
 f=refs/n;info=subprocess.check_output(['pdfinfo',str(f)],text=True)
 assets.append(dict(file=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),pdfinfo=info))
(p/'pdf_manifest.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2))
r=Path('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b')
for n in ['validation.csv','best_d1.json','best_d2.json','split.json']:
 if (r/n).exists():shutil.copyfile(r/n,p/('runtime_'+n))
# Exact local evidence, no Codec execution or optimizer updates.
root=Path('/data/maejima/log/independent_experiments')
hits=[]
for d in root.glob('route8*'):
 for f in d.rglob('*'):
  if any(x in f.parts for x in ('actual_cache','work','native','metric_inputs','quality')):continue
  if f.suffix not in ('.csv','.json') or not f.is_file() or f.stat().st_size>500000:continue
  if not any(x in str(f.relative_to(d)).lower() for x in ['report','validation','history','summary']):continue
  try:s=f.read_text()
  except:continue
  if any(x in s for x in ['0.647939','0.647940','1.528437','2.787112']):hits.append(str(f))
  if len(hits)>=12:break
(p/'route8_provenance_candidates.json').write_text(json.dumps(hits,indent=2))
print('PDF and existing sources recorded; matching Route8 artifacts',len(hits))
