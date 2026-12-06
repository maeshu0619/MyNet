"""品質を参照せず分割・仮説・保護対象を固定する。"""
import argparse
from datetime import datetime,timezone,timedelta
import json,os,re,subprocess
from pathlib import Path
import numpy as np
from utils.bdrate.io import sha256,save_json,read_vertices
from experiments.route8.adapter import entry,describe

ROOT=Path(__file__).resolve().parents[2]
R7=Path('/data/maejima/log/independent_experiments/route7_20261205_0025')

def setup(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines();code={};stats={}
    for name in tracked:
        p=ROOT/name
        if not p.is_file():continue
        s=p.stat();stats[name]=dict(size=s.st_size,mtime_ns=s.st_mtime_ns)
        if p.suffix in ('.py','.json','.md','.txt','.sh') and s.st_size<5*1024**2:code[name]=sha256(p)
    native=ROOT.parent/'compress/octree/SparsePCGC'
    for p in native.rglob('*.py'):code[str(p)]=sha256(p)
    rule=json.loads((ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json').read_text())
    for p in rule['checkpoint_sha256']:code[p]=sha256(p)
    code[str(R7/'best_policy.pth')]=sha256(R7/'best_policy.pth')
    save_json(root/'protected_before.json',dict(code_sha256=code,tracked_stat=stats,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)))
    pattern=re.compile(rb'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}')
    seen=set();scanned=0
    # 小さいmanifest/集計とsource名を監査する。巨大な生ログまで非露出を保証しない。
    names={'protocol.json','split.json','completed.json','final_completed.json','validation_final.json','test_final.json','audit.json'}
    for folder in [ROOT/'experiments',ROOT/'reports',Path('/data/maejima/log/independent_experiments')]:
        for parent,dirs,files in os.walk(folder):
            dirs[:]=[d for d in dirs if d not in ('frames','codec','streams','source_snapshot','source_before','source_after','actual_cache','__pycache__','cache') and not d.startswith(('worker_','baseline_worker_'))]
            for name in files:
                p=Path(parent)/name
                if name not in names and p.suffix not in ('.md','.txt'):continue
                try:
                    if p.stat().st_size>4*1024**2:continue
                    seen.update(x.decode() for x in pattern.findall(p.read_bytes()));scanned+=1
                except OSError:pass
    original=json.loads(Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json').read_text())
    seen.update(Path(p).stem for s in original['sequences'] for p in s['files'])
    old=json.loads((R7/'split.json').read_text())['splits']
    seen.update(Path(p['source']).stem for rows in old.values() for p in rows)
    for n in ('longdress_vox10_1343','loot_vox10_1292','redandblack_vox10_1742','soldier_vox10_0828',
              'longdress_vox10_1308','loot_vox10_1257','redandblack_vox10_1707','soldier_vox10_0793'):seen.add(n)
    records=[];geometry=[]
    def add(source,dataset,seq,role,peak,step=1.):
        row=entry(source,dataset,seq,role,peak,step);records.append(row);return row
    data=Path('/data/maejima/data/ground')
    for seq in ('longdress','loot','redandblack','soldier'):
        files=sorted((data/'8i'/seq).glob('*.ply'))
        available=[p for p in files if p.stem not in seen]
        if len(available)<4:raise ValueError('8i未露出候補が不足')
        # 非隣接の候補から、既存Trainの点数/共分散形状から遠いものを選ぶ。
        baseline=[]
        def shape(p):
            x=read_vertices(p)[0];sample=x[np.linspace(0,len(x)-1,min(len(x),8192)).astype(int)]
            ev=np.linalg.eigvalsh(np.cov(sample.T));return np.r_[np.log(len(x))/15,ev/ev.sum(),np.ptp(x,0)/1023.]
        for p in old['train']:
            if p['frame'].startswith(seq+'_'):baseline.append(shape(p['source']))
        candidates=[available[j] for j in sorted(set([len(available)//4,len(available)//2,3*len(available)//4]))]
        feats=[shape(p) for p in candidates]
        distances=[min(float(np.linalg.norm(x-b)) for b in baseline) for x in feats]
        chosen=candidates[int(np.argmax(distances))]
        add(chosen,'8i',seq,'train_additional',1023);seen.add(chosen.stem)
        geometry.append(dict(sequence=seq,candidates=[str(p) for p in candidates],distances=distances,chosen=str(chosen),quality_used=False))
        test=next(p for p in reversed(available) if p.stem not in seen)
        add(test,'8i',seq,'test_8i',1023);seen.add(test.stem)
    for seq in ('andrew','david','phil'):
        files=sorted((data/'MVUB'/seq).glob('*.ply'))
        for fraction in (.25,.75):add(files[round((len(files)-1)*fraction)],'MVUB',seq,'train_mixed',511)
    add(sorted((data/'MVUB/ricardo').glob('*.ply'))[108],'MVUB','ricardo','validation_mixed',511)
    add(sorted((data/'MVUB/sarah').glob('*.ply'))[154],'MVUB','sarah','test_mixed_object',511)
    for seq in ('BlueBackpack','ElegantDance'):
        add(sorted((data/'UVG'/seq).glob('*.ply'))[125],'UVG',seq,'adapt_train',511)
    add(sorted((data/'UVG/CasualSpin').glob('*.ply'))[125],'UVG','CasualSpin','adapt_validation',511)
    for seq in ('FlowerWave','Gymnast'):add(sorted((data/'UVG'/seq).glob('*.ply'))[200],'UVG',seq,'test_zeroshot_and_adapt',511)
    # 外部データの量子化基準はTrainだけから決める。整数格子では一致しても同一性を仮定しない。
    for dataset in ('MVUB','UVG'):
        train=[x for x in records if x['dataset']==dataset and x['role'] in ('train_mixed','adapt_train')]
        step=float(np.median([x['nearest_median'] for x in train]))
        for x in records:
            if x['dataset']==dataset:
                x['voxels']=[step*v for v in (1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)]
                x['rd_rule']='training-source median positive nearest-neighbor spacing times common 9 relative factors'
                if min(x['minimum'])<0 or max(x['maximum'])>511:raise ValueError('宣言した外部9bit範囲外')
    manifest=dict(schema='route8_manifest_v1',created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),records=records,
        reused_R7_dataset=str(R7/'dataset/index.json'),reused_R7_checkpoint=str(R7/'best_policy.pth'),
        reused_train8=old['train'],validation8i=old['validation'],exposure_records_scanned=scanned,
        geometry_selection=geometry,limitations='small-record exposure audit, same-sequence 8i frame holdout; Native pretraining and UVG actor identities unverified',
        evaluation_groups=dict(A='8i-only training -> fresh 8i frames',B='8i+MVUB -> UVG unseen dataset',C='UVG adaptation -> separate UVG sequences; not zero-shot'),
        unavailable_under_configured_root=['ModelNet40','ShapeNet','Ford','KITTI'],
        licenses=dict(MVUB=dict(url='https://plenodb.jpeg.org/pc/microsoft/',status='locally present; download date/package provenance unavailable; non-commercial research distribution'),
            UVG=dict(url='https://tie-ultravideo.rd.tuni.fi/UVG-VPC/UVG-VPC_LICENSE_AGREEMENT.pdf',status='locally present; non-commercial research; local PLY header attributes UVG-VPC')))
    save_json(root/'manifest.json',manifest)
    save_json(root/'plan.json',dict(hypotheses=[
        dict(id='H1',change='joint D1/D2 regression with normalized encoder-side rate/SR features',cost='small zero-initialized residual; reuse R7 cache',stop='no validation coverage/regret or Actual BD improvement -> retain baseline'),
        dict(id='H2',change='non-adjacent 8i shape sampling + MVUB subjects; dataset-free adapter',cost='4 new 8i +6 MVUB teachers',stop='codec or normals invalid -> report unsupported instead of fabricate'),
        dict(id='H3',change='same coarse+4 frozen-centre refinement candidates in train/validation/selection/inference',cost='at most2 new N1 SR forwards per point; N0 cache reused',stop='Actual validation no gain -> do not adopt refinement'),
        ],primary='learned Network-only worst D1/D2 Actual validation BD; hybrid separate',
        X2_policy='count frontier first; no random bundles or unconditional large prune; old failed X2 experiments not repeated',
        test_policy='freeze models/candidate rules before first new Test; no Test-driven adjustment',AE=0,SR=2,CPU_jobs=4))
    print('Route8 manifest',root,'records',len(records),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);setup(p.parse_args().root)
