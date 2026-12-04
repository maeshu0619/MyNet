"""測定値ラベルと推論入力を別フィールドへ保存する、読み取り再利用可能な教師dataset。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.pilot import load,header,score
from models.route7.features import context_features,actions,action_features,FEATURE_VERSION
from utils.bdrate.io import read_vertices,sha256,save_json

VAL_ROOTS=[Path('/data/maejima/log/independent_experiments/native_rd_search_20261204_validation%d'%i) for i in range(2)]


def point_input(root,case,v,engine=None):
    """品質が未測定でも同じ特徴を生成する。Teacherのdirect_candidatesは参照しない。"""
    cloud=Path(case['source']).stem;folder=Path(root)/'results'/cloud/str(v)
    prune=next(r for r in case['Prune100'] if r['voxel_size']==v)
    base=next(r for r in case['baseline'] if r['voxel_size']==v)
    frame=(Path(root)/'frames'/cloud)
    if not(frame/'GT.ply').exists():
        from experiments.native_rd_search.pilot import PREV
        frame=PREV/'frames'/cloud
    grid=frame/('v_'+str(v))/'grid.ply'
    actual=prune['actual'];h=header(actual['streams'][1]);n0,n1=h['counts']
    low=actual.get('low');logits=actual.get('logits')
    if low is None:
        choices=[folder/'profile/result.json']
        # 旧Valのprofileは元実験cacheを読み取り再利用する。
        if str(root) in map(str,VAL_ROOTS):
            choices += list(Path('/data/maejima/log/independent_experiments/native_rd_search_20261204_round1').glob(cloud+'/'+str(v)+'/profile/result.json'))
        for p in choices:
            if p.exists():low=load(p)['low'];break
    if low is None and engine is not None:low=engine.ordered_low(cloud,v,prune,folder)
    if low is None:raise FileNotFoundError('Native ordered X2未取得: '+str(folder))
    if logits is None:
        for candidate in [folder/('sr_'+str(n1))/'final_logits.npz',folder/('n1_'+str(n1))/'final_logits.npz']:
            if candidate.exists():logits=str(candidate);break
    if logits is None and str(root) in map(str,VAL_ROOTS):
        for name in ('round1','refine'):
            p=Path('/data/maejima/log/independent_experiments/native_rd_search_20261204_'+name)/cloud/str(v)/('n1_'+str(n1))/'final_logits.npz'
            if p.exists():logits=str(p);break
    if logits is None:
        # 旧Valは基準N1のclassifierを全候補screen時に保存している。
        for p in folder.rglob('final_logits.npz'):
            request=p.parent/'request.json'
            if request.exists() and load(request).get('n1')==n1:logits=str(p);break
    if logits is None and engine is not None:
        sr=engine.native().request('sr_grid',folder/'route7_input_SR',low=low,n1=n1,n0s=[n0],voxel=v,origin=h['origin'])
        logits=str(folder/'route7_input_SR/final_logits.npz')
    if logits is None:raise FileNotFoundError('基準SR logits未取得: '+str(folder))
    features=context_features(np.load(low),n0,n1,v,read_vertices(grid)[0],np.load(logits)['logits'])
    return dict(context=features,low=low,logits=logits,n0=n0,n1=n1,n2=len(np.load(low)),
        frame=str(frame),folder=str(folder),prune=prune,baseline=base,grid=str(grid),
        prune_path=str(folder/'prune/MINE_grid.ply') if(folder/'prune/MINE_grid.ply').exists() else
            str(__import__('experiments.native_rd_search.pilot',fromlist=['PRUNE']).PRUNE/'validation'/cloud/str(v)/'MINE_grid.ply'))


def build_dataset(root,only=None):
    output=Path(root)/'dataset'
    if(output/'index.json').exists():
        index=load(output/'index.json')
        for row in index['entries']:
            if sha256(row['npz'])!=row['npz_sha256'] or sha256(Path(row['npz']).with_suffix('.json'))!=row['metadata_sha256']:
                raise ValueError('固定教師cacheが変更された')
        return index
    output.mkdir(exist_ok=True);split=load(Path(root)/'split.json')['splits'];rule=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json');entries=[]
    for name,roots in [('train',[Path(root)/'teachers'/('train_%02d'%i) for i in range(len(split['train']))]),('validation',VAL_ROOTS)]:
        if only is not None and name!=only:continue
        for parent in roots:
            for case in load(parent/'completed.json')['cases']:
                cloud=Path(case['source']).stem
                if case['source'] not in [r['source'] for r in split[name]]:raise ValueError('教師split混入')
                final=load(parent/'final_completed.json')['cases'][0]
                for v in [r['voxel_size'] for r in case['baseline']]:
                    f=output/(name+'_'+cloud+'_'+str(v)+'.npz')
                    if f.exists() and f.with_suffix('.json').exists():
                        previous=load(f.with_suffix('.json'))
                        entries.append({k:previous[k] for k in ('split','cloud','voxel','npz','root')});continue
                    inp=point_input(parent,case,v);folder=Path(inp['folder'])
                    choices=actions(inp['n0'],inp['n1'],inp['n2'],rule['n0_ratios'],rule['n1_ratios'])
                    direct=load(folder/'direct_candidates.json');bycount={(r['n0'],r['n1']):r for r in direct}
                    actual=load(folder/'options.json');byactual={tuple(header(r['actual']['streams'][1])['counts']):r for r in actual}
                    costs=[];valid=[];trust=[];quality=[];legality=[]
                    for a in choices:
                        if a['kind']=='NoEdit':r=inp['baseline'];value=0.;source='physical_Actual'
                        else:
                            key=(a['n0'],a['n1']);r=byactual.get(key,bycount.get(key));source='physical_Actual' if key in byactual else 'direct_SR_reference_main_bits'
                            value=score(case['baseline'],r)[0] if r is not None else None
                        valid.append(value is not None);costs.append(float(value) if value is not None else 0.);trust.append(source)
                        legality.append('X0_Actual_confirmed' if source=='physical_Actual' else 'necessary_count_constraints; final_X0_realizer_required')
                        quality.append({k:r[k] for k in ('bits','d1_psnr','d2_psnr')} if r is not None else None)
                    np.savez_compressed(f,context=inp['context'],actions=action_features(choices),cost=np.array(costs,np.float32),mask=np.array(valid))
                    row=dict(split=name,cloud=cloud,voxel=v,npz=str(f),root=str(parent),choices=choices,label_trust=trust,
                        label_legality=legality,quality_labels_only=quality,teacher_local=load(folder/'selected.json'),
                        teacher_curve=next(r for r in final['mine'] if r['voxel_size']==v))
                    save_json(f.with_suffix('.json'),row);entries.append({k:row[k] for k in ('split','cloud','voxel','npz','root')})
    for row in entries:
        row['npz_sha256']=sha256(row['npz']);row['metadata_sha256']=sha256(Path(row['npz']).with_suffix('.json'))
    index=dict(schema=FEATURE_VERSION,entries=entries,split_sha256=sha256(Path(root)/'split.json'),
               quality_is_label_only=True,direct_SR_bits_are_reference_not_fresh_Actual=True)
    destination=output/('index.json' if only is None else 'partial_'+only+'.json')
    if not destination.exists():save_json(destination,index)
    return index
