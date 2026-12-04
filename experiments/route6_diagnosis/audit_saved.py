"""保存済みX0集合と実streamのN0/N1/X2対応を監査する。学習を実行しない。"""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from utils.bdrate.io import read_vertices,save_json,sha256
from experiments.route6_diagnosis.structure import compare,saved_counts,keys,coordinates

PREVIOUS=Path('/data/maejima/log/independent_experiments/route6_final_20261203_18updates_checked')
TRAIN=ROOT/'experiments/route6/run04'


def events(original,final,candidates):
    """即時同値と、最終集合から一操作を戻した際の同値を別々に数える。"""
    def counters(q,level):
        k,n=np.unique(keys(q,level),return_counts=True);return dict(zip(map(int,k),map(int,n)))
    current=set(map(int,keys(original)));one=counters(original,1);two=counters(original,2)
    final_set=set(map(int,keys(final)));final_one=counters(final,1);final_two=counters(final,2)
    rows=[]
    def changes(remove,add,c1,c2,apply=False):
        delta1={};delta2={}
        for points,sign in [(remove,-1),(add,1)]:
            for k in keys(points,1):delta1[int(k)]=delta1.get(int(k),0)+sign
            for k in keys(points,2):delta2[int(k)]=delta2.get(int(k),0)+sign
        n1=sum(int(c1.get(k,0)+d>0)-int(c1.get(k,0)>0)for k,d in delta1.items())
        changed2=sum((c2.get(k,0)+d>0)!=(c2.get(k,0)>0)for k,d in delta2.items())
        invisible=len(remove)==len(add)and n1==0 and changed2==0
        if apply:
            for k,d in delta1.items():c1[k]=c1.get(k,0)+d
            for k,d in delta2.items():c2[k]=c2.get(k,0)+d
        return invisible,n1,changed2
    for i,c in enumerate(candidates):
        remove=np.asarray(c['remove_coords'],dtype=np.int64).reshape(-1,3);add=np.asarray(c['add_coords'],dtype=np.int64).reshape(-1,3)
        rk=set(map(int,keys(remove)));ak=set(map(int,keys(add)))
        if not rk.issubset(current)or ((ak-rk)&current):
            raise RuntimeError('保存全Planの逐次合法性が不一致')
        immediate,dn1,changed=changes(remove,add,one,two,True)
        current.difference_update(rk);current.update(ak)
        invertible=ak.issubset(final_set)and not (rk-ak)&final_set
        leave_one_out=changes(add,remove,final_one,final_two)[0]if invertible else None
        rows.append(dict(index=i,operation=c['operation'],X0_toggles=len(rk^ak),immediate_invariant=immediate,
                         delta_N0=len(add)-len(remove),delta_N1=dn1,X2_occupancy_transitions=changed,
                         final_inverse_legal=invertible,leave_one_out_invariant=leave_one_out))
    if current!=final_set:raise RuntimeError('逐次再生の最終X0集合が不一致')
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--actual',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    cli=p.parse_args();cli.output.mkdir(parents=True,exist_ok=False);rows=[];event_rows=[];cache=OrderedDict()
    def point_count(path):
        with Path(path).open('rb')as file:
            for _ in range(200):
                line=file.readline().decode('ascii').strip()
                if line.startswith('element vertex '):return int(line.split()[-1])
                if line=='end_header':break
        raise ValueError('PLY vertex count missing')
    def original(root,source,v):
        path=root/'frames'/source.stem/('v_'+str(v))/'codec_grid.ply'
        if path not in cache:
            cache[path]=read_vertices(path)[0]
            while len(cache)>12:cache.popitem(last=False)
        return cache[path],path
    def record(group,source,v,path,actual,root,extra=None):
        q,gtpath=original(root,source,v);mine=read_vertices(path)[0];structure=compare(q,mine)
        counts=saved_counts(Path(actual['streams'][1]))
        if counts!=[structure['N0_after'],structure['N1_after']]:raise RuntimeError('実sideの保存点数と不一致')
        row=dict(group=group,source=str(source),voxel_size=v,**structure,actual_bits=actual['bits'],
                 input_grid=str(path),GT_grid=str(gtpath),**(extra or {}))
        base=json.loads((gtpath.parent/'codec/result.json').read_text())
        row['decoded_points']=point_count(actual['decoded_path']);row['GT_decoded_points']=point_count(base['decoded_path'])
        row['decoded_set_equal_GT']=False
        if row['decoded_points']==row['GT_decoded_points']:
            decoded=read_vertices(actual['decoded_path'])[0];baseline_decoded=read_vertices(base['decoded_path'])[0]
            from experiments.route4_frozen_rd.common import canonical
            row['decoded_set_equal_GT']=np.array_equal(canonical(decoded),canonical(baseline_decoded))
        row['main_bytes_equal_GT']=sha256(actual['streams'][0])==sha256(base['streams'][0])
        rows.append(row);return q,mine
    for path in sorted((TRAIN/'training').glob('*/update.json')):
        item=json.loads(path.read_text());r=item['measurement'];v=r['voxel_size']
        extra=dict(step=item['step'],input_geometry_term=item['cost']['edit_geometry_term'],
            J=item['cost']['total'],J_without_input_geometry=item['cost']['rate_term']+item['cost']['decoded_quality_term'])
        record('training_Route6',Path(r['source']),v,path.parent/'MINE_grid.ply',r['actual'],TRAIN,extra)
    for label,location in [('validation_initial',TRAIN),('validation_final',TRAIN),('validation_reference_all',PREVIOUS),('test_final',PREVIOUS)]:
        report=json.loads((PREVIOUS/(label+'.json')).read_text())
        for case in report['results']:
            source=Path(case['source'])
            for r in case['mine']:
                record(label,source,r['voxel_size'],location/label/source.stem/str(r['voxel_size'])/'MINE_grid.ply',r['actual'],PREVIOUS)
    for path in sorted(cli.actual.glob('*/*/*/row.json')):
        r=json.loads(path.read_text());source=Path(r['source']);split=path.parents[2].name
        q,mine=record(split+'_Prune100',source,r['voxel_size'],path.parent/'MINE_grid.ply',r['actual'],PREVIOUS)
        if split=='validation':
            plan=json.loads((path.parent/'plan.json').read_text())['candidates']
            from experiments.route4_frozen_rd.common import compose
            final,_=compose(q,plan)
            for row in events(q,final,plan):event_rows.append(dict(source=str(source),voxel_size=r['voxel_size'],**row))
    frame=pd.DataFrame(rows);frame.to_csv(cli.output/'structure.csv',index=False)
    pd.DataFrame(event_rows).to_csv(cli.output/'events.csv',index=False)
    summary={}
    for group,data in frame.groupby('group'):
        edits=int((data.Add+data.Prune).sum());fine=int(data.X0_edits_in_retained_X2.sum())
        summary[group]=dict(plans=len(data),X2_unchanged=int(data.X2_unchanged.sum()),
            all_codec_representation_unchanged=int(data.codec_representation_unchanged.sum()),
            decoded_set_equal_GT=int(data.decoded_set_equal_GT.sum()),
            SR_counts_only=int((data.X2_unchanged&~data.codec_representation_unchanged).sum()),
            X0_toggles=edits,toggles_in_retained_X2=fine,fraction_in_retained_X2=fine/edits if edits else None)
    training=frame[frame.group=='training_Route6']
    save_json(cli.output/'summary.json',dict(groups=summary,training_edit_geometry_sign_flips=int(((training.J>0)&(training.J_without_input_geometry<0)).sum()),
        events=len(event_rows),definition='X2 SET, N0 and N1, fixed scale/origin/AE/SR; not merely delta_N2=0',
        caution='X2-preserving Add/Prune changes N0; a single such operation is not decoder-invisible'))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
