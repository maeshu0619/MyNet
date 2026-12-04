"""第2の構造仮説：SRでの被覆寄与を使うX2削除と、SOPA空セル補完をActual比較する。"""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from utils.bdrate.io import read_vertices,write_geometry,save_json
from experiments.native_rd_search.pilot import PREV,PRUNE,load,quality,score
from experiments.native_rd_search.worker import Worker
from experiments.route6_diagnosis.structure import keys,coordinates,compare


def deletion_order(gt,decoded,voxel,x2):
    """削除セル外の最近傍までの被覆差を使う。実Codec gainとは呼ばない。"""
    tree=cKDTree(decoded);parents=keys(np.rint(decoded/voxel).astype(np.int64),2)
    occupied=keys(x2);order=np.argsort(occupied);sorted_keys=occupied[order]
    index=np.searchsorted(sorted_keys,parents)
    if np.any(index>=len(occupied))or np.any(sorted_keys[index]!=parents):raise RuntimeError('復号点の親がX2にない')
    group=order[index];coverage=np.zeros(len(x2));near_count=np.zeros(len(x2));reverse=np.zeros(len(x2))
    for start in range(0,len(gt),8192):
        q=gt[start:start+8192];dist,idx=tree.query(q,k=32,workers=2)
        same=group[idx]==group[idx[:,0],None]
        other=np.min(np.where(~same,dist**2,np.inf),axis=1)
        missing=~np.isfinite(other)
        if missing.any():
            d,j=tree.query(q[missing],k=128,workers=2)
            other[missing]=np.min(np.where(group[j]!=group[idx[missing,0],None],d**2,np.inf),axis=1)
        if not np.isfinite(other).all():raise RuntimeError('セル外最近傍の評価範囲が不足')
        np.add.at(coverage,group[idx[:,0]],other-dist[:,0]**2)
        np.add.at(near_count,group[idx[:,0]],1)
    d,_=cKDTree(gt).query(decoded,workers=2);np.add.at(reverse,group,d*d)
    count=np.bincount(group,minlength=len(x2))
    # 削除による被覆損失と悪い復号点の除去を比較する診断順位。最終選択はMPEGと実bits。
    rank=coverage/len(gt) - (reverse-count*np.mean(d*d))/max(1,len(decoded))
    return np.lexsort((occupied,rank)),dict(coverage_delta=coverage.tolist(),
        decoded_points=count.tolist(),nearest_GT_assignments=near_count.tolist(),rank=rank.tolist())


def add_options(grid,context,limit):
    """GT Nativeの空セル確率は候補生成だけに使い、利得を断定しない。"""
    known=np.unique(keys(grid,2));coords=context['coords'];prob=context['probability'];occ=context['occupied'].astype(bool)
    candidates=coords[~occ];p=prob[~occ];keep=~np.isin(keys(candidates),known)
    candidates,p=candidates[keep],p[keep]
    # 未観測の新X3は既定候補に含めない。
    keep=np.isin(keys(candidates,1),np.unique(keys(grid,3)));candidates,p=candidates[keep],p[keep]
    ranked=np.argsort(-p,kind='stable')[:max(limit*4,limit)]
    slots=np.array(list(np.ndindex(4,4,4)));tree=cKDTree(grid);result=[]
    lower,upper=grid.min(0),grid.max(0)
    for i in ranked:
        choices=candidates[i]*4+slots
        inside=np.all(choices>=lower,axis=1)&np.all(choices<=upper,axis=1);choices=choices[inside]
        if not len(choices):continue
        d=tree.query(choices)[0];j=np.argmin(d)
        result.append((float(p[i]),float(d[j]),tuple(choices[j])))
    result.sort(key=lambda z:(-z[0],z[1],z[2]))
    return np.array([x[2]for x in result[:limit]],dtype=np.int64).reshape(-1,3)


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    save_json(a.output/'protocol.json',dict(round='quality-aware coded-cell RDO',
        hypotheses=['復号GT被覆寄与が小さいX2の協調Prune','GT SOPA高確率空X2の合法Add'],
        fractions=[.01,.03],selection='全候補Actual評価。GT確率を編集後確率/符号量利得として扱わない。',
        split='Validation only',new_network=False,weights_changed=False))
    worker=Worker(a.output/'worker');rows=[]
    try:
        for case in load(PREV/'validation_final.json')['results']:
            cloud=Path(case['source']).stem;gtfolder=PREV/'frames'/cloud;gt=read_vertices(gtfolder/'GT.ply')[0]
            for v in (1.5,2.,3.):
                old=load(PRUNE/'validation'/cloud/str(v)/'row.json')
                grid=read_vertices(PRUNE/'validation'/cloud/str(v)/'MINE_grid.ply')[0].astype(np.int64)
                decoded=read_vertices(old['actual']['decoded_path'])[0]
                x2=np.unique(grid//4,axis=0);folder=a.output/cloud/str(v);folder.mkdir(parents=True)
                order,diagnosis=deletion_order(gt,decoded,v,x2);save_json(folder/'coverage_rank.json',diagnosis)
                context=np.load(gtfolder/('v_'+str(v))/'codec/native_context.npz')
                for kind in ('prune_SR_coverage','add_SOPA_holes'):
                    for fraction in (.01,.03):
                        f=folder/(kind+'_'+str(fraction));f.mkdir();k=max(1,round(fraction*len(x2)))
                        if kind=='prune_SR_coverage':
                            remove=x2[order[:k]];candidate=grid[~np.isin(keys(grid,2),keys(remove))]
                        else:
                            adds=add_options(grid,context,k);candidate=np.unique(np.r_[grid,adds],axis=0)
                        path=f/'MINE_grid.ply';write_geometry(path,candidate)
                        actual=worker.request('encode',f/'codec',source=str(path),voxel=v)
                        q=quality(gtfolder,actual['decoded_path'],f/'metric')
                        change=compare(grid,candidate);raw=read_vertices(gtfolder/('v_'+str(v))/'grid.ply')[0]
                        structure=compare(raw,candidate)
                        gtrow=next(b for b in case['baseline']if b['voxel_size']==v)
                        row=dict(cloud=cloud,voxel_size=v,kind=kind,fraction=fraction,
                            bits=actual['bits'],bpp=actual['bits']/len(gt),actual=actual,structure=structure,
                            from_Prune=change,C=100*(actual['bits']/gtrow['bits']-1),
                            D1_gain=q['d1_psnr']-old['d1_psnr'],D2_gain=q['d2_psnr']-old['d2_psnr'],
                            **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                        worst,matched=score(case['baseline'],row);row.update(worst_matched_percent=worst,matched=matched)
                        save_json(f/'row.json',row);rows.append(row)
                        print(cloud,v,kind,fraction,'C',row['C'],'gain',row['D1_gain'],row['D2_gain'],'worst',worst,flush=True)
        save_json(a.output/'completed.json',dict(rows=rows,actual_encodes=len(rows)))
    finally:worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args())
