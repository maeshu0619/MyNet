"""低レート側のX2品質編集を、同一品質RDOの固定候補へ統合する独立runner。"""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.pilot import load,quality,score
from experiments.native_rd_search.coarse import deletion_order
from experiments.route6_diagnosis.structure import keys,compare
from utils.bdrate.io import read_vertices,write_geometry,save_json


class HybridExperiment(Experiment):
    def choose(self,source,gtfolder,base,prune,prunepath,v,folder):
        started=time.perf_counter();prior_rule=self.rule;prior_reuse=self.reuse
        mainfolder=self.root/'count_results'/source.stem/str(v);mainfolder.mkdir(parents=True,exist_ok=True)
        # Validationで既に測定した同じ方式を再符号化しない。Testでは必ず新入力から実行する。
        if self.a.split=='validation'and self.a.counts_validation:
            cached=Path(self.a.counts_validation)/'results'/source.stem/str(v)/'selected.json'
            deadline=time.monotonic()+7200
            while not cached.exists():
                if time.monotonic()>deadline:raise TimeoutError(str(cached))
                time.sleep(1)
            main=load(cached)
        elif(mainfolder/'selected.json').exists():main=load(mainfolder/'selected.json')
        else:
            self.reuse=[self.root/'count_results']+list(map(Path,self.a.reuse))
            try:main=super().choose(source,gtfolder,base,prune,prunepath,v,mainfolder)
            finally:self.reuse=prior_reuse
        options=[dict(main,edit_branch='Prune100 + SR count RDO')]
        if v>=prior_rule['coarse']['minimum_voxel']:
            fraction=prior_rule['coarse']['fraction'];coarsefolder=self.root/'coarse_sources'/source.stem/str(v)
            coarsefolder.mkdir(parents=True,exist_ok=True)
            cached=None
            if self.a.split=='validation'and self.a.coarse_validation:
                old=Path(self.a.coarse_validation)/source.stem/str(v)/('prune_SR_coverage_'+str(fraction))
                if(old/'row.json').exists():cached=old
            if cached is not None:
                coarse=load(cached/'row.json');path=cached/'MINE_grid.ply'
            elif(coarsefolder/'row.json').exists():coarse=load(coarsefolder/'row.json');path=coarsefolder/'MINE_grid.ply'
            else:
                grid=read_vertices(prunepath)[0].astype(np.int64);gt=read_vertices(gtfolder/'GT.ply')[0]
                decoded=read_vertices(prune['actual']['decoded_path'])[0];x2=np.unique(grid//4,axis=0)
                ranked,diagnosis=deletion_order(gt,decoded,v,x2);k=max(1,round(len(x2)*fraction))
                coords=grid[~np.isin(keys(grid,2),keys(x2[ranked[:k]]))]
                path=coarsefolder/'MINE_grid.ply';write_geometry(path,coords)
                save_json(coarsefolder/'coverage_rank.json',diagnosis)
                actual=self.native().request('encode',coarsefolder/'codec',source=str(path),voxel=v,profile=True)
                self.entropy_encodes+=1;self.entropy_decodes+=1
                q=quality(gtfolder,actual['decoded_path'],coarsefolder/'metric')
                b=next(r for r in base if r['voxel_size']==v)
                coarse=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/(b['bits']/b['bpp']),actual=actual,
                    structure_from_Prune=compare(grid,coords),
                    **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                save_json(coarsefolder/'row.json',coarse)
            b=next(r for r in base if r['voxel_size']==v)
            coarse=dict(coarse,reference_method='SR_coverage_X2_Prune1percent',bpp=coarse['bits']/(b['bits']/b['bpp']))
            cf=self.root/'coarse_results'/source.stem/str(v);cf.mkdir(parents=True,exist_ok=True)
            if(cf/'selected.json').exists():selected=load(cf/'selected.json')
            else:
                self.rule=dict(prior_rule,**prior_rule['coarse']['count_rule']);self.reuse=[self.root/'coarse_results']
                try:selected=super().choose(source,gtfolder,base,coarse,path,v,cf)
                finally:self.rule=prior_rule;self.reuse=prior_reuse
            options.append(dict(selected,edit_branch='SR coverage X2 prune + SR count RDO'))
        winner=min(options,key=lambda r:(r['worst_matched_percent'],r['bits'],r['edit_branch']))
        # 主方式の測定を再利用したValidationでは、その保存時間もEncoderの実処理時間へ加える。
        elapsed=time.perf_counter()-started
        if self.a.split=='validation'and self.a.counts_validation:elapsed+=main['encoder_search_seconds']
        winner=dict(winner,encoder_search_seconds=elapsed,method='Hybrid_RDO',selected_component_method=winner['method'])
        save_json(folder/'hybrid_options.json',options);save_json(folder/'selected.json',winner)
        print('HYBRID_SELECT',source.stem,v,winner['edit_branch'],winner['worst_matched_percent'],flush=True)
        return winner


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rule',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--exposure',type=Path)
    p.add_argument('--frame-index',type=int);p.add_argument('--reuse',nargs='*',default=[]);p.add_argument('--resume',action='store_true')
    p.add_argument('--counts-validation',type=Path);p.add_argument('--coarse-validation',type=Path)
    HybridExperiment(p.parse_args()).run()
