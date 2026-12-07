"""旧観測は読み取り専用で利用し、新しいActual出力だけをRoute9へ保存する。"""
import json
from pathlib import Path
import numpy as np
from experiments.route8.adapter import Reference
from experiments.route8.selfplay.actions import canonical
from experiments.route8.selfplay_stable.environment import Environment as Locked
from utils.bdrate.io import read_vertices


class FrozenFrame:
    def __init__(self,record,quality=True):
        self.record=record;self.entry=record['entry'];self.root=Path(record['folder']);self.points={}
        self.calls=0;self.worker=None;self.model=None;self.base=None;self.ref=None;self.quality=quality
        self.prepare()
    def prepare(self):
        if self.base is not None:return
        if self.record.get('reuse'):
            parent=Path(self.record['reuse']);cases=json.loads((parent/'completed.json').read_text())['cases']
            self.case=next(c for c in cases if c['source']==self.entry['source']);self.base=self.case['baseline']
            from experiments.route7_distill.data import point_input
            inp=point_input(parent,self.case,self.entry['voxels'][0]);folder=Path(inp['frame'])
        else:
            folder=self.root/'frames'/self.entry['id'];self.base=json.loads((folder/'baseline_curve.json').read_text())
        if not (folder/'GT.ply').exists() or (self.quality and not (folder/'normals.ply').exists()):raise FileNotFoundError('準備済みGT/法線が必要: '+str(folder))
        # 内容hashが変われば必ず再照合し、巨大ASCIIの同じparseを各起動で繰り返さない。
        from .input_integrity import verify
        verify(self.entry['source'],folder/'GT.ply',self.entry['source_sha256'])
        self.ref=Reference(self.entry,folder)
    def inputs(self,v):
        if v in self.points:return self.points[v]
        if self.record.get('reuse'):
            from experiments.route7_distill.data import point_input
            inp=point_input(Path(self.record['reuse']),self.case,v)
        else:
            from experiments.native_rd_search.pilot import header
            from models.route7.features import context_features
            folder=self.root/'results'/self.entry['id']/str(v);p=folder/'prune'
            row=json.loads((p/'row.json').read_text());actual=row['actual'];h=header(actual['streams'][1])
            grid=self.ref.folder/('v_'+str(v))/'grid.ply';low=actual['low'];logits=actual['logits']
            context=context_features(np.load(low),*h['counts'],v,read_vertices(self.grid_path(grid))[0],np.load(logits)['logits'])
            inp=dict(context=context,low=low,logits=logits,n0=h['counts'][0],n1=h['counts'][1],n2=len(np.load(low)),
                frame=str(self.ref.folder),folder=str(folder),prune=row,baseline=next(x for x in self.base if x['voxel_size']==v),
                grid=str(grid),prune_path=str(p/'MINE_grid.ply'))
        inp['context']=inp['context'].copy();inp['context'][0]=np.log(v/self.entry['nearest_median']);self.points[v]=inp
        return inp
    def grid_path(self,path):
        path=Path(path)
        # 恒等量子化のsymlinkだけを、照合済みで同じ座標順のbinary GTへ置き換える。
        if path.is_symlink() and path.resolve()==Path(self.entry['source']).resolve():return self.ref.folder/'GT.ply'
        return path
    def close(self):pass


class Environment(Locked):
    def __init__(self,root,record,reuse_roots=(),quality=True):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.record=record;self.entry=record['entry']
        self.frame=FrozenFrame(record,quality);self.worker=None;self.cache={};self.actual_calls=0;self.quality=quality
        self.reuse_roots=list(map(Path,reuse_roots));self.reused_calls=0
    def encode(self,points):
        import hashlib
        x=canonical(points);key=hashlib.sha256(x.tobytes()).hexdigest()
        # Source hash・Voxel Sizeが一致する固定Codecの関数値。過去行動をon-policy標本に転用しない。
        for parent in [self.root]+[p/self.entry['id'] for p in self.reuse_roots]:
            path=parent/str(self.v)/key/'row.json'
            if path.exists():self.reused_calls+=1;return json.loads(path.read_text())
        return super().encode(x)
