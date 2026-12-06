"""データセット名に依存しない物理座標・量子化・法線の共通入口。"""
from pathlib import Path
import struct
import numpy as np
from scipy.spatial import cKDTree
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256,_ply_module
from utils.bdrate.grid_route import quantize_original
from utils.bdrate.metrics import evaluate,parse_pc_error

FACTORS=[1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.]
METRIC='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'

def describe(source):
    xyz,vertices=read_vertices(source);sample=xyz[np.linspace(0,len(xyz)-1,min(len(xyz),2048)).astype(int)]
    distance=cKDTree(xyz).query(sample,k=2,workers=2)[0][:,1];positive=distance[distance>0]
    if not len(positive):raise ValueError('異なる点が不足')
    nn=float(np.median(positive));extent=np.ptp(xyz,axis=0)
    comments=[]
    with Path(source).open('rb') as handle:
        for _ in range(100):
            line=handle.readline().decode('ascii').strip()
            if line.startswith('comment '):comments.append(line[8:])
            if line=='end_header':break
    return dict(source=str(Path(source).resolve()),source_sha256=sha256(source),points=len(xyz),source_header_comments=comments,
        minimum=xyz.min(0).tolist(),maximum=xyz.max(0).tolist(),extent=extent.tolist(),nearest_median=nn,
        density=float(len(xyz)/max(float(np.prod(extent+nn)),1e-12)),
        integer_coordinates=bool(np.array_equal(xyz,np.rint(xyz))),
        embedded_normals=all(k in vertices.dtype.names for k in ('nx','ny','nz')),
        unit='local coordinate unit; physical acquisition calibration not assumed')

def entry(source,dataset,sequence,role,peak,base_step=None):
    result=describe(source);result.update(dataset=dataset,sequence=sequence,role=role,peak=float(peak),
        origin=np.minimum(result['minimum'],0.).tolist())
    step=float(base_step if base_step is not None else result['nearest_median'])
    result['voxels']=[float(step*x) for x in FACTORS]
    result['rd_rule']='9 common relative factors times training-defined/supplied physical nearest-neighbor scale'
    result['id']=dataset+'_'+sequence+'_'+Path(source).stem+'_'+result['source_sha256'][:8]
    if result['points']<128 or result['points']>3000000:raise ValueError('今回のCodec/RAM検証範囲外。範囲変更は明示manifestで行う')
    return result

class Reference:
    def __init__(self,entry,folder):self.entry=entry;self.folder=Path(folder);self.canonical=None

    def prepare(self,quality=True):
        self.folder.mkdir(parents=True,exist_ok=True);xyz,vertices=read_vertices(self.entry['source'])
        if sha256(self.entry['source'])!=self.entry['source_sha256']:raise ValueError('GT hash不一致')
        if not(self.folder/'GT.ply').exists():write_geometry(self.folder/'GT.ply',xyz)
        if not quality:return xyz
        if not(self.folder/'normals.ply').exists():
            if self.entry['embedded_normals']:
                normal=np.column_stack([vertices[k] for k in ('nx','ny','nz')]).astype(np.float32);kind='provided GT normals'
            else:
                import open3d as o3d
                from experiments.route4_frozen_rd.normals import orient_signs
                cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz)
                cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
                normal,_=orient_signs(xyz,np.asarray(cloud.normals).astype(np.float32),16);kind='Original GT KNN16 + MST; not official CTC normals'
            length=np.linalg.norm(normal,axis=1)
            if not np.isfinite(normal).all() or not np.allclose(length,1,atol=1e-3):raise ValueError('D2法線が不成立。代替値は使用しない')
            # 局所近傍の退化を検査し、点だけ・線だけの入力を面法線として扱わない。
            ids=np.linspace(0,len(xyz)-1,min(len(xyz),1024)).astype(int);neighbors=cKDTree(xyz).query(xyz[ids],k=16,workers=2)[1]
            patches=xyz[neighbors];patches=patches-patches.mean(1,keepdims=True)
            eig=np.linalg.eigvalsh(np.einsum('nki,nkj->nij',patches,patches))
            degenerate=float(np.mean(eig[:,1]<=np.maximum(eig[:,2],1e-12)*1e-8))
            if degenerate>.01:raise ValueError('D2法線の面近傍が退化。D2を捏造せず入力を別途検討する')
            if not _ply_module().write_ply(str(self.folder/'normals.ply'),[xyz,normal],['x','y','z','nx','ny','nz']):raise RuntimeError('法線保存失敗')
            save_json(self.folder/'normal_method.json',dict(method=kind,degenerate_sample_fraction=degenerate,sha256=sha256(self.folder/'normals.ply')))
        return xyz

    def grid(self,xyz,voxel):
        origin=np.asarray(self.entry['origin'],float)
        points=np.asarray(xyz,float)-origin;voxel=float(voxel)
        if not np.isfinite(points).all() or not np.isfinite(voxel) or voxel<=0:raise ValueError('不正な物理座標/量子化幅')
        # 旧8iの整数経路は厳密維持し、実数座標は最初に整数へ丸めず一度だけ量子化する。
        if np.array_equal(points,np.rint(points)) and (points>=0).all():return quantize_original(points,voxel)
        grid=np.rint(points/voxel)
        if (grid<0).any() or (grid>np.iinfo(np.int32).max).any():raise ValueError('原点/scaleがNative int32範囲と不整合')
        _,indices=np.unique(grid,axis=0,return_index=True)
        return grid[np.sort(indices)].astype(np.int64)

    def quality(self,decoded,folder):
        folder=Path(folder)
        if folder.exists():
            import json
            try:
                status=json.loads((folder/'pc_error.status.json').read_text())
                if status.get('returncode')==0:return parse_pc_error((folder/'pc_error.stdout.txt').read_text())
            except (FileNotFoundError,json.JSONDecodeError,ValueError):pass
            from experiments.route8.recovery import archive
            archive(folder)
        folder.mkdir(parents=True,exist_ok=False)
        if self.canonical is None:
            result=evaluate(self.folder/'GT.ply',decoded,folder,METRIC,self.entry['peak'],str(self.folder/'normals.ply'))
            import json
            self.canonical=json.loads((folder/'pc_error.command.json').read_text());return result
        from utils.bdrate.io import run_command
        cmd=[('--fileB='+str(decoded)) if v.startswith('--fileB=') else v for v in self.canonical]
        run_command(cmd,folder,'pc_error',3600);output=(folder/'pc_error.stdout.txt').read_text()
        if 'requested neighbors could not be found' in output.lower():raise ValueError('MPEG近傍不成立')
        return parse_pc_error(output)

def physical_record(actual,entry,folder):
    """一様量子化の原点を既存side形式で伝達する。未使用の別streamは総bitsへ混ぜない。"""
    origin=np.asarray(entry['origin'],float)
    if np.array_equal(origin,np.zeros(3)):return actual
    import json
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    raw=Path(actual['streams'][1]).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
    h=list(struct.unpack(fmt,raw[:size]));previous_origin=np.asarray(h[4:7]);h[4:7]=(previous_origin+origin/h[3]).tolist()
    side=folder/'physical_geometry.side.bin'
    if not side.exists():side.write_bytes(struct.pack(fmt,*h)+raw[size:])
    source=read_vertices(actual['decoded_path'])[0];grid=np.rint(source/h[3]-previous_origin)
    if not np.array_equal(source,(grid+previous_origin)*h[3]):raise ValueError('元復号座標が宣言したNative格子に一致しない')
    # Native decoderと同じ演算順序にし、非二進分数の原点でも丸め差を生まない。
    points=(grid+np.asarray(h[4:7]))*h[3];decoded=folder/'physical_decoded.ply'
    if not decoded.exists():write_geometry(decoded,points)
    return dict(actual,streams=[actual['streams'][0],str(side)],decoded_path=str(decoded),
        bits=8*(Path(actual['streams'][0]).stat().st_size+side.stat().st_size),serialized_physical_origin=origin.tolist())

class PointCloudDataset:
    """torch DataLoaderでも利用できる遅延Reader。大きな点群を全件RAMへ保持しない。"""
    def __init__(self,records):self.records=list(records)
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        record=self.records[index]
        if sha256(record['source'])!=record['source_sha256']:raise ValueError('Dataset入力が変更された')
        xyz,vertices=read_vertices(record['source'])
        return dict(metadata=record,coordinates=xyz,attributes=vertices)

def point_loader(records):
    from torch.utils.data import DataLoader
    return DataLoader(PointCloudDataset(records),batch_size=1,shuffle=False,num_workers=0,collate_fn=lambda items:items[0])
