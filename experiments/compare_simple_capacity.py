"""Finite Actual capacity comparison. Hand-chosen profiles are NOT learned results."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frame',default='/data/maejima/data/ground/8i/longdress/longdress_vox10_1051.ply')
    p.add_argument('--checkpoint',default='')
    p.add_argument('--seed',type=int,default=21)
    p.add_argument('--layouts',nargs='+',default=['uniform','balanced_native'])
    p.add_argument('--profiles',nargs='+')
    p.add_argument('--cache-root',type=Path)
    p.add_argument('--native-root',type=Path)
    opt=p.parse_args();opt.out.mkdir(exist_ok=False,parents=True)
    from models.utils.config.args import parse_pugan_args
    from models.utils.training.simple_codec_context import SimpleCodecContext
    from models.utils.training.compression_conditions import set_condition,SPARSE_CONDITIONS,condition
    from models.utils.pointcloud.simple_voxel_observation import build_observation,state_features
    from models.utils.pointcloud.simple_voxel_execution import execute
    from models.utils.data.dataset import load_ply
    from models.utils.loss.exact_geometry_reference import ExactGeometryReference
    from models.modules.simple_conditional_policy import SimpleConditionalVoxelPolicy
    from utils.bdrate.curves import bd_rate
    from utils.bdrate.io import json_safe
    sys.argv=['capacity','--test_route','3','--seed',str(opt.seed),'--mail_notify','false',
        '--simple_amount_mode','gaussian','--simple_quality_features','none',
        '--simple_where_prior','neutral','--simple_where_transform','tanh',
        '--log_root',str(opt.out/'logs'),'--out_path',str(opt.out/'checkpoints'),
        '--simple_cache_dir',str(opt.cache_root or opt.out/'cache'),'--heuristic_guidance_online_cache_dir',str(opt.native_root or opt.out/'native'),
        '--sparsepcgc_tmp_dir',str(opt.out/'tmp')]
    parser=argparse.ArgumentParser();parser.add_argument('--trainORtest',default='train')
    args=parse_pugan_args(parser,'20261128','capacity')
    xyz=load_ply(opt.frame,return_color=False);grid=np.unique(np.rint(xyz).astype(np.int64),axis=0)
    points=torch.from_numpy(xyz.T.copy()).unsqueeze(0)
    reference=ExactGeometryReference(xyz)
    frozen=None
    if opt.checkpoint:
        frozen=SimpleConditionalVoxelPolicy(args).eval()
        frozen.load_state_dict(torch.load(opt.checkpoint,map_location='cpu')['model_state_dict'],strict=True)
    profiles=[('small_joint',[.0005,.0005,.00025]),('joint',[.002,.004,.002]),
              ('add',[.002,0.,0.]),('prune',[0.,.002,0.]),('adjust',[0.,0.,.002])]
    if opt.profiles:profiles=[p for p in profiles if p[0] in opt.profiles]
    rows=[];codec=SimpleCodecContext(args)
    try:
        for ae,sr in SPARSE_CONDITIONS:
            set_condition(args,dict(scale_ae=ae,scale_sr=sr,voxel_size=1.))
            codec.prepare(points,opt.frame);baseline=dict(codec.current_baseline)
            for layout in opt.layouts:
                start=time.perf_counter();obs=build_observation(grid,args._autonomous_native_context_path,args.simple_candidate_limit,opt.seed,layout)
                coverage={op:dict(n=len(obs[op+'_src']),positive=int((obs[op+'_features'][:,1]>0).sum()),
                    strong_positive=int((obs[op+'_features'][:,1]>.5).sum())) for op in ('Add','Prune','Adjust')}
                panel=[(name,ratios,None) for name,ratios in profiles]
                if frozen is not None:
                    state,c=state_features(obs,args,baseline['bit'])
                    with torch.no_grad():learned=frozen.distribution(state,c)[0].mean[0].numpy()
                    panel+=[('learned_where_reset_amount',[.002,.004,.002],learned)]
                for name,ratios,learned in panel:
                    latent=np.zeros(51)
                    latent[:3]=[np.log(r/(.03-r)) if r>0 else -100. for r in ratios]
                    if learned is None:latent[3:].reshape(3,16)[:,1]=1.
                    else:latent[3:]=learned[3:]
                    edited,audit=execute(obs,latent,.03)
                    mine=codec.encode_edited(torch.from_numpy(edited.T.copy()).float())
                    quality=reference.measure(edited,workers=2)
                    row=dict(frame=opt.frame,condition=condition(args),layout=layout,profile=name,
                        label='finite hand-chosen Actual probe, not learned inference or test performance',
                        baseline=baseline,mine=mine,actual=100.*(mine['bit']/baseline['bit']-1.),
                        geometry=quality,action=audit,coverage=coverage,seconds=time.perf_counter()-start)
                    rows.append(row)
                    with (opt.out/'actual.jsonl').open('a') as h:h.write(json.dumps(json_safe(row))+'\n')
                    print(ae,sr,layout,name,'C',row['actual'],'G',quality['chamfer'],flush=True)
    finally:codec.close()
    results=[]
    for layout in opt.layouts:
        for profile in {r['profile'] for r in rows}:
            own=[r for r in rows if r['layout']==layout and r['profile']==profile]
            metrics={m:bd_rate([r['baseline']['bit'] for r in own],
                [r['baseline']['sparsepcgc_decoded_'+m+'_psnr'] for r in own],
                [r['mine']['bit'] for r in own], [r['mine']['sparsepcgc_decoded_'+m+'_psnr'] for r in own]) for m in ('d1','d2')}
            results.append(dict(layout=layout,profile=profile,actual=[r['actual'] for r in own],bd=metrics))
    with (opt.out/'summary.json').open('x') as h:json.dump(json_safe(results),h,indent=2)


if __name__=='__main__':main()
