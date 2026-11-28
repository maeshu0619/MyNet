"""Route-4 directory entry. Delegate every forward to the unchanged route-1 worker."""
import csv
import datetime
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid


def run_grid_inference(args):
    from ..data.dataset import PlyDirDataset
    from utils.bdrate.grid_route import without_switches
    from utils.bdrate.runner import _network_output
    from utils.bdrate.io import read_vertices,save_json,sha256
    if not Path(args.ckpt).is_file():raise FileNotFoundError('Route 4 checkpoint: '+str(args.ckpt))
    if args.route4_threads<1 or args.route4_timeout<=0:raise ValueError('Invalid Route 4 threads/timeout')
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
    root=(Path(args.save_ply_dir) if args._route4_explicit_output else
        Path(args.log_root)/now.strftime('%Y%m%d')/'MyNetwork_test_Route4'/(now.strftime('%H%M%S')+'_'+uuid.uuid4().hex[:8])).resolve()
    root.mkdir(parents=True,exist_ok=False)
    profile=Path(args.output_log) if args._route4_explicit_profile else root/'profile.csv'
    profile.parent.mkdir(parents=True,exist_ok=True)
    # The isolated test.py process owns its IO and uses the same checkpoint.
    owned={'--trainORtest','--ckpt','--checkpoint','--input_dir_test','--data_dir','--save_ply_dir',
        '--save_test_ply','--save_output_points','--output_dir','--output_log','--log_root','--max_test_samples',
        '--compression','--compress','--dataname','--test_inference_mode','--use_uniform_noise',
        '--use_amp','--use_tf32','--num_workers','--sparsepcgc_python',
        '--route4_model_date','--route4_model_time','--route4_model_name','--model-date','--model-time','--model-name',
        '--model_date','--model_time','--model_name',
        '--route4_voxel_size','--route4_threads','--route4_timeout'}
    forwarded=without_switches(sys.argv[1:],owned)
    python=str(getattr(args,'sparsepcgc_python','')).strip()
    if not python:python=str(Path.home()/'miniconda3/envs/sparsepcgc/bin/python')
    config=SimpleNamespace(grid_route4=True,network_dataset=args.dataname,network_codec='SparsePCGC',
        network_extra_args=forwarded,sparse_python=python,sp_native_bit_depth=args.sparsepcgc_native_bit_depth,
        network_python=sys.executable,threads=args.route4_threads,timeout=args.route4_timeout)
    dataset=PlyDirDataset(args,args.input_dir_test)
    files=dataset.files[:args.max_test_samples] if args.max_test_samples>0 else dataset.files
    if not files:raise ValueError('Route 4 has no selected input clouds')
    save_json(root/'configuration.json',dict(route=4,checkpoint=args.ckpt,checkpoint_sha256=sha256(args.ckpt),
        model_date=args.pretrained_date,model_time=args.pretrained_time,model_name=args.model_name,
        dataset=args.dataname,files=files,voxel_size=args.route4_voxel_size,
        scale_ae=args.sparsepcgc_scale_ae,scale_sr=args.sparsepcgc_scale_sr,
        role='inference only, no model selection/training/BD measurement',profile=str(profile)))
    columns=['input_path','output_path','model_name','voxel_size','original_points','output_points']
    with profile.open('x',newline='') as handle:
        table=csv.DictWriter(handle,fieldnames=columns);table.writeheader()
        for i,file in enumerate(files):
            point=dict(voxel_size=args.route4_voxel_size,scale_ae=args.sparsepcgc_scale_ae,scale_sr=args.sparsepcgc_scale_sr)
            output=_network_output(config,Path(file).resolve(),root/('cloud_%04d'%i),args.ckpt,point=point)
            table.writerow(dict(input_path=file,output_path=str(output),model_name=Path(args.ckpt).stem,
                voxel_size=args.route4_voxel_size,original_points=len(read_vertices(file)[0]),output_points=len(read_vertices(output)[0])))
            handle.flush();print('Route 4 inference %d/%d: %s'%(i+1,len(files),output),flush=True)
    save_json(root/'completed.json',dict(route=4,inferences=len(files),training=False,bd_measured=False))
    print('Route 4 outputs: '+str(root),flush=True)
    print('For Actual decode/PSNR/BD-rate use python test_BDrate.py --test_route 4',flush=True)
    return root
