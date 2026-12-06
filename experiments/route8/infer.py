"""未知データのNetwork単独と少数Actual RDOを明示的に分離する。"""
import argparse,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route8.train import restore
from experiments.route7_distill.train import restore as restore7
from experiments.route8.data import R7
from experiments.route8.evaluate import ranked
from utils.bdrate.io import save_json,sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-size',type=float)
    p.add_argument('--mode',choices=['network','hybrid'],default='network');p.add_argument('--voxel-sizes',type=float,nargs=9)
    p.add_argument('--hybrid-k',type=int,choices=[2,4],default=2)
    p.add_argument('--peak',type=float,required=True);p.add_argument('--dataset',default='custom');p.add_argument('--origin',type=float,nargs=3)
    p.add_argument('--measure-quality',action='store_true');a=p.parse_args()
    if a.output.exists():raise ValueError('既存出力を上書きしない。新しいoutputを指定する')
    e=entry(a.input,a.dataset,a.input.parent.name,'unknown_inference',a.peak)
    if a.origin is not None:e['origin']=a.origin
    if a.mode=='hybrid':
        if not a.voxel_sizes or a.voxel_sizes!=sorted(set(a.voxel_sizes)) or min(a.voxel_sizes)<=0:
            p.error('Hybridは事前に指定した昇順9個の--voxel-sizesが必要')
        from experiments.route8.evaluate import evaluate_frame
        e['voxels']=a.voxel_sizes;a.output.mkdir(parents=True)
        record=dict(entry=e,reuse=None,folder=str(a.output/'frame'))
        result=evaluate_frame(a.output,record,a.checkpoint,a.output/'evaluation',False,a.hybrid_k)
        save_json(a.output/'result.json',dict(mode='hybrid',quality_used_for_selection=True,teacher_search=False,
            results=result['methods']['Route8_Hybrid'],BD=result['BD']['Route8_Hybrid'],
            additional_encode_calls=result['additional_encode_calls'],seconds=result['seconds']))
        print('Route8 Hybrid:',a.output/'result.json');return
    if a.voxel_size is None or a.voxel_size<=0:p.error('Network単独は正の--voxel-sizeが必要')
    e['voxels']=[a.voxel_size]
    frame=Frame(a.output,e,evaluate_quality=a.measure_quality);model,metadata=restore(a.checkpoint);selector,_=restore7(R7/'best_policy.pth')
    try:
        started=time.perf_counter();inp=frame.inputs(a.voxel_size)
        proposals=ranked(model,selector,inp,e,metadata['candidate_mode'])
        save_json(a.output/'decision.json',dict(action=proposals[0],checkpoint_sha256=sha256(a.checkpoint),quality_selection=False,teacher_search=False))
        row=frame.actual(a.voxel_size,proposals[0],allow_repair=metadata.get('kind')!='frozen Route7 initial control')
        if row is None:row=inp['prune'];row=dict(row,legal_realization_fallback=True)
        save_json(a.output/'result.json',dict(entry=e,result=row,actual_calls=frame.calls,seconds=time.perf_counter()-started,
            quality_used_for_selection=False,decoder_inputs=row['actual']['streams']))
        print('Route8 Network:',row['bits'],'bits; streams:',row['actual']['streams'],flush=True)
    finally:frame.close()

if __name__=='__main__':main()
