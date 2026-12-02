"""実行済み初回更新を厳密再構成する。別方策への教師転用・新規Actualは行わない。"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.utils.training.route5_x2_training import fresh
from models.utils.training.route5_x2_runtime import FrameStore,load_state,save_state
from models.utils.pointcloud.route5_x2_actions import synthesize
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import write_geometry,sha256,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse',type=Path,nargs='*',default=[]);args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    d=torch.load(args.run/'checkpoint_000000.pth',map_location='cpu');config=d['config'];model,learner,generator=fresh(config)
    load_state(args.run/'checkpoint_000000.pth',model,learner,generator)
    codec=SimpleNamespace(fingerprint=config['native_weights'],settings=default_settings())
    store=FrameStore(root/'frames',model,codec,[args.run/'frames']+args.reuse);frame=store.get(d['split']['train'][0])
    record=json.loads((args.run/'step_000001/update.json').read_text());teacher=record['views'][0]
    seed=int(torch.randint(0,2**31-1,(1,),generator=generator));encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
    a=model.act_x2(encoded,frame['universe'],generator,seed,config['max_ratio']);points,ops=synthesize(frame['universe'],a['events'],a['selected'],a['budget'])
    mine=root/'MINE.ply';write_geometry(mine,np.unique(points.numpy(),axis=0))
    if ops!=teacher['operations']or sha256(mine)!=teacher['MINE_input_sha256']or float(a['log_probability'].detach())!=teacher['log_probability']:
        raise ValueError('過去のon-policy入力/選択確率と不一致。復元を中止する')
    metrics,unused=learner.update([a],[teacher],frame['identity'])
    if metrics!=record['learning']:raise ValueError('勾配/更新統計と不一致')
    save_state(root/'checkpoint_000001.pth',model,learner,generator,config,d['split']);save_json(root/'recovered_update.json',record)
    save_json(root/'verified.json',dict(source=str(args.run/'step_000001/update.json'),log_probability_equal=True,
        edited_input_hash_equal=True,operations_equal=True,all_gradient_and_update_statistics_equal=True,new_Actual_encodes=0,recovered_completed_optimizer_steps=1))
    mine.unlink();print('Exact first-update recovery verified; no Actual re-encode',flush=True)


if __name__=='__main__':main()
