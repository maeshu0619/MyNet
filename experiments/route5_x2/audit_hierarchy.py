"""保存済みGT観測とNativeのSR保存数・符号化X2を独立照合する。Actual再実行なし。"""
import argparse
import csv
import json
from pathlib import Path
import struct
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import read_vertices,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);seen=set();rows=[]
    for root in args.roots:
        for path in sorted((root/'observations').glob('*/frame.json')):
            frame=json.loads(path.read_text())
            if frame['identity']in seen:continue
            seen.add(frame['identity']);coords=np.unique(read_vertices(frame['grid'])[0].astype(np.int64),axis=0)
            n0=len(coords);x1=np.unique(coords//2,axis=0);x2=np.unique(x1//2,axis=0)
            raw=Path(frame['actual']['streams'][1]).read_bytes();header=struct.unpack('<8sBId3dIQ',raw[:57])
            counts=np.frombuffer(raw[57:57+8*header[-2]],dtype='<u8').tolist()
            with np.load(frame['actual']['native_context'])as z:
                actual=np.unique(z['coords'][z['occupied'].astype(bool)],axis=0)
            row=dict(source=frame['source'],N0=n0,N1=len(x1),N2=len(x2),native_N0=counts[0],native_N1=counts[1],
                X2_coordinate_set_equal=np.array_equal(x2,actual),SR_counts_equal=counts==[n0,len(x1)],AE=header[1],SR=header[2],voxel_size=header[3])
            if not row['X2_coordinate_set_equal']or not row['SR_counts_equal']or(header[1],header[2],header[3])!=(0,2,1.):raise ValueError(row)
            rows.append(row)
    with(args.output/'alignment.csv').open('x')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(args.output/'verified.json',dict(unique_GT_observations=len(rows),all_equal=True,new_Actual_encodes=0,rows=rows))
    print('Native X0/X1 count and X2 set alignment passed:',len(rows),flush=True)


if __name__=='__main__':main()
