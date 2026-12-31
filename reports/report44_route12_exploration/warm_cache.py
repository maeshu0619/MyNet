"""Import only missing, fully verified CPU physical rows into a NEW local cache.

No model output/learned feature is imported; no existing file is overwritten.
Skip any destination directory already present, including in-flight encodes.
"""
import argparse,json,hashlib,os,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route9.fast_environment import digest
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_count_joint.collect import signature

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',type=Path,required=True);p.add_argument('--source',type=Path,action='append',required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
 if a.receipt.exists():p.error('Use a new receipt')
 contract='7fd3e06761030276894be046c832d00a88b6d5feff11b73da7035033167ffffb'
 counts=collections.Counter();receipts=[]
 for root in a.source:
  parent=root/'actual_cache'/contract
  if not parent.exists():continue
  for src in parent.glob('*/*/*/*/row.json'):
   relative=src.relative_to(root/'actual_cache');dest=a.target/'actual_cache'/relative
   if dest.parent.exists():counts['existing_directory_skipped']+=1;continue
   try:
    row=json.loads(src.read_text());parts=relative.parts
    if row['native_contract']!=contract or float(parts[2])!=row['voxel_size'] or row['quality_contract']!=parts[4]:raise ValueError('Contract mismatch')
    if digest(get_grid(row))!=parts[3]:raise ValueError('Integer codec-input mismatch')
    signature(row)
    if row['bits']!=sum(8*Path(s).stat().st_size for s in row['actual']['streams']):raise ValueError('Physical bytes mismatch')
    if not Path(row['actual']['decoded_path']).is_file():raise ValueError('Missing reconstruction')
    dest.parent.mkdir(parents=True,exist_ok=False)
    pending=dest.parent/('.report44_'+str(os.getpid())+'.tmp')
    pending.write_text(json.dumps(row))
    try:os.link(pending,dest) # Exclusive publication of complete JSON, no replace.
    finally:pending.unlink()
    receipts.append(dict(source=str(src),destination=str(dest),sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    counts['imported']+=1
   except FileExistsError:counts['race_skipped']+=1
   except (KeyError,ValueError,OSError):counts['unusable_skipped']+=1
 a.receipt.write_text(json.dumps(dict(counts=counts,rows=receipts,scope='CPU physical values only; original files and existing target directories untouched'),indent=2));print(counts)

if __name__=='__main__':main()
