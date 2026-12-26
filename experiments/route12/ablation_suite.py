"""Independent short CPU Actual controls; never promotes a model."""
import argparse,json,subprocess,sys
from pathlib import Path

CASES={
 'A':['--learn','none','--exploration','0'],
 'B':['--learn','none'],
 'C':['--learn','first'],
 'D':['--learn','second'],
 'E':['--learn','joint','--update-design','inherited','--schedule-steps','3','--clip-mode','stage','--basic-weight','.75'],
 'F':['--learn','joint','--clip-mode','stage','--basic-weight','.75'],
 'G':['--learn','joint','--clip-mode','module','--basic-weight','0'],
 'W75':['--learn','joint','--basic-weight','.75'],
 'W50':['--learn','joint','--basic-weight','.5'],
 'W25':['--learn','joint','--basic-weight','.25']}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
 p.add_argument('--cases',nargs='+',choices=list(CASES),default=['A','B','C','D','E','F','G'])
 p.add_argument('--reuse-run',type=Path,action='append',default=[]);p.add_argument('--seed',type=int,default=247)
 p.add_argument('--list',action='store_true');a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
 commands={}
 for case in a.cases:
  root=a.root/case
  cmd=[sys.executable,'-B','train.py','--test_route','12','--shared-policy','--cpu-diagnostic','--run-root',str(root),
       '--episodes','2','--steps-per-episode','2','--series','loot','david','--train-widths','3',
       '--observer-every','1','--observer-lr-scale','.1','--validate-every','0','--budget','80','--seed',str(a.seed),*CASES[case]]
  for reuse in a.reuse_run:cmd+=['--reuse-run',str(reuse)]
  commands[case]=cmd
 (a.root/'commands.json').write_text(json.dumps(commands,indent=2))
 if a.list:print(json.dumps(commands,indent=2));return
 for case,cmd in commands.items():
  if (a.root/case/'config.json').exists():raise FileExistsError('Do not overwrite an existing case: '+case)
  print('ABLATION '+case,flush=True)
  with (a.root/(case+'.log')).open('x') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':main()
