"""Protection, source ledger, documentation CLI syntax and image audit; no training."""
import sys,json,hashlib,csv,re,shlex,subprocess,collections
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from experiments.route12.bd_run import source_manifest,parser
from experiments.route12.joint_run import ORIGINAL
from utils.bdrate.io import sha256
from PIL import Image
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
current=source_manifest();current['initial_checkpoint']=sha256(ORIGINAL)
(O/'final_source_hashes.json').write_text(json.dumps(current,indent=2))
legacy_expected=json.loads(Path('reports/report38_route12/final_source_hashes.json').read_text())
legacy={k:sha256(k)==v for k,v in legacy_expected.items()}
before=json.loads((O/'before_hashes.json').read_text())
tracked={k:sha256(k)==before[k] for k in ['experiments/route12/run.py','experiments/route12/planning_input.py']}
lineage=json.loads(Path('reports/thesis_audit_20261228/phase3/checkpoint_lineage_metadata.json').read_text());expected={r['path']:r['sha256'] for r in lineage}
protected=json.loads(Path('reports/report41_route12_bd/protection_final.json').read_text())['checkpoints'];checks=[]
for record in protected:
 path=record['path'];checks.append(dict(path=path,expected_sha256=expected.get(path),actual_sha256=sha256(path),equal=sha256(path)==expected[path] if path in expected else None))
checks.append(dict(path=str(ORIGINAL),expected_sha256=json.loads((B/'report42_compare_A_8_v2/sources.json').read_text())['initial_checkpoint'],actual_sha256=sha256(ORIGINAL),equal=sha256(ORIGINAL)==json.loads((B/'report42_compare_A_8_v2/sources.json').read_text())['initial_checkpoint']))
after=subprocess.check_output(['git','diff','--binary']);(O/'git_diff_after.patch').write_bytes(after)
status=subprocess.check_output(['git','status','--short']);(O/'git_status_after.txt').write_bytes(status)
tracked_diff_identical=after==(O/'git_diff_before.patch').read_bytes()
ledger=[]
names=['report42_compare_A_8_v2','report42_compare_B_8_v2','report42_compare_C_8_v2','report42_continuous2_fusion_v2','report42_hybrid18_final','report42_hybrid18_current','report42_preview_pair_producer','report42_preview_pair_consumer','report42_auto10','report42_current_cont2','report42_current_split2']
for name in names:
 f=B/name/'sources.json'
 if not f.exists():continue
 old=json.loads(f.read_text());changed=[k for k,v in old.items() if k in current and current[k]!=v];added=[k for k in current if k not in old]
 ledger.append(dict(run=str(B/name),source_tree_sha256=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest(),changed_from_final=changed,final_files_absent_in_run=added,configuration=str(B/name/'config.json')))
(O/'revision_ledger.json').write_text(json.dumps(ledger,indent=2))
images=[]
for folder in [O/'figures']+[B/name for name in names if 'hybrid18' not in name]:
 for p in folder.glob('*.png'):
  with Image.open(p) as im:im.verify()
  images.append(str(p))
rows=list(csv.DictReader((O/'02_issue_plan.csv').open()));ids={r['指摘番号'] for r in rows};assert ids=={f'C{i}' for i in range(1,18)}|{f'No.{i}' for i in range(1,81)}
commands=[];shell=[]
text=Path('experiments/route12/BD_FORMAL_README.md').read_text()
for block in re.findall(r'```bash\n(.*?)```',text,re.S):
 logical=''
 for line in block.splitlines():
  line=line.strip()
  if not line or line.startswith('#'):continue
  logical+=line[:-1]+' ' if line.endswith('\\') else line
  if line.endswith('\\'):continue
  tokens=shlex.split(logical);logical=''
  if 'train.py' not in tokens:continue
  args=tokens[tokens.index('train.py')+1:];i=args.index('--test_route');assert args[i+1]=='12';del args[i:i+2]
  args.remove('--bd-curve-policy') # The Route12 dispatcher consumes this selector.
  opts=parser().parse_args(args);commands.append(dict(mode=opts.mode,run_root=str(opts.run_root),arguments=args,cli_parse_passed=True,end_to_end_for_this_literal_template=False))
  shell.append(shlex.join(tokens))
file=O/'commands_checked.sh';file.write_text('#!/bin/bash\n# Syntax check only. NO-GO; do not execute without authorization.\n'+ '\n'.join(shell)+'\n')
subprocess.run(['bash','-n',str(file)],check=True)
(O/'cli_syntax_check.json').write_text(json.dumps(commands,indent=2))
result=dict(legacy_joint_sources=legacy,user_tracked_files=tracked,tracked_git_diff_unchanged=tracked_diff_identical,checkpoints=checks,pngs_verified=len(images),issue_count=len(rows),issue_ids_exact=True,cli_templates_parsed=len(commands),bash_syntax=True,
 source_current_training_roots_match=all(json.loads((B/n/'sources.json').read_text())==current for n in ('report42_current_cont2','report42_current_split2')))
(O/'protection_final.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ['checkpoints','legacy_joint_sources']});print('checkpoint hashes',sum(c['equal'] is True for c in checks),'/',len(checks),'legacy',all(legacy.values()))
