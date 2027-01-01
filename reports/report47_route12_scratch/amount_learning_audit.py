"""Fixed-epsilon Amount-bin marginals, using saved BROAD-policy greedy logits.

The exploration coin is shared across operations, so these marginals must NOT
be multiplied to claim a joint trace/Plan probability. Legality comes later.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def softmax(values, temperature):
    z = [v / temperature for v in values]
    m = max(z)
    p = [math.exp(v-m) for v in z]
    return [v/sum(p) for v in p]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--epsilon', type=float, default=.6)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if not (0<=a.epsilon<=1 and a.temperature>0):
        parser.error('Invalid probability/temperature')
    receipt = json.loads((a.initial.parent/'fresh_initialization.json').read_text())
    if 'no initial-policy quadratic locality prior' not in receipt.get('amount_mode', ''):
        parser.error('This audit is only valid for broad_amount.py, with zero stochastic locality prior')
    initial = json.loads(a.initial.read_text())['points']
    final = json.loads(a.evaluation.read_text())['points']
    if len(initial)!=9 or len(final)!=9:
        raise ValueError('Need the same complete nine-point input curve')
    rows = []
    for x,y in zip(initial,final):
        if x['q']!=y['q']:
            raise ValueError('Input widths differ')
        for op in ('Add','Prune','Adjust'):
            before,after = x['observer_amount'][op],y['observer_amount'][op]
            p0,p1 = softmax(before['logits'],a.temperature),softmax(after['logits'],a.temperature)
            k = after['index']
            rows.append(dict(q=x['q'],operation=op,initial_greedy_bin=before['index'],learned_greedy_bin=k,
                greedy_bin_changed=k!=before['index'],
                initial_conditional_probability=p0[k],learned_conditional_probability=p1[k],
                initial_same_epsilon_probability=(1-a.epsilon)*int(before['index']==k)+a.epsilon*p0[k],
                learned_same_epsilon_probability=(1-a.epsilon)+a.epsilon*p1[k]))
    result = dict(epsilon_held_fixed=a.epsilon,temperature_held_fixed=a.temperature,
        changed_greedy_bins=sum(r['greedy_bin_changed'] for r in rows),
        rows=rows, input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.initial,a.evaluation]},
        formula='P(bin=k)=(1-epsilon)*1[greedy_bin=k]+epsilon*softmax(logits/temperature)[k]',
        scope='Per-operation Amount-bin event on the same raw input/width, before Where/conflict/legality. '
        'Not a joint three-operation or final Plan probability; does not prove isolated causal BD gain of Amount. '
        'Same epsilon/temperature at both checkpoints separates weight effects from schedule decay.')
    with a.output.open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(dict(changed_greedy_bins=result['changed_greedy_bins'],events=len(rows),first_example=rows[0]),indent=2))


if __name__=='__main__':
    main()
