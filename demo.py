"""Explore fixed review queues from saved aggregate results without training."""
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', choices=['reference','linux'],default='linux')
    parser.add_argument('--capacity',type=float,choices=[.5,1,2,5,10,20],default=5,help='percent')
    parser.add_argument('--sensitivity',type=float,default=.8)
    parser.add_argument('--cost',type=float,default=.02)
    args = parser.parse_args()
    if not 0 <= args.sensitivity <= 1 or not 0 <= args.cost < float('inf'):
        parser.error('Use sensitivity in [0,1] and a finite nonnegative cost.')
    r = json.loads((Path(__file__).parent/'results'/args.run/'results.json').read_text())
    print(f'{args.run} | review {args.capacity:g}% | sensitivity {args.sensitivity:g} | unit cost {args.cost:g}')
    print('Policy         Reviews   Expected recall   Expected missed   Total cost')
    for name, rows in r['strategies'].items():
        x = next(m for m in rows if m['capacity_ratio']==args.capacity/100)
        found = args.sensitivity*x['fraud_deferred']
        missed = x['n_fraud']-found
        print(f"{name:14} {x['k']:7d} {found/x['n_fraud']:17.1%} {missed:17.1f} {missed+args.cost*x['k']:12.1f}")

if __name__ == '__main__':
    main()
