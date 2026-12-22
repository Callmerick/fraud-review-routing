"""Check Tables 3–6 against the article at printed precision, with no ML dependencies."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Rows transcribed from Lu & Chen (2026) in the order printed.
PAPER = {
  3:[[66.7,7.4,10.4,36,100,96.8],[69.6,11.9,13.3,32.8,95.2,93.6],
     [69.6,15.6,17.8,32.8,91.2,88.8],[71.1,23.7,23,31.2,82.4,83.2],
     [73.3,30.4,33.3,28.8,75.2,72],[78.5,33.3,55.6,23.2,72,48]],
  4:[[116.6,167.8,168.6,26,1730.5],[244.8,296,296.8,26,4293.8],
     [458.4,509.6,510.4,26,8565.9],[885.6,936.8,937.6,26,17110.2],
     [2167.2,2218.4,2219.2,26,42743.1]],
  5:[[71.1,96,71.9],[29.6,40,78.1],[23.7,32,76.1],[17,23,70.4],[8.9,12,54.7]],
  6:[[53.3,17.8,17.2,60],[62.2,20.7,20.1,70],[71.1,23.7,23,80],[80,26.7,25.8,90]]
}
KEYS = ('S1_threshold','S2_two_dim','S3_ldt')
COLS = {3:'S1_recall_pct S2_recall_pct S3_recall_pct S1_missed S2_missed S3_missed',
        4:'S1_cost S2_cost S3_cost model_cost human_cost',
        5:'recall_pct deferred_frauds amount_capture_pct',
        6:'S1_recall_pct S2_recall_pct S3_recall_pct human_recall_pct'}

def extract(r):
    s = [{x['capacity_ratio']:x for x in r['strategies'][k]} for k in KEYS]
    for c in [.005,.01,.02,.05,.1,.2]:
        yield 3,c,[100*x[c]['recall'] for x in s]+[x[c]['missed'] for x in s]
    for c in [.02,.05,.1,.2,.5]:
        yield 4,c,[r['cost_sensitivity']['curves'][k]['costs'][str(c)]
                   for k in (*KEYS,'pure_model','pure_human')]
    weights = {x['w']:x for x in r['robustness']['w_sweep']}
    for w in [0,.25,.5,.75,1]:
        x = weights[w]
        yield 5,w,[100*x['recall'],x['fraud_deferred'],100*x['amount_capture_rate']]
    for a in [.6,.7,.8,.9]:
        yield 6,a,[100*a*x[.05]['fraud_deferred']/r['dataset']['n_fraud_test'] for x in s]+[100*a]

def compare(folder):
    rows = []
    counts = {t:0 for t in PAPER}
    for t,key,values in extract(json.loads((folder/'results.json').read_text())):
        printed = PAPER[t][counts[t]]
        counts[t] += 1
        for name,p,v in zip(COLS[t].split(),printed,values,strict=True):
            v = round(v,1)
            rows.append([t,key,name,p,v,round(v-p,1),v==p])
    return rows

if __name__ == '__main__':
    folder = ROOT/(sys.argv[1] if len(sys.argv)>1 else 'results/linux')
    rows = compare(folder)
    for t in PAPER:
        flags = [x[-1] for x in rows if x[0]==t]
        print(f'Table {t}: {sum(flags)}/{len(flags)} cells agree')
    if folder.resolve() == (ROOT/'output').resolve():
        with (folder/'comparison.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['table','row_parameter','metric','paper','rerun','delta','matches'])
            writer.writerows(rows)
