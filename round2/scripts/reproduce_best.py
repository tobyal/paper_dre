import argparse,json
from round2 import ROOT
from round2.bench.evaluate import evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['smoke','quick','standard'],default='standard');p.add_argument('--split',choices=['development','validation'],default='validation');a=p.parse_args()
    s=json.loads((ROOT/'experiments/final_selection.json').read_text())
    r=evaluate(s['kernel'],s['alpha'],s['events'],s['solver'],s['backend'],a.suite,a.split)
    print(json.dumps(dict(run_id=r['run_id'],position_status=r['status'],error=r['error_solver']),indent=2))

if __name__=='__main__':main()
