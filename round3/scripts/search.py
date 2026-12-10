"""Bounded pre-registered screening and development/validation; never heldout."""
import json
from round3 import ROOT
from round3.configs.methods import method,MODES,mode_of
from round3.bench.evaluate import evaluate,cases,verify
from round3.bench.reference_cache import reference
from round3.gpu.runner import GPU

def position_ok(r):
    return r['status']=='KEEP_ACCURACY_POSITION' and r['outside_leakage'].get('max',0)==0 and not r['fallback'] and not r['step_failure']

def main():
    verify();gpu=GPU();screen=[];standard=[]
    for mode in MODES:
        for event in [-1,1,3]:
            for alpha in [.05,.1,.2]:
                r=evaluate(method(mode),alpha,event,suite='quick',structural=False,gpu=gpu);screen.append(r)
                (ROOT/'experiments/screen.json').write_text(json.dumps(screen,indent=2))
    promoted=[]
    for mode in MODES:
        for event in [-1,1,3]:
            passing=[r for r in screen if mode_of(r['kernel'])==mode and r['events']==event and position_ok(r)]
            if passing:
                alphas=sorted(set([min(r['alpha'] for r in passing),max(r['alpha'] for r in passing)]))
                promoted.extend((mode,event,a) for a in alphas)
        if (mode,-1,.1) not in promoted:promoted.append((mode,-1,.1))
    (ROOT/'experiments/promotion.json').write_text(json.dumps(dict(rule='Minimum and maximum quick-passing alpha per precision/event; always strong .1 naive control. Position screening only.',configs=promoted),indent=2))
    for family in ['quintic','bernstein']:
        for split in ['development','validation']:
            c,_,_=cases('standard',split);_,meta=reference(c,method('mixed',family),workers=16);print('Reference',family,split,meta,flush=True)
        for mode,event,alpha in promoted:
            if family=='bernstein':
                qualified=any(r['kernel']['family']=='quintic' and mode_of(r['kernel'])==mode and r['events']==event and r['alpha']==alpha and position_ok(r) for r in standard)
                if not qualified and not(event==-1 and alpha==.1):continue
            for split in ['development','validation']:
                r=evaluate(method(mode,family),alpha,event,suite='standard',split=split,gpu=gpu);standard.append(r)
                (ROOT/'experiments/numerical_index.json').write_text(json.dumps(standard,indent=2))
    (ROOT/'experiments/search_complete.json').write_text(json.dumps(dict(complete=True,quick=len(screen),standard=len(standard),heldout_used=False),indent=2))
    print('Bounded development/validation search complete',flush=True)

if __name__=='__main__':main()
