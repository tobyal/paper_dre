import json
from round2 import ROOT
from round2.kernels.spec import spec,signature
from round2.gpu.runner import GPU
from round2.bench.evaluate import evaluate,behavior

def main():
    gpu=GPU();results=[]
    for family in ['quintic','wendland','cubic','septic']:
        for alpha in [.05,.1,.2,.4]:
            # C02 models failed the frozen design-improvement screen. Cubic
            # variational qualification also exceeded the bounded reference
            # budget; retain position evidence, do not claim structural passage.
            results.append(evaluate(spec(family),alpha,gpu=gpu,structural=family not in ('cubic','septic')))
    # Bounded solver ablations on C1, same model, same input and independent reference.
    for events in [-1,0,1]:results.append(evaluate(spec(),.1,events,gpu=gpu))
    for alpha in [.05,.1,.2]:results.append(evaluate(spec(),alpha,events=-1,solver=1,gpu=gpu))
    design=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel']
    models=[spec(),spec('wendland')]
    if signature(design)!=signature(spec()):
        models.append(design)
        for alpha in [.05,.1,.2,.4]:results.append(evaluate(design,alpha,gpu=gpu))
    for s in models:
        for split in ['development','validation']:
            # Strong baseline, both arithmetic precisions, and two event variants.
            results.append(evaluate(s,.1,events=-1,suite='standard',split=split,gpu=gpu))
            results.append(evaluate(s,.1,events=2,suite='standard',split=split,gpu=gpu))
            results.append(evaluate(s,.1,events=2,backend='cpu64',suite='standard',split=split))
        behavior(s)
    (ROOT/'experiments/numerical_index.json').write_text(json.dumps([r['run_id'] for r in results],indent=2))

if __name__=='__main__':main()
