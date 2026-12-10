"""Immutable selection first, then exactly one untouched numerical holdout."""
import hashlib,json,subprocess
import numpy as np
from round3 import ROOT
from round3.bench.decisions import provisional
from round3.bench.evaluate import evaluate
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution
from round3.render.runner import SequenceGPU
from round3.render.scenes import sequence,points,inverse
from round3.reference.sequences import reference as sequence_reference

def main():
    for name in ['search','profile','sequences','images']:
        assert (ROOT/'experiments'/f'{name}_complete.json').exists(),name
    assert (ROOT/'experiments/profile_application_v2_complete.json').exists()
    cert=json.loads((ROOT/'experiments/reference_certification.json').read_text());assert cert['passed']
    lock=ROOT/'experiments/final_selection.json'
    if not lock.exists():
        choice=provisional();choice.update(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),policy='Selected only from development/validation by preregistered rule; applications and speed are reported as separate limitations, no new holdout selection.',hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['configs/frozen_manifest.json','configs/application_manifest.json','configs/application_driver_manifest_v2.json','configs/application_driver_manifest_v3.json','configs/application_driver_manifest_v4.json','solvers/core.glsl','solvers/runtime.py','gpu/runner.py','scripts/final_evaluate.py']})
        lock.write_text(json.dumps(choice,indent=2))
        subprocess.run(['git','add','round3/experiments/final_selection.json'],check=True);subprocess.run(['git','commit','-m','Lock round3 selection before fresh heldout evaluation'],check=True)
    choice=json.loads(lock.read_text());s=choice['kernel'];a=choice['alpha'];e=choice['events'];c=np.load(ROOT/'data/heldout/cases.npz')['cases']
    _,meta=reference(c,s,workers=16);assert not meta['invalid']
    selected=evaluate(s,a,e,suite='heldout',split='heldout');base=evaluate(s,.1,-1,suite='heldout',split='heldout');same=evaluate(s,a,-1,suite='heldout',split='heldout')
    raw=np.load(ROOT/'experiments/runs'/selected['run_id']/'raw.npz');ids=np.unique(np.r_[np.linspace(0,len(c)-1,132).astype(int),np.argsort(raw['error'])[-16:]])
    tight,tm=reference(c[ids],s,tight=True,workers=16);ref=raw['reference'][ids];err=np.linalg.norm(ref-tight,axis=1)/c[ids,2];np.savez_compressed(ROOT/'experiments/heldout_reference_convergence.npz',cases=c[ids],default=ref,tight=tight,error=err)
    g=selected['geometry'];bg=base['geometry'];reasons=[]
    if selected['status']!='KEEP_ACCURACY_POSITION':reasons.append('position')
    if selected['error_solver']['invalid'] or selected['fallback'] or selected['step_failure']:reasons.append('invalid/fallback')
    if selected['outside_leakage'].get('max',0)!=0:reasons.append('support')
    if not g['trusted_count'] or g['folds_trusted']:reasons.append('geometry/fold')
    floor=.0001 if s.get('io')=='float64' else .01
    if g['area']['p99']>1.1*bg['area']['p99']+floor:reasons.append('area')
    if g['reverse']['p99']>1.1*bg['reverse']['p99']+2e-4:reasons.append('reverse')
    if tm['invalid'] or not np.isfinite(err).all() or err.max()>1e-6:reasons.append('reference convergence')
    out=dict(selection=choice,lock_commit=subprocess.check_output(['git','log','-1','--format=%H','--','round3/experiments/final_selection.json'],text=True).strip(),selected=selected,control=base,same_alpha_control=same,reference_convergence=dict(metadata=tm,difference=distribution(err),ids=ids.tolist()),passed=not reasons,reasons=reasons)
    (ROOT/'experiments/final_heldout.json').write_text(json.dumps(out,indent=2));print('FRESH HELDOUT',out['passed'],reasons,flush=True)
    gpu=SequenceGPU();rows=[];folder=ROOT/'outputs/sequences';seed=202612107
    for family in ['sparse','cluster','reversal']:
        st=sequence(family,seed);p=points(family=family,path_seed=seed);ids=np.linspace(0,len(p)-1,100).astype(int)
        (ROOT/'data/application'/f'heldout-{family}-{seed}.json').write_text(json.dumps(st))
        np.savez_compressed(ROOT/'data/application'/f'heldout-{family}-{seed}.npz',points=p)
        for count in [100,1000]:
            ref,m=sequence_reference(p[ids],st[:count],s);mapped=gpu.run(p,st[:count],'selected',s,a,e);back=gpu.run(mapped,inverse(st[:count]),'selected',s,a,e)
            np.savez_compressed(folder/f'heldout-{family}-{seed}-{count}.npz',points=p,mapped=mapped,back=back,ref_ids=ids,reference=ref)
            rows.append(dict(driver_version=3,family=family,seed=seed,count=count,method='selected',kernel=s,alpha=a,events=e,reverse=distribution(np.linalg.norm(back-p,axis=1)),reference=dict(metadata=m,error=distribution(np.linalg.norm(mapped[ids]-ref,axis=1))),invalid=int(np.sum(~np.isfinite(mapped).all(axis=1)|~np.isfinite(back).all(axis=1))),invalid_forward=int(np.sum(~np.isfinite(mapped).all(axis=1))),invalid_reverse=int(np.sum(~np.isfinite(back).all(axis=1)))))
            print('HELDOUT SEQUENCE',family,count,rows[-1]['reference']['error'],flush=True);(ROOT/'experiments/heldout_sequences.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'experiments/final_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
