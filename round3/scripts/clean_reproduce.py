"""Create a fresh detached worktree and check source/data plus actual GPU output."""
import hashlib,json,os,subprocess,sys,tarfile,time
from pathlib import Path
from round3 import ROOT

def main():
    assert (ROOT/'experiments/final_complete.json').exists()
    base=ROOT.parent;target=(ROOT/'.repro_check').resolve();assert target.parent==ROOT.resolve();assert not target.exists(),'Never overwrite an earlier reproduction worktree'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=base,text=True).strip();subprocess.run(['git','worktree','add','--detach',str(target),commit],cwd=base,check=True)
    archive=target/'repro/round1-inputs.tar.gz';lines=(target/'repro/SHA256SUMS').read_text().splitlines();expected=next(x.split()[0] for x in lines if x.split()[-1].lstrip('*').endswith('round1-inputs.tar.gz'));actual=hashlib.sha256(archive.read_bytes()).hexdigest();assert actual==expected
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        for m in members:
            p=(target/m.name).resolve();assert p.is_relative_to(target) and not m.issym() and not m.islnk() and (m.isfile() or m.isdir()),m.name
        tar.extractall(target,members=members)
    py=str(base/'.venv/bin/python');env=os.environ.copy();env.pop('PYTHONPATH',None);records=[]
    commands=[['-m','round3.scripts.verify_frozen'],['-m','pytest','-q','tests','candidate_tests','round2/tests','round3/tests'],['-m','round3.scripts.reproduce_best','--suite','smoke','--split','validation'],['-m','round3.scripts.reproduce_best','--suite','standard','--split','validation']]
    for i,args in enumerate(commands):
        t=time.perf_counter();run=subprocess.run([py,*args],cwd=target,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);log=ROOT/'experiments'/f'clean_repro_{i}.log';log.write_text(run.stdout);records.append(dict(command=[py,*args],returncode=run.returncode,seconds=time.perf_counter()-t,log=str(log.relative_to(ROOT)),sha256=hashlib.sha256(log.read_bytes()).hexdigest()));print(args,run.returncode,flush=True)
        assert run.returncode==0,run.stdout[-4000:]
    status=subprocess.check_output(['git','status','--porcelain'],cwd=target,text=True);assert not status,status
    out=dict(passed=True,source_commit=commit,path=str(target),environment='Fresh detached worktree, same project virtualenv and GPU; no independent binary environment claimed',archive_sha256=actual,commands=records,git_status=status)
    (ROOT/'experiments/clean_reproduction.json').write_text(json.dumps(out,indent=2))
    # Runs only after the independent checks have finished, avoiding concurrent
    # GPU work during either formal timing or the clean reproduction.
    from round3.scripts.regression_record import main as regression
    regression()

if __name__=='__main__':main()
