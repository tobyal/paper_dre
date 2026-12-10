"""Bounded arithmetic modes and unchanged physical kernels."""
from round3.kernels.spec import spec

WEIGHTS=[0.13437948281744821,0.04548825115246455,0.8201322660300873]
MODES=['mixed','state64','world64']

def method(mode='mixed',family='quintic'):
    s=spec(family,a=WEIGHTS if family=='bernstein' else None)
    s.update(coordinates='float64',compensated=True,support64=True)
    if mode in ('state64','world64'):s['state']='float64'
    if mode=='world64':s['io']='float64'
    if mode not in MODES:raise ValueError(mode)
    return s

def mode_of(s):return 'world64' if s.get('io')=='float64' else 'state64' if s.get('state')=='float64' else 'mixed'
