"""Compile the candidate in float32/64 and GLSL. Build files stay in round2/build."""
import ctypes, hashlib, re, subprocess
import numpy as np
from round2 import ROOT
from round2.kernels.spec import cutoff_coeff

def source(s,g=1e-20):
    def poly(c):
        expr=repr(float(c[-1]))
        for a in c[-2::-1]: expr='('+expr+'*w+'+repr(float(a))+')'
        return expr
    fam=s['family']; body=''
    if fam=='wendland':
        body='float t=r/RC,w=1.0-t;f=w*w*w*w*w*(1.0+5.0*t);fp=-30.0*t*w*w*w*w/RC;om=t*t*(15.0+t*(-40.0+t*(45.0+t*(-24.0+5.0*t))));'
    elif fam not in ('ideal','guarded'):
        c=cutoff_coeff(s); cp=[i*c[i] for i in range(1,len(c))]
        body=f'if(r>R0) {{float w=(RC-r)/(RC-R0);float chi={poly(c)},cp=-{poly(cp)}/(RC-R0);fp=fp*chi+f*cp;f*=chi;om=1.0-f;}}'
    code=(ROOT/'solvers/core.glsl').read_text().replace('RADIAL_BODY',body)
    for k,v in dict(COMPACT='true' if fam not in ('ideal','guarded') else 'false',GUARDED='true' if fam=='guarded' else 'false',GUARD_G=repr(float(g)),RC=repr(float(s['rc'])),R0=repr(float(s['r0']))).items():
        code=re.sub(r'\b'+k+r'\b',v,code)
    return code

CPP=r'''
#include <cmath>
#include <algorithm>
#include <limits>
using std::sqrt;using std::abs;
using Scalar=SCALAR;
struct vec2 { Scalar x,y; vec2(Scalar a=0):x(a),y(a){} vec2(Scalar a,Scalar b):x(a),y(b){}
vec2 operator+(vec2 b)const{return {x+b.x,y+b.y};}vec2 operator-(vec2 b)const{return {x-b.x,y-b.y};}
vec2 operator*(Scalar b)const{return{x*b,y*b};}vec2 operator/(Scalar b)const{return{x/b,y/b};}
void operator+=(vec2 b){x+=b.x;y+=b.y;}void operator*=(Scalar b){x*=b;y*=b;}};
vec2 operator*(Scalar a,vec2 b){return b*a;}
struct vec4{Scalar x,y,z,w;vec4(Scalar a=0):x(a),y(a),z(a),w(a){}};
Scalar dot(vec2 a,vec2 b){return a.x*b.x+a.y*b.y;}
Scalar max(Scalar a,Scalar b){return a>b?a:b;}Scalar min(Scalar a,Scalar b){return a<b?a:b;}
Scalar clamp(Scalar a,Scalar b,Scalar c){return max(b,min(c,a));}
'''
FOOT=r'''
extern "C" void run(const Scalar* p,int count,Scalar alpha,int events,int solver,Scalar* out) {
for(int i=0;i<count;i++) {
const Scalar* a=p+i*8;vec4 diag;
vec2 d=reverse_core(vec2(a[0],a[1]),a[2],vec2(a[4],a[5]),vec2(a[6],a[7]),alpha,events,solver,diag);
Scalar* o=out+i*6;o[0]=d.x;o[1]=d.y;o[2]=diag.x;o[3]=diag.y;o[4]=diag.z;o[5]=diag.w;
}}
'''

class CPU:
    def __init__(self,s,dtype='float64',g=1e-20):
        self.s=s; self.dtype=np.dtype(dtype); self.scalar=ctypes.c_double if dtype=='float64' else ctypes.c_float
        code=source(s,g);code=re.sub(r'out (vec[24]) (\w+)',r'\1& \2',code);code=re.sub(r'\bfloat\b','Scalar',code)
        if dtype=='float32': code=re.sub(r'(?<![\w.])(\d*\.\d+(?:e[+-]?\d+)?)(?![\w.])',r'\1f',code)
        code=CPP.replace('SCALAR','double' if dtype=='float64' else 'float')+code+FOOT
        key=hashlib.sha256(code.encode()).hexdigest()[:16]; build=ROOT/'build';build.mkdir(exist_ok=True)
        path=build/(key+'.so')
        if not path.exists():
            cpp=build/(key+'.cpp');cpp.write_text(code)
            subprocess.run(['g++','-O3','-shared','-fPIC','-std=c++17','-ffp-contract=off',str(cpp),'-o',str(path)],check=True,capture_output=True)
        self.lib=ctypes.CDLL(str(path));self.lib.run.argtypes=[ctypes.c_void_p,ctypes.c_int,self.scalar,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    def run(self,cases,alpha=.1,events=2,solver=0):
        a=np.ascontiguousarray(cases,dtype=self.dtype)
        if a.ndim!=2 or a.shape[1]!=8 or not np.isfinite(a).all() or np.any(a[:,2]<=0): raise ValueError('finite Nx8 inputs and positive radii required')
        o=np.zeros((len(a),6),dtype=self.dtype)
        self.lib.run(a.ctypes.data,len(a),alpha,events,solver,o.ctypes.data)
        return o

def reverse_drift(p,radius,a,b,kernel,solver='rk4',params=None):
    par=params or {};p=np.atleast_2d(p); c=np.zeros((len(p),8));c[:,:2]=p;c[:,2]=radius;c[:,4:6]=a;c[:,6:8]=b
    return CPU(kernel,par.get('dtype','float64')).run(c,par.get('alpha',.1),par.get('events',2),int(solver=='midpoint'))[:,:2]
