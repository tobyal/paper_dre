#include "lut.cpp"
float hermite(float a,float b,float sa,float sb,float w,float dx){
 float w2=w*w,w3=w2*w;
 return (2*w3-3*w2+1)*a+(w3-2*w2+w)*dx*sa+(-2*w3+3*w2)*b+(w3-w2)*dx*sb;
}
float hermiteDerivative(float a,float b,float sa,float sb,float w,float dx){
 return (6*w*w-6*w)*a+(3*w*w-4*w+1)*dx*sa+(-6*w*w+6*w)*b+(3*w*w-2*w)*dx*sb;
}
extern "C" void cubic_run(const float*in,float*out,int*fallback,size_t n,const float*xs,const float*hs,const float*ts,const float*ms,int nx,int nh){
 for(size_t i=0;i<n;++i){const float*c=in+8*i;V<float>p{c[0],c[1]},a{c[4],c[5]},b{c[6],c[7]};float L=len(a-b),eps=c[2];fallback[i]=0;
  if(L<=1e-20f){out[2*i]=out[2*i+1]=0;continue;}
  float maskw=c[3]!=0?mask(p,eps,a,b):1;if(maskw==0){out[2*i]=out[2*i+1]=0;continue;}
  V<float>dir=(a-b)/L,v=(p-b)/eps,q{dot(v,dir),-dir.y*v.x+dir.x*v.y};float ell=L/eps;
  float h=q.y*len(q)/std::sqrt(1+dot(q,q)),lh=std::log(std::abs(h));V<float>d;
  bool valid=std::isfinite(lh)&&lh>=hs[0]&&lh<=hs[nh-1]&&q.x>=xs[0]&&q.x<=xs[nx-1];
  if(valid){
   int j=cell(hs,nh,lh);float wh=(lh-hs[j])/(hs[j+1]-hs[j]);
   auto T=[&](int k){return mixvalue(ts[j*nx+k],ts[(j+1)*nx+k],wh);};
   auto M=[&](int k){return mixvalue(ms[j*nx+k],ms[(j+1)*nx+k],wh);};
   int k=cell(xs,nx,q.x);float wx=(q.x-xs[k])/(xs[k+1]-xs[k]);
   float target=hermite(T(k),T(k+1),M(k),M(k+1),wx,xs[k+1]-xs[k])-ell;
   if(target<T(0)||target>T(nx-1))valid=false;
   else{
    int lo=0,hi=nx-1;while(hi-lo>1){int mid=(lo+hi)/2;if(T(mid)<=target)lo=mid;else hi=mid;}
    float t0=T(lo),t1=T(lo+1),s0=M(lo),s1=M(lo+1),dx=xs[lo+1]-xs[lo];
    float w=(target-t0)/(t1-t0),wl=0,wr=1;
    for(int it=0;it<24;++it){float f=hermite(t0,t1,s0,s1,w,dx)-target;if(f==0)break;if(f>0)wr=w;else wl=w;
     float der=hermiteDerivative(t0,t1,s0,s1,w,dx),wn=w-f/der;if(!(wn>wl&&wn<wr))wn=(wl+wr)*.5f;if(wn==w)break;w=wn;
    }
    float x1=xs[lo]+w*dx,x2=x1*x1,h2=h*h,delta=std::hypot(x2+h2,2*h);
    float y1=std::copysign(x2>=h2?std::abs(h)*std::sqrt(2*(x2+1)/(delta+x2-h2)):std::sqrt((h2-x2+delta)*.5f),h);
    V<float>dd{x1-q.x+ell,y1-q.y};d=V<float>{dir.x*dd.x-dir.y*dd.y,dir.y*dd.x+dir.x*dd.y}*eps;
   }
  }
  if(!valid){int steps;d=candidate(p,eps,a,b,5,.1f,steps);fallback[i]=1;}
  out[2*i]=maskw*d.x;out[2*i+1]=maskw*d.y;
 }
}
extern "C" void hybrid_run(const float*in,float*out,int*fallback,size_t n,const float*xs,const float*hs,const float*ts,const float*ms,int nx,int nh){
 for(size_t i=0;i<n;++i){const float*c=in+8*i;V<float>p{c[0],c[1]},a{c[4],c[5]},b{c[6],c[7]};float L=len(a-b),eps=c[2];
  if(L<=1e-20f){out[2*i]=out[2*i+1]=0;fallback[i]=0;continue;}
  V<float>dir=(a-b)/L,v=(p-b)/eps,q{dot(v,dir),-dir.y*v.x+dir.x*v.y};float h=q.y*len(q)/std::sqrt(1+dot(q,q));
  if(L/eps>=2 && std::abs(h)>=.01f && std::abs(h)<=4.f && q.x>=-2.f && q.x<=L/eps+2.f){cubic_run(c,out+2*i,fallback+i,1,xs,hs,ts,ms,nx,nh);}
  else{int steps;float w=c[3]!=0?mask(p,eps,a,b):1;V<float>d=w==0?V<float>{0,0}:candidate(p,eps,a,b,5,.2f,steps);out[2*i]=w*d.x;out[2*i+1]=w*d.y;fallback[i]=w!=0;}
 }
}
