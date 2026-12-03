#include "integrators.cpp"
int cell(const float*x,int n,float v){int lo=0,hi=n-1;while(hi-lo>1){int m=(lo+hi)/2;if(x[m]<=v)lo=m;else hi=m;}return lo;}
float mixvalue(float a,float b,float w){return (1-w)*a+w*b;}
extern "C" void lut_run(const float*in,float*out,int*fallback,size_t n,const float*xs,const float*hs,const float*ts,int nx,int nh){
 for(size_t i=0;i<n;++i){const float*c=in+8*i;V<float>p{c[0],c[1]},a{c[4],c[5]},b{c[6],c[7]};float L=len(a-b),eps=c[2];fallback[i]=0;
  if(L<=1e-20f){out[2*i]=out[2*i+1]=0;continue;}
  float w=c[3]!=0?mask(p,eps,a,b):1;
  if(w==0){out[2*i]=out[2*i+1]=0;continue;}
  V<float>dir=(a-b)/L,v=(p-b)/eps,q{dot(v,dir),-dir.y*v.x+dir.x*v.y};float ell=L/eps;
  float h=q.y*len(q)/std::sqrt(1+dot(q,q)),lh=std::log(std::abs(h));
  bool valid=std::isfinite(lh)&&lh>=hs[0]&&lh<=hs[nh-1]&&q.x>=xs[0]&&q.x<=xs[nx-1];V<float>d;
  if(valid){
   int j=cell(hs,nh,lh);float wh=(lh-hs[j])/(hs[j+1]-hs[j]);
   auto T=[&](int k){return mixvalue(ts[j*nx+k],ts[(j+1)*nx+k],wh);};
   int k=cell(xs,nx,q.x);float wx=(q.x-xs[k])/(xs[k+1]-xs[k]);float target=mixvalue(T(k),T(k+1),wx)-ell;
   if(target<T(0)||target>T(nx-1))valid=false;
   else{
    int lo=0,hi=nx-1;while(hi-lo>1){int mid=(lo+hi)/2;if(T(mid)<=target)lo=mid;else hi=mid;}
    float t0=T(lo),t1=T(lo+1);float x1=xs[lo]+(target-t0)/(t1-t0)*(xs[lo+1]-xs[lo]);
    float x2=x1*x1,h2=h*h,delta=std::hypot(x2+h2,2*h);
    float y1=std::copysign(x2>=h2?std::abs(h)*std::sqrt(2*(x2+1)/(delta+x2-h2)):std::sqrt((h2-x2+delta)*.5f),h);
    V<float>dd{x1-q.x+ell,y1-q.y};d=V<float>{dir.x*dd.x-dir.y*dd.y,dir.y*dd.x+dir.x*dd.y}*eps;
   }
  }
  if(!valid){int steps;d=candidate(p,eps,a,b,5,.1f,steps);fallback[i]=1;}
  out[2*i]=w*d.x;out[2*i+1]=w*d.y;
 }
}
