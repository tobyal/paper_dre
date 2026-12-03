// Candidate implementations. Baseline is compiled separately and never changed.
#include "../baseline/official.cpp"
template<class T> V<T> body(V<T>q,T guard){
 T r2=dot(q,q),ir=T(1)/std::sqrt(std::max(r2,guard)),r=r2*ir;
 T is=T(1)/std::sqrt(r2+T(1)),id=is*is*is;
 T am=-r*(r2+T(2))*id,b=ir*id;
 return{am+b*q.x*q.x,b*q.x*q.y};
}
template<class T> V<T> candidate(V<T>p0,T eps,V<T>a,V<T>b,int mode,T alpha,int&n){
 V<T>u=a-b;T L=len(u);n=0;if(L<=T(1e-20))return{0,0};V<T>dir=u/L;
 if(mode<4){
  V<T>p=p0;T left=L;
  while(left>T(0)){
   V<T>v=p-b;T dt=std::min(left,alpha*std::max(eps,len(v)));left-=dt;V<T>db=dir*dt;
   V<T>k1=mul(v,eps,db),dp;
   if(mode==0)dp=mul(v+(k1-db)*T(.5),eps,db);
   else if(mode==2){V<T>k2=mul(v+(k1-db)*T(2./3.),eps,db);dp=k1*T(.25)+k2*T(.75);}
   else if(mode==3){V<T>k2=mul(v+(k1-db)*T(.5),eps,db),k3=mul(v+(k2-db)*T(.75),eps,db);dp=k1*T(2./9.)+k2*T(1./3.)+k3*T(4./9.);}
   else {V<T>k2=mul(v+(k1-db)*T(.5),eps,db),k3=mul(v+(k2-db)*T(.5),eps,db),k4=mul(v+k3-db,eps,db);dp=(k1+k2*T(2)+k3*T(2)+k4)*(T(1)/T(6));}
   p=p+dp;b=b+db;++n;if(n>10000000){n=-n;return{NAN,NAN};}
  }return p-p0;
 }
 V<T>v=(p0-b)/eps;V<T>q={dot(v,dir),-dir.y*v.x+dir.x*v.y},q0=q,d={0,0};
 T left=L/eps,guard=T(1e-20)/(eps*eps),h=q.y*len(q)/std::sqrt(T(1)+dot(q,q));
 while(left>T(0)){
  T dt=std::min(left,alpha*std::max(T(1),len(q)));left-=dt;
  V<T>k1=body(q,guard),average;
  if(mode==5){V<T>k2=body(q+k1*(dt*T(.5)),guard),k3=body(q+k2*(dt*T(.5)),guard),k4=body(q+k3*dt,guard);average=(k1+k2*T(2)+k3*T(2)+k4)*(T(1)/T(6));}
  else average=body(q+k1*(dt*T(.5)),guard);
  q=q+average*dt;d=d+V<T>{T(1)+average.x,average.y}*dt;++n;
  if(n>10000000){n=-n;return{NAN,NAN};}
 }
 if(mode==6 && h!=T(0)){
  T x2=q.x*q.x,h2=h*h,delta=std::hypot(x2+h2,T(2)*h);
  T y=x2>=h2?std::abs(h)*std::sqrt(T(2)*(x2+T(1))/(delta+x2-h2)):std::sqrt((h2-x2+delta)*T(.5));
  q.y=std::copysign(y,h);d.y=q.y-q0.y;
 }
 return V<T>{dir.x*d.x-dir.y*d.y,dir.y*d.x+dir.x*d.y}*eps;
}
extern "C" void candidate_f32(const float*in,float*out,int*steps,size_t n,int mode,float alpha){
 for(size_t i=0;i<n;++i){const float*c=in+8*i;V<float>p{c[0],c[1]},a{c[4],c[5]},b{c[6],c[7]};float w=1;
  if(len(a-b)<=1e-20f){out[2*i]=out[2*i+1]=0;steps[i]=0;continue;}
  if(c[3]!=0)w=mask(p,c[2],a,b);
  if(w==0){out[2*i]=out[2*i+1]=0;steps[i]=0;continue;}
  V<float>d=candidate(p,c[2],a,b,mode,alpha,steps[i]);out[2*i]=w*d.x;out[2*i+1]=w*d.y;
 }
}
