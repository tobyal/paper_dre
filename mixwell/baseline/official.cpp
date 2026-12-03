// SPDX-License-Identifier: MIT
// Original GLSL Copyright (c) 2026 Doug L. James and Ethan James.
// Faithful scalar C++ port; upstream/MixwellBrush.glsl remains unchanged.
#include <cmath>
#include <algorithm>
#include <cstddef>
template<class T> struct V { T x,y; V operator+(V b)const{return {x+b.x,y+b.y};}
 V operator-(V b)const{return {x-b.x,y-b.y};} V operator*(T k)const{return{x*k,y*k};} V operator/(T k)const{return{x/k,y/k};} };
template<class T> T dot(V<T>a,V<T>b){return a.x*b.x+a.y*b.y;}
template<class T> T len(V<T>a){return std::sqrt(dot(a,a));}
template<class T> void matrix(V<T> v,T eps,T* m){
 T R2=dot(v,v),e2=eps*eps,s=R2+e2;
 T invSqrtS=T(1)/std::sqrt(s), invS=invSqrtS*invSqrtS, invD=invS*invSqrtS;
 T invR=T(1)/std::sqrt(std::max(R2,T(1e-20))), R=R2*invR;
 T Afd=T(1)-R*(R2+T(2)*e2)*invD, Bfd=e2*invR*invD;
 T xx=Bfd*v.x*v.x, xy=Bfd*v.x*v.y, yy=Bfd*v.y*v.y;
 m[0]=Afd+xx;m[1]=xy;m[2]=xy;m[3]=Afd+yy;
}
template<class T> V<T> mul(V<T>v,T eps,V<T>db){T m[4];matrix(v,eps,m);return{m[0]*db.x+m[1]*db.y,m[2]*db.x+m[3]*db.y};}
template<class T> T mask(V<T> p,T r,V<T> a,V<T> b){
 V<T> pa=p-a,ba=b-a;T h=std::clamp(dot(pa,ba)/dot(ba,ba),T(0),T(1));
 T d=len(pa-ba*h),dMax=T(10)*r;if(d>=dMax)return T(0);
 T t=std::clamp((d-T(.5)*dMax)/(T(.5)*dMax),T(0),T(1));
 return T(1)-t*t*(T(3)-T(2)*t);
}
template<class T> V<T> drift(V<T>p0,T eps,V<T>a,V<T>b,bool masked,int&n){
 V<T> uBrush=a-b;T L=len(uBrush);n=0;
 // Shared application wrapper handles zero length before the official SDF.
 if(L<=T(1e-20))return{T(0),T(0)};
 T w=masked?mask(p0,eps,a,b):T(1);if(w==T(0))return{T(0),T(0)};
 V<T>dir=uBrush/L,p=p0;T distLeft=L;
 while(distLeft>T(0)){
  V<T>v=p-b;T R=len(v),dL=std::min(distLeft,T(.10)*std::max(eps,R));
  distLeft-=dL;V<T> db=dir*dL, dp=mul(v,eps,db),vmid=v+(dp-db)*T(.5);
  p=p+mul(vmid,eps,db);b=b+db;++n;
  if(n>10000000){n=-n;return{NAN,NAN};}
 }
 return(p-p0)*w;
}
template<class T> void batch(const T* in,T*out,int*steps,size_t n){
 for(size_t i=0;i<n;++i){const T*c=in+8*i;V<T>d=drift(V<T>{c[0],c[1]},c[2],V<T>{c[4],c[5]},V<T>{c[6],c[7]},c[3]!=T(0),steps[i]);out[2*i]=d.x;out[2*i+1]=d.y;}
}
extern "C" {
void baseline_f32(const float*i,float*o,int*s,size_t n){batch(i,o,s,n);}
void baseline_f64(const double*i,double*o,int*s,size_t n){batch(i,o,s,n);}
void kernel_f32(const float*i,float*o,size_t n){for(size_t k=0;k<n;++k)matrix(V<float>{i[3*k],i[3*k+1]},i[3*k+2],o+4*k);}
void kernel_f64(const double*i,double*o,size_t n){for(size_t k=0;k<n;++k)matrix(V<double>{i[3*k],i[3*k+1]},i[3*k+2],o+4*k);}
}
