const int CANDIDATE_MODE=@MODE@;
const float CANDIDATE_ALPHA=@ALPHA@;
vec2 candidateBody(vec2 q,float guard){
 float r2=dot(q,q),ir=inversesqrt(max(r2,guard)),r=r2*ir;
 float is=inversesqrt(r2+1.),id=is*is*is;
 float am=-r*(r2+2.)*id,b=ir*id;
 return vec2(am+b*q.x*q.x,b*q.x*q.y);
}
vec2 candidateMBrush(vec2 p0,float eps,vec2 a,vec2 b){
 vec2 u=a-b;float L=length(u);if(L<=1e-20)return vec2(0);vec2 dir=u/L;
 if(CANDIDATE_MODE<4){
  vec2 p=p0;float left=L;
  while(left>0.){
   vec2 v=p-b;float dt=min(left,CANDIDATE_ALPHA*max(eps,length(v)));left-=dt;vec2 db=dir*dt;
   vec2 k1=getMixwellBrushMatrix(v,eps)*db,dp;
   if(CANDIDATE_MODE==0)dp=getMixwellBrushMatrix(v+.5*(k1-db),eps)*db;
   else if(CANDIDATE_MODE==2){vec2 k2=getMixwellBrushMatrix(v+(2./3.)*(k1-db),eps)*db;dp=.25*k1+.75*k2;}
   else if(CANDIDATE_MODE==3){vec2 k2=getMixwellBrushMatrix(v+.5*(k1-db),eps)*db,k3=getMixwellBrushMatrix(v+.75*(k2-db),eps)*db;dp=(2./9.)*k1+(1./3.)*k2+(4./9.)*k3;}
   else{vec2 k2=getMixwellBrushMatrix(v+.5*(k1-db),eps)*db,k3=getMixwellBrushMatrix(v+.5*(k2-db),eps)*db,k4=getMixwellBrushMatrix(v+k3-db,eps)*db;dp=(k1+2.*k2+2.*k3+k4)*(1./6.);}
   p+=dp;b+=db;
  }return p-p0;
 }
 vec2 v=(p0-b)/eps,q=vec2(dot(v,dir),dot(v,vec2(-dir.y,dir.x))),q0=q,d=vec2(0);
 float left=L/eps,guard=1e-20/(eps*eps),h=q.y*length(q)/sqrt(1.+dot(q,q));
 while(left>0.){
  float dt=min(left,CANDIDATE_ALPHA*max(1.,length(q)));left-=dt;vec2 k1=candidateBody(q,guard),average;
  if(CANDIDATE_MODE==5){vec2 k2=candidateBody(q+k1*(dt*.5),guard),k3=candidateBody(q+k2*(dt*.5),guard),k4=candidateBody(q+k3*dt,guard);average=(k1+2.*k2+2.*k3+k4)*(1./6.);}
  else average=candidateBody(q+k1*(dt*.5),guard);
  q+=average*dt;d+=vec2(1.+average.x,average.y)*dt;
 }
 if(CANDIDATE_MODE==6&&h!=0.){
  float x2=q.x*q.x,h2=h*h,delta=length(vec2(x2+h2,2.*h));
  q.y=sign(h)*(x2>=h2?abs(h)*sqrt(2.*(x2+1.)/(delta+x2-h2)):sqrt((h2-x2+delta)*.5));d.y=q.y-q0.y;
 }
 return eps*vec2(dir.x*d.x-dir.y*d.y,dir.y*d.x+dir.x*d.y);
}
