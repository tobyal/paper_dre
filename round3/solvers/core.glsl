// Shared algorithm source, compiled as GLSL or C++ (the reference is independent).
float radius2(vec2 q) {
    float a=max(abs(q.x),abs(q.y));
    if(a==0.0) return 0.0;
    vec2 n=q/a; return a*sqrt(dot(n,n));
}
void field(vec2 q,out vec2 v,out vec2 u) {
    float r=radius2(q);
    if(r==0.0) { v=vec2(0.0);u=vec2(1.0,0.0);return; }
    if(COMPACT && r>=RC) { v=vec2(-1.0,0.0);u=vec2(0.0);return; }
    float z=radius2(vec2(1.0,r)), iz=1.0/z, f=iz/(z+r), fp=-iz*iz*iz, om=r/z;
    RADIAL_BODY
    vec2 n=q/r;
    v=vec2(-om+r*fp*n.y*n.y,-r*fp*n.x*n.y);
    u=vec2(f+r*fp*n.y*n.y,v.y);
    if(GUARDED) {
        float beta=min(1.0,r/sqrt(GUARD_G));
        v*=beta;u*=beta;u.x+=1.0-beta;
    }
}
void step4(vec2 q,float dt,out vec2 q1,out vec2 d) {
    vec2 a,b,c,e,ua,ub,uc,ue;
    field(q,a,ua);field(q+a*(dt*.5),b,ub);field(q+b*(dt*.5),c,uc);field(q+c*dt,e,ue);
    q1=q+(a+2.0*b+2.0*c+e)*(dt/6.0);
    d=(ua+2.0*ub+2.0*uc+ue)*(dt/6.0);
}
vec2 integrate(vec2 q,float total,float alpha,int events,int solver,out vec4 diag) {
    vec2 drift=vec2(0.0);diag=vec4(0.0);
    if(total==0.0)return drift;
    if(COMPACT && events>=0) {
        vec2 c=vec2(q.x-clamp(q.x,0.0,total),q.y);
        if(radius2(c)>=RC) {diag.y=total;return drift;}
    }
    float left=total;
    if(COMPACT && events>=1 && radius2(q)>=RC) {
        if(abs(q.y)>=RC || q.x<0.0) {diag.y=total;return drift;}
        float xb=sqrt(max(0.0,RC*RC-q.y*q.y));
        float entry=max(0.0,q.x-xb);
        if(entry>=left) {diag.y=total;return drift;}
        q.x=xb;left-=entry;diag.y=entry;
    }
    for(int i=0;i<50000;i++) {
        if(left<=0.0)return drift;
        // Once the accepted discrete state is in the rear exterior, all future
        // RK4 stages have u=0. Skip that tail without an exit root solve.
        if(COMPACT && events==3 && q.x<0.0 && radius2(q)>=RC) {diag.y+=left;return drift;}
        float dt=min(left,alpha*(solver==0?max(1.0,radius2(q)):1.0));
        vec2 next,d;
        step4(q,dt,next,d);
        if(solver==1) {
            vec2 v,u,z=next;bool converged=false;
            for(int k=0;k<16;k++) {
                field((q+z)*.5,v,u);vec2 zn=q+dt*v;
                if(radius2(zn-z)<1e-7*(1.0+radius2(z))) {z=zn;converged=true;break;}
                z=zn;
            }
            if(converged) {next=z;field((q+z)*.5,v,u);d=dt*u;}
            else diag.w+=1.0;
        }
        diag.x+=1.0;
        if(COMPACT && events==2 && q.x<=RC && radius2(q)<=RC && next.x<0.0 && radius2(next)>RC) {
            // Controlled bracket/refinement of this RK4 dense trial. It is not an exact interior flow.
            float lo=0.0,hi=dt;
            for(int k=0;k<22;k++) {
                float mid=(lo+hi)*.5;vec2 qm,dm;step4(q,mid,qm,dm);
                if(radius2(qm)>RC)hi=mid;else lo=mid;
            }
            step4(q,(lo+hi)*.5,next,d);diag.z+=22.0;
            drift+=d;diag.y+=max(0.0,left-(lo+hi)*.5);return drift;
        }
        drift+=d;q=next;
        float remaining=left-dt;
        if(remaining==left) {diag.w=-2.0;return vec2(0.0/0.0);}
        left=remaining;
    }
    diag.w=-1.0;return vec2(0.0/0.0);
}
vec2 reverse_core(vec2 p,float eps,vec2 a,vec2 b,float alpha,int events,int solver,out vec4 diag) {
    vec2 diff=a-b;float L=radius2(diff);diag=vec4(0.0);
    if(L==0.0)return vec2(0.0);
    vec2 e=diff/L,n=vec2(-e.y,e.x),r=(p-b)/eps;
    vec2 d=integrate(vec2(dot(r,e),dot(r,n)),L/eps,alpha,events,solver,diag);
    return eps*(d.x*e+d.y*n);
}
