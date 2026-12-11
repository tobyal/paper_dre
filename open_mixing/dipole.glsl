// Exact stationary, compact divergence-free swirl flow over one pulse.
vec2 rotatePulse(vec2 point,vec2 center,float radius,float phase){
    vec2 q=point-center;
    vec2 normalized=q/radius;
    float w=1.0-dot(normalized,normalized);
    if(w<=0.0)return point;
    float angle=phase*w*w*w;
    float c=cos(angle),s=sin(angle);
    return center+vec2(c*q.x-s*q.y,s*q.x+c*q.y);
}

vec2 applyStroke(vec2 x,float r,vec2 a,vec2 b){
    vec2 d=a-b;
    float len=length(d);
    if(len==0.0)return x;
    float u=clamp(dot(x-b,d)/dot(d,d),0.0,1.0);
    if(length(x-(b+u*d))>=4.0*r)return x;
    int steps=int(ceil(len/(0.5*r)));
    if(steps>8192)return vec2(0.0/0.0);
    vec2 tangent=d/len;
    float direction=(tangent.x<0.0||(tangent.x==0.0&&tangent.y<0.0))?-1.0:1.0;
    vec2 normal=direction*vec2(-tangent.y,tangent.x);
    float phase=direction*(len/float(steps))/(2.0*r*(1.0-1.0/9.0)*(1.0-1.0/9.0)*(1.0-1.0/9.0));
    for(int j=0;j<steps;j++){
        vec2 c=mix(b,a,(float(j)+0.5)/float(steps));
        vec2 upper=c+r*normal,lower=c-r*normal;
        x=rotatePulse(x,upper,3.0*r,0.5*phase);
        x=rotatePulse(x,lower,3.0*r,-phase);
        x=rotatePulse(x,upper,3.0*r,0.5*phase);
    }
    return x;
}
