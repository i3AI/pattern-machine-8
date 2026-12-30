// Only the sign conversion changes. Forward, release, ask and probe remain 110's.
#include "loop.cpp"
namespace Loop {
extern "C" void graded111(int n,int steps,int mode,double* x,const double* init,const int* dist,
 const signed char* plan,const double* uniform,unsigned char* reversal,double* p,double* slopes,
 signed char* actions,const int* marks,double* saved){
    System s(n);s.restore(init);vector<V> next(n);int groups=n/16;
    for(int t=0;t<steps;t++){
        int d=dist[t],u=t*n;
        if(d && mode!=5){
            double* q=slopes+t*groups*2;
            ask(s,x+u,d,false,q);
            for(int r=0;r<groups;r++){
                int a=u+r*16+16-d,k=t*groups+r;
                auto* f=plan+8*k;
                int j=abs(q[2*r])==abs(q[2*r+1])?f[1]:int(abs(q[2*r+1])>abs(q[2*r]));
                double v=q[2*r+j];
                int sign=v==0?f[2]:f[0]*(v>0?1:-1);
                if(mode==0)reversal[k]=uniform[k]<(1-min(1.,abs(v)))/2;
                if(mode==3)reversal[k]=uniform[k]<.125;
                if(mode==4)reversal[k]=0;
                int z=reversal[k]?-sign:sign;
                actions[k*2]=j;actions[k*2+1]=z;
                x[a+j]=z;
                int selected=x[u+r*16+14]<0;
                x[u+(d+3)*n+(16*r+16)%n]=f[6]*x[a+selected];
            }
        }
        if(t && t%B==0)release(s,x+u-B*n,p+u-B*n);
        forward(s,x+u,p+u,next,t%B);
        if(marks[t]>=0)s.save(saved+marks[t]*n*173);
    }
    release(s,x+(steps-B)*n,p+(steps-B)*n);
}
}
