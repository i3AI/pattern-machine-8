// Local release of Fold corrections. The global reference reuses 102.
#include "potential.cpp"
namespace Timing {
using namespace Potential;
struct Record {Point f; V incoming;};
extern "C" void timing(int n,int steps,const int* first,unsigned char* pulse){
    vector<int> age(n),limit(first,first+n);
    for(int t=0;t<steps;t++)for(int i=0;i<n;i++){
        int k=t*n+i;
        bool msg=t && pulse[(t-1)*n+(i+1)%n];
        age[i]++;
        pulse[k]=age[i]>=limit[i] || (age[i]>=32 && msg);
        if(pulse[k]){limit[i]=B;age[i]=0;}
    }
}
extern "C" void learn103(int n,int steps,int mode,const unsigned char* fire,const double* x,
        const double* start,double* p,double* log,double* sample){
    System sys(n);sys.restore(start);
    if(mode==5){
        Ports ports(n/2);
        for(int i=0;i<n/2;i++)ports[i]=i+1;
        for(int t=0;t<steps;t+=B){
            sys.step(ports,x+t*n,p+t*n,nullptr,true,false);
            if(log)sys.save(log+(t+B-1)*n*173);
        }
        return;
    }
    auto& w=sys.w;auto& h=sys.h;
    vector<Record> records(n*B);
    auto record=[&](int i,int t)->Record&{return records[i*B+t%B];};
    vector<int> left(n);
    for(int t=0;t<steps;t++){
        for(int i=0;i<n;i++){
            auto& r=record(i,t);r.incoming={};
            auto& f=r.f;auto& u=w[i];
            f.u=h[(i+n-1)%n];f.u[0]=x[t*n+i];
            for(int j=1;j<=4;j++)f.u[j]=h[i][j];
            emit<D>(u.q[0],f.u,f.z,Orth);f.before=f.z[0];f.z[0]=abs(f.before);
            emit<D>(u.q[1],f.z,f.y,Orth);
            p[t*n+i]=u.a*f.y[0]+u.b;
        }
        // All predictions have been issued. Consume x(t+1) before predicting from it.
        for(int i=0;i<n;i++){
            h[i]=record(i,t).f.y;
            if(!fire[t*n+i])continue;
            int prev=(i+n-1)%n;
            auto& u=w[i];Op g{};V dy{};
            for(int s=t;s>=left[i];s--){
                auto& r=record(i,s);auto& f=r.f;
                double e=x[(s+1)*n+i]-p[s*n+i];
                g.a+=e*f.y[0];g.b+=e;
                dy[0]=u.a*e;
                for(int j=5;j<D;j++)dy[j]=r.incoming[j];
                V dz=reverse_map(u.q[1],g.q[1],f.z,dy);
                if(f.before<0)dz[0]*=-1;
                dy=reverse_map(u.q[0],g.q[0],f.u,dz);
                if(sample)copy(dy.begin(),dy.end(),sample+(s*n+i)*D);
                // Enqueue for next tick only if still live then. Equal-time
                // flushes cannot see each other, irrespective of loop order.
                if(mode!=4 && !fire[t*n+prev] && s-1>=left[prev]){
                    auto& dest=record(prev,s-1).incoming;
                    for(int j=5;j<D;j++)dest[j]=dy[j];
                }
            }
            left[i]=t+1;
            for(int a=0;a<2;a++)rotate_map<D>(u.q[a],g.q[a],Orth);
            u.a+=.2*limit(g.a/B);u.b+=.2*limit(g.b/B);
        }
        if(log)sys.save(log+t*n*173);
    }
}
}
