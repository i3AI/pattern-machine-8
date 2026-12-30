// One learned plane in a repeated orthogonal map. See experiments/100/DESIGN.md.
#include "wait.cpp"
namespace Reflection {
using namespace History;
enum Kind {Fold,Identity,Rect,Stop,Cut,Static,Gate,Line};
struct Point {
    V u,z,y;
    double before;
};
inline void apply_site(const Op& w,int mode,const State& h,int i,double x,Point& f){
    f.u=h[(i+N-1)%N];
    for(int j=1;j<=4;j++)f.u[j]=h[i][j];
    f.u[0]=x;
    if(mode>=Gate){
        emit<D>(w.q[x>=0],f.u,f.y,Orth);
        return;
    }
    emit<D>(w.q[0],f.u,f.z,Orth);
    f.before=f.z[0];
    if(f.before<0 && mode!=Identity)f.z[0]=mode==Rect?0:-f.before;
    emit<D>(w.q[1],f.z,f.y,Orth);
}
inline V reverse_map(const M& q,M& grad,const V& x,const V& dy){
    V dx{};
    for(int a=0;a<D;a++)for(int j=0;j<D;j++){
        grad[a][j]+=dy[a]*x[j];
        dx[j]+=q[a][j]*dy[a];
    }
    return dx;
}
// Eight independent counterfactuals. The first two output fields in each
// distance ledger cover loss at the folds and all pre-gain exposures.
void diagnose(int mode,int d,const Ring& w,const State& start,const double* data,
              double* table,double* ledger){
    State states[8],next[8];
    for(auto& v:states)v=start;
    int site[3]={N-d,N-d+1,14};
    for(int t=0;t<=d+2;t++){
        double pre[8][N];
        for(int a=0;a<8;a++)for(int i=0;i<N;i++){
            double x=data[t*N+i];
            if(!t)for(int b=0;b<3;b++)if(i==site[b])x=(a&(4>>b))?1:-1;
            Point f;
            apply_site(w[i],mode,states[a],i,x,f);
            next[a][i]=f.y;
            if(mode==Fold)pre[a][i]=f.before;
        }
        if(mode==Fold)for(int b=0;b<3;b++){
            auto* record=ledger+b*4;
            for(int a=0;a<8;a++){
                int other=a^(4>>b);
                if(other<a)continue;
                for(int i=0;i<N;i++){
                    record[0]+=.25*max(0.,-pre[a][i]*pre[other][i]);
                    double z=sq(next[a][i][0]-next[other][i][0])/16;
                    record[1]+=z;
                    if(t==d+2){
                        if(!i)record[3]+=z;
                        for(int j=1;j<D;j++)record[2]+=sq(next[a][i][j]-next[other][i][j])/16;
                    }
                }
            }
        }
        for(int a=0;a<8;a++)states[a]=next[a];
    }
    for(int a=0;a<8;a++)table[a]=w[0].a*states[a][0][0]+w[0].b;
}
extern "C" void unit100(int mode,int nb,int d,const double* x,const double* initial,
        const int* sample,double* pred,double* table,double* ledger,double* log){
    Ring w{};
    State h{};
    vector<array<Point,N>> tape(B);
    for(int i=0;i<N;i++){
        w[i].a=.1;
        for(int a=0;a<2;a++)for(int j=0;j<D;j++)for(int k=0;k<D;k++)
            w[i].q[a][j][k]=initial[((i*2+a)*D+j)*D+k];
    }
    for(int b=0;b<nb;b++){
        if(log)for(int i=0;i<N;i++){
            auto* out=log+(b*N+i)*173;
            for(auto& mat:w[i].q)for(auto& row:mat)for(double el:row)*out++=el;
            *out++=w[i].a;*out++=w[i].b;
            for(double el:h[i])*out++=el;
        }
        State back{};
        Ring grad{};
        for(int t=0;t<B;t++){
            int time=b*B+t,idx=sample[time];
            if(idx>=0)diagnose(mode,d,w,h,x+time*N,table+idx*8,ledger+idx*12);
            for(int i=0;i<N;i++){
                auto& f=tape[t][i];
                apply_site(w[i],mode,h,i,x[time*N+i],f);
                pred[time*N+i]=w[i].a*f.y[0]+w[i].b;
            }
            for(int i=0;i<N;i++)h[i]=tape[t][i].y;
        }
        for(int t=B-1;t>=0;t--){
            State prev{};
            for(int i=0;i<N;i++){
                auto& f=tape[t][i];
                auto& g=grad[i];
                auto& q=w[i].q;
                int k=(b*B+t)*N+i;
                double e=x[k+N]-pred[k];
                g.a+=e*f.y[0];g.b+=e;
                if(mode==Static)continue;
                back[i][0]=w[i].a*e;
                V input;
                if(mode>=Gate){
                    int a=mode==Line?0:f.u[0]>=0;
                    input=reverse_map(q[a],g.q[a],f.u,back[i]);
                }else{
                    V dz=reverse_map(q[1],g.q[1],f.z,back[i]);
                    if(f.before<0 && mode!=Identity)
                        dz[0]=(mode==Stop||mode==Rect)?0:-dz[0];
                    input=reverse_map(q[0],g.q[0],f.u,dz);
                }
                for(int j=1;j<D;j++)
                    prev[j<=4?i:(i+N-1)%N][j]=(mode==Cut&&j>4)?0:input[j];
            }
            back=prev;
        }
        for(int i=0;i<N;i++){
            auto& op=w[i];auto& g=grad[i];
            if(mode!=Static)for(int a=0;a<(mode==Line?1:2);a++)
                rotate_map<D>(op.q[a],g.q[a],Orth);
            if(mode==Line)op.q[1]=op.q[0];
            op.a+=.2*limit(g.a/B);op.b+=.2*limit(g.b/B);
        }
    }
}
}
