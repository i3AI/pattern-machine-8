// Signed scalar contacts. Reuse the Fold operation and Cayley update.
#include "fold.cpp"
namespace Contacts {
using namespace History;
using Reflection::Point;
using Reflection::reverse_map;
enum Rule101 {Exchange,Slope,Own,Correlation,Random,Locked,FixedRoute,LocalRoute,GivenRoute,CutRoute};
using Ports=vector<int>; // signed one-based even sender index on each odd input
struct Signal{double m,g,u,y;};
struct Vote{int a,b;double better,unchanged;};
Vote compare(const Signal* trace,int k,int i,int j,int start,int end,bool corr){
    double xx=0,xy=0,yx=0,yy=0,cost=0,nx=0,ny=0,tx=0,ty=0;
    for(int t=start;t<end;t++){
        auto& x=trace[t*k+i];auto& y=trace[t*k+j];
        double r=corr?x.y:x.g+x.u*x.m,s=corr?y.y:y.g+y.u*y.m;
        xx+=r*x.m;xy+=r*y.m;yx+=s*x.m;yy+=s*y.m;
        if(corr){nx+=sq(x.m);ny+=sq(y.m);tx+=sq(r);ty+=sq(s);}
        else cost+=.5*(x.u-y.u)*(sq(y.m)-sq(x.m));
    }
    if(corr){
        auto norm=[](double u){return sqrt(max(u,1.e-30));};
        xx/=norm(nx*tx);xy/=norm(ny*tx);yx/=norm(nx*ty);yy/=norm(ny*ty);
    }
    double alt=abs(xy)+abs(yx)-cost;
    return {xy>=0?1:-1,yx>=0?1:-1,alt-abs(xx)-abs(yy),alt-xx-yy};
}
double run(const vector<Op>& w,vector<V> h,const Ports& p,const double* data,
    bool mute,Point* tape,double* pred,double* loss){
    int n=w.size();vector<V> next(n);double total=0;
    for(int t=0;t<B;t++){
        for(int i=0;i<n;i++){
            int idx=t*n+i;
            Point tmp;
            auto& f=tape?tape[idx]:tmp;
            f.u=h[(i+n-1)%n];f.u[0]=data[idx];
            for(int j=1;j<5;j++)f.u[j]=h[i][j];
            if(i%2){
                int link=p[i/2];
                f.u[8]=mute?0:(link>0?1:-1)*h[2*(abs(link)-1)][8];
            }
            emit<D>(w[i].q[0],f.u,f.z,Orth);f.before=f.z[0];f.z[0]=abs(f.before);
            emit<D>(w[i].q[1],f.z,f.y,Orth);next[i]=f.y;
            double v=w[i].a*f.y[0]+w[i].b;
            if(pred)pred[idx]=v;
            double err=sq(data[idx+n]-v);total+=err;
            if(loss)loss[i]+=err;
        }
        h.swap(next);
    }
    return total;
}
extern "C" void contact(int n,int nb,int mode,int freeze,const double* x,const double* init,
 const int* schedule,const int* given,const int* randomize,int* ports,int* action,
 double* stats,double* pred,double* muted,double* prevloss,double* log,double* recorded){
    int k=n/2;
    vector<Op> w(n),grad(n);vector<V> h(n),delta(n),back(n),price(n),cost(n);
    vector<Point> tape(B*n);vector<Signal> trace(B*k);
    Ports p(ports,ports+k),old=p;
    for(int i=0;i<n;i++){
        int j=162*i;
        for(auto& mat:w[i].q)for(auto& row:mat)for(double& e:row)e=init[j++];
        w[i].a=.1;w[i].b=0;
    }
    for(int b=0;b<nb;b++){
        if(mode>=GivenRoute)copy_n(given+b*k,k,p.begin());
        if(mode==LocalRoute)for(int j=0;j<k;j++)p[j]=j+1;
        copy(p.begin(),p.end(),ports+b*k);
        const double* data=x+b*B*n;
        double* forecast=pred+b*B*n;
        double* rec=stats+b*5;
        if(log)for(int i=0;i<n;i++){
            auto* out=log+(b*n+i)*173;
            for(auto& mat:w[i].q)for(auto& row:mat)for(double e:row)*out++=e;
            *out++=w[i].a;*out++=w[i].b;
            for(double e:h[i])*out++=e;
        }
        double total=run(w,h,p,data,false,tape.data(),forecast,nullptr);
        if(mode==Exchange){
            run(w,h,p,data,true,nullptr,nullptr,muted+b*n);
            if(b&&p!=old)rec[4]=run(w,h,old,data,false,nullptr,nullptr,prevloss+b*n)-total;
        }
        for(int i=0;i<n;i++){
            h[i]=tape[(B-1)*n+i].y;
            grad[i]={};back[i]={};cost[i]={};
        }
        bool decide=mode<=Correlation||(mode==Locked&&b<freeze);
        for(int t=B-1;t>=0;t--){
            for(int i=0;i<n;i++){
                int idx=t*n+i;
                auto& op=w[i];auto& f=tape[idx];auto& g=grad[i];
                double e=data[idx+n]-forecast[idx];
                g.a+=e*f.y[0];g.b+=e;
                back[i][0]=op.a*e;
                V dz=reverse_map(op.q[1],g.q[1],f.z,back[i]);
                double s=f.before<0?-1:1;
                dz[0]*=s;
                V input=reverse_map(op.q[0],g.q[0],f.u,dz);
                double mean=0;
                if(decide){
                    cost[i][0]=sq(op.a);
                    for(int a=0;a<D;a++){
                        double v=op.q[1][a][0]*s*op.q[0][0][0];
                        for(int l=1;l<D;l++)v+=op.q[1][a][l]*op.q[0][l][0];
                        mean+=cost[i][a]*(1-sq(v));
                    }
                    mean/=8;
                    if(i%2){
                        auto& z=trace[t*k+i/2];
                        z={f.u[8],input[8],mode==Slope?0:mean,data[idx+n]};
                        if(mode==Own){
                            double j=op.q[1][0][0]*s*op.q[0][0][8];
                            for(int a=1;a<D;a++)j+=op.q[1][0][a]*op.q[0][a][8];
                            z.g=j*op.a*e;z.u=sq(j*op.a);
                        }
                    }
                }
                for(int l=1;l<D;l++){
                    int src=l<=4?i:(i+n-1)%n;
                    double val=input[l];
                    if(i%2&&l==8){int a=p[i/2];src=2*(abs(a)-1);if(a<0)val=-val;}
                    delta[src][l]=(mode==CutRoute&&l>4)?0:val;
                    price[src][l]=mean;
                }
            }
            back.swap(delta);cost.swap(price);
        }
        if(recorded&&decide)for(int i=0;i<B*k;i++){
            auto& z=trace[i];auto* pt=recorded+(b*B*k+i)*4;
            pt[0]=z.m;pt[1]=z.g;pt[2]=z.u;pt[3]=z.y;
        }
        old=p;
        if(decide||mode==Random)for(int a=0;a<k;a+=2){
            int i=schedule[b*k+a],j=schedule[b*k+a+1];
            auto* instr=action+b*k+a;
            if(decide){
                auto l=compare(trace.data(),k,i,j,0,32,mode==Correlation);
                auto r=compare(trace.data(),k,i,j,32,64,mode==Correlation);
                auto all=compare(trace.data(),k,i,j,0,64,mode==Correlation);
                rec[0]+=all.unchanged>0;
                rec[1]+=all.unchanged>0&&all.better<=0;
                if(l.a==r.a&&l.b==r.b&&l.better>0&&r.better>0){
                    instr[0]=l.a;instr[1]=l.b;
                    rec[2]+=l.better+r.better;
                }
            }else instr=action+b*k+2*randomize[b*k/2+a/2];
            if(instr[0]){
                p[i]=instr[0]*old[j];p[j]=instr[1]*old[i];rec[3]++;
            }
        }
        for(int i=0;i<n;i++){
            auto& op=w[i];auto& g=grad[i];
            for(int a=0;a<2;a++)rotate_map<D>(op.q[a],g.q[a],Orth);
            op.a+=.2*limit(g.a/B);op.b+=.2*limit(g.b/B);
        }
    }
}
}
