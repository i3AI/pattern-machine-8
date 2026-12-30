// Learning potential of an offered contact. No change to the Fold forward pass.
#include "contact.cpp"
namespace Potential {
using namespace Contacts;
struct Context { V g; double u; };
struct Trial { double sign,immediate,agree,magnitude; };
using Population=vector<Op>;
struct System {
    int n;
    Population w,grad;
    vector<V> h,delta,back,price,cost;
    vector<Point> tape;
    vector<Context> ctx;
    System(int size):n(size),w(n),grad(n),h(n),delta(n),back(n),price(n),cost(n),tape(n*B),ctx(n*B){}
    void restore(const double* log){
        for(int i=0;i<n;i++){
            for(auto& q:w[i].q)for(auto& row:q)for(auto& e:row)e=*log++;
            w[i].a=*log++;w[i].b=*log++;
            for(auto& e:h[i])e=*log++;
        }
    }
    void save(double* log){
        for(int i=0;i<n;i++){
            for(auto& q:w[i].q)for(auto& row:q)for(auto e:row)*log++=e;
            *log++=w[i].a;*log++=w[i].b;
            for(auto e:h[i])*log++=e;
        }
    }
    void step(const Ports& p,const double* data,double* forecast,double* loss,bool learn,bool choose){
        run(w,h,p,data,false,tape.data(),forecast,loss);
        for(int i=0;i<n;i++){
            h[i]=tape[(B-1)*n+i].y;
            grad[i]={};back[i]={};cost[i]={};
        }
        if(!learn)return;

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
                if(choose){
                    cost[i][0]=sq(op.a);
                    for(int a=0;a<D;a++){
                        double v=op.q[1][a][0]*s*op.q[0][0][0];
                        for(int l=1;l<D;l++)v+=op.q[1][a][l]*op.q[0][l][0];
                        mean+=cost[i][a]*(1-sq(v));
                    }
                    mean/=8;
                    ctx[idx]={input,mean};
                }
                for(int l=1;l<D;l++){
                    int src=l<=4?i:(i+n-1)%n;
                    double val=input[l];
                    if(i%2&&l==8){int a=p[i/2];src=2*(abs(a)-1);if(a<0)val=-val;}
                    delta[src][l]=val;price[src][l]=mean;
                }
            }
            back.swap(delta);cost.swap(price);
        }
        for(int i=0;i<n;i++){
            auto& op=w[i];auto& g=grad[i];
            for(int a=0;a<2;a++)rotate_map<D>(op.q[a],g.q[a],Orth);
            op.a+=.2*limit(g.a/B);op.b+=.2*limit(g.b/B);
        }
    }
    Trial bid(int i,int j){
        // i and j are receiving sites. j provides the prospective value.
        double cross=0,charge=0,incumbent=0;
        V pos[2]{},neg[2]{};
        for(int t=0;t<B;t++){
            auto& z=ctx[t*n+i];auto& x=tape[t*n+i].u;
            double m=x[8],v=tape[t*n+j].u[8],q=z.g[8]+z.u*m;
            cross+=v*q;charge+=.5*z.u*(v*v-m*m);incumbent+=m*q;
            for(int a=0;a<8;a++){
                pos[t/32][a]+=v*(z.g[a]+z.u*x[a]);
                neg[t/32][a]+=x[a]*q;
            }
        }
        double s=cross>=0?1:-1,ag=0,mag=0;
        for(int a=0;a<8;a++){
            double l=(s*pos[0][a]-neg[0][a])/32;
            double r=(s*pos[1][a]-neg[1][a])/32;
            ag+=l*r;mag+=.5*(l*l+r*r);
        }
        return {s,(abs(cross)-charge-incumbent)/B,.2*ag,.2*mag};
    }
};
extern "C" void live102(int n,int nb,int mode,const double* x,const double* start,const int* schedule,
    int* ports,double* pred,double* bids,double* log,double* debug){
    System sys(n);sys.restore(start);
    int k=n/2;
    Ports p(ports,ports+k);
    for(int b=0;b<nb;b++){
        copy(p.begin(),p.end(),ports+b*k);
        sys.step(p,x+b*B*n,pred+b*B*n,nullptr,true,true);
        if(log)sys.save(log+b*n*173);
        if(debug)for(int t=0;t<B;t++)for(int i=1;i<n;i+=2){
            int idx=t*n+i;
            double* row=debug+((b*B+t)*k+i/2)*19;
            for(auto v:sys.tape[idx].u)*row++=v;
            for(auto v:sys.ctx[idx].g)*row++=v;
            *row=sys.ctx[idx].u;
        }
        for(int j=0;j<k;j+=2){
            int a=schedule[b*k+j],c=schedule[b*k+j+1];
            int i=2*a+1,l=2*c+1;
            Trial y=sys.bid(i,l),z=sys.bid(l,i),u=sys.bid(i,i),v=sys.bid(l,l);
            double* row=bids+((b*k+j)/2)*5;
            row[0]=y.sign;row[1]=z.sign;
            row[2]=y.immediate+z.immediate-u.immediate-v.immediate;
            row[3]=y.agree+z.agree-u.agree-v.agree;
            row[4]=y.magnitude+z.magnitude-u.magnitude-v.magnitude;
            if(row[2]+(mode==1?0:row[mode==0?3:4])>0){
                swap(p[a],p[c]);p[a]*=y.sign;p[c]*=z.sign;
            }
        }
    }
}
extern "C" void branch102(int n,int nb,const double* x,const double* start,const int* initial,
    int learn,double* pred,double* loss,double* log){
    System sys(n);sys.restore(start);
    Ports p(initial,initial+n/2);
    for(int b=0;b<nb;b++){
        sys.step(p,x+b*B*n,pred+b*B*n,loss+b*n,learn,false);
        if(log)sys.save(log+b*n*173);
    }
}
}
