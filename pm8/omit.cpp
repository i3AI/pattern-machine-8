#include "duplex.cpp"
namespace Probe {
using namespace Duplex;
extern "C" double omit130(int n,const double* data,const double* label,const Map* A,Row* w,
    Stat* e,double* h,Vec* v,Moments* m,const Down* R,double* out,const int* groups,double* saved){
    Tree P(n,A,w,e,h,v,m,R);
    vector<double> u(n),last(P.dim);
    double deviation=0;
    for(int t=0;t<512;t++){
        auto x=data+t*n;
        auto role=groups+(t/16)*n/4;
        auto f=out+t*4*n;
        std::copy_n(h,P.dim,last.begin());
        for(int b=1;b<=3;b++){
            for(int i=0;i<n;i++){
                bool keep=b<3 && (role[i/16*4]/2==1)==(b==1);
                u[i]=keep?x[i]:0.;
            }
            double* cache=saved+(b-1)*P.dim;
            std::copy_n(cache,P.dim,h);
            P.predict(t,u.data());
            std::copy_n(P.p.data(),n,f+b*n);
            std::copy_n(P.x.data(),P.dim,cache);
        }
        std::copy_n(last.data(),P.dim,h);
        P.predict(t,x);
        std::copy_n(P.p.data(),n,f);
        for(int i=0;i<n;i++)deviation=std::max(deviation,std::abs(f[i]+f[3*n+i]-f[n+i]-f[2*n+i]));
        P.observe(t,label+t*n);
    }
    return std::max(P.worst,deviation);
}
extern "C" void evaluate130(int n,const double* obs,const double* f,const int* region,double* state,double* scores){
    for(int a=0;a<512;a++)for(int i=0;i<n/4;i++){
        auto s=state+2*i;double sum=0,en=0;
        double g=s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;
        for(int t=32*a;t<32*a+32;t++){
            auto u=obs+4*n*t+4*i,p=u+n,y=p+n,b=y+n;
            for(int j=0;j<4;j++){
                int h=4*i+j;
                auto stat=scores+(a/16)*5;
                bool selected=region[(a/16)*n+h]==3;
                for(int k=0;k<4;k++){
                    auto row=f+(a*4+k)*4*n+4*h;
                    double v=0;for(int z=0;z<4;z++)v+=.5*row[z]*u[z];
                    if(!k){sum+=b[j]*(y[j]-p[j])*v;en+=b[j]*sq(v);}
                    if(selected)stat[k]+=sq(y[j]-std::clamp(p[j]+g*v,-1.,1.));
                }
                if(selected)stat[4]+=sq(y[j]-p[j]);
            }
        }
        s[0]=.75*s[0]+sum;s[1]=.75*s[1]+en;
    }
}
}
