// Scalar prediction on every tick. One row of output precedes the next input.
#include <algorithm>
#include <cmath>
#include <array>
#include <cstddef>
namespace continuous {
constexpr int K=8, D=1+K+K*(K+1)/2;
template<int W> struct History {
    double h[W*K]{};
    void push(double x,double* z){
        for(int i=W*K-1;i>0;i--)h[i]=h[i-1];
        h[0]=x;
        z[0]=1;
        for(int j=0;j<K;j++){
            double sum=0;
            for(int i=0;i<W;i++)sum+=h[W*j+i];
            z[1+j]=sum/W;
        }
        int k=1+K;
        for(int i=1;i<=K;i++)for(int j=i;j<=K;j++)
            z[k++]=z[i]*z[j]*(i==j?1.:std::sqrt(2.));
    }
};
template<int Dims=D> struct Unit {
    std::array<double,Dims> weights{},features{};
    double pred=0;
    double read(const double* z)const{
        double p=0;
        for(int j=0;j<Dims;j++)p+=weights[j]*z[j];
        return std::clamp(p,-2.,2.);
    }
    double issue(){return pred=read(features.data());}
    void learn(double observed){
        double norm=1;
        for(double z:features)norm+=z*z;
        const double alpha=.16*(observed-pred)/norm;
        for(int j=0;j<Dims;j++)weights[j]+=alpha*features[j];
    }
};
enum {Local,Error,Reading,Same,Late,Flat,OldErr,OldRead,Copy,Zero,Models};
}
extern "C" void stream(int n,int snapshot,const double* x,double* forecasts,double* weights){
    using namespace continuous;
    History<1> raw,fast;
    History<4> slow,wide;
    Unit<> lo,hi,control,quick,first,alt;
    Unit<2*D> joint;
    for(int t=0;t<=n;t++){
        double e=x[t]-lo.pred;
        const double delayed=hi.pred;
        if(t){
            lo.learn(x[t]);
            hi.learn(e);
            control.learn(e);
            quick.learn(e);
            joint.learn(x[t]);
        }
        if(t==snapshot){
            first.weights=hi.weights;
            alt.weights=control.weights;
        }
        if(t==snapshot||t==n){
            auto* target=weights+(t==n?2*D:0);
            std::copy_n(hi.weights.data(),D,target);
            std::copy_n(control.weights.data(),D,target+D);
        }
        if(t==n)break;
        raw.push(x[t],lo.features.data());
        slow.push(e,hi.features.data());
        wide.push(x[t],control.features.data());
        fast.push(e,quick.features.data());
        std::copy_n(lo.features.data(),D,joint.features.data());
        std::copy_n(control.features.data(),D,joint.features.data()+D);
        double* row=forecasts+t*Models;
        const double p=row[Local]=lo.issue();
        row[Error]=p+hi.issue();
        row[Reading]=p+control.issue();
        row[Same]=p+quick.issue();
        row[Late]=p+delayed;
        row[Flat]=joint.issue();
        row[OldErr]=t<snapshot?row[Error]:p+first.read(hi.features.data());
        row[OldRead]=t<snapshot?row[Reading]:p+alt.read(control.features.data());
        row[Copy]=x[t];
        row[Zero]=0;
    }
}
