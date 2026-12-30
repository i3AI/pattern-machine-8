// Drive the unchanged 033 model with probes on every tick and no privileged data.
#include "../../pm8/modulation.cpp"
extern "C" void compare34(const double* X,const double* y,const double* init,
                          const int* schedule,float* out,double* state){
    using namespace modulation;
    Model net;
    for(int u=0;u<12;u++)for(int i=0;i<2;i++)
        net.init[u/4][u%4][i]=net.w[u/4][u%4][i]=init[2*u+i];
    for(int t=0;t<12288;t++){
        if(t%1024==0){net.snapshot(state);state+=352;}
        std::array<V,12> x{};
        for(int i=0;i<12;i++)x[i]={X[24*t+2*i],X[24*t+2*i+1]};
        const double* obs=y+12*t;
        double code[4];
        for(int d:{4,5,schedule[t]}){
            int a=from[d]*4;
            auto p=net.predict(d,x.data()+a,obs+a,x.data()+a,obs+a,x.data()+4*to[d],false,code);
            for(int j:{Shared,Relay})for(double z:p[j])*out++=z;
            if(d<4)net.train(d,x.data(),obs,p,code);
        }
    }
    net.snapshot(state);
}
