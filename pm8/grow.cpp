// Instrument the already audited 108 implementation without changing its learner.
#include "tower.cpp"
namespace Tower {
extern "C" void grow109(int n,int blocks,int delay,const double* start,const double* x,
    double* p,const int* cuts,double* replay,double* energy,const int* marks,double* snap,double* probe){
    Net net(n,delay?Delay:One,start);
    for(int b=0;b<=blocks;b++){
        if(marks[b]>=0){
            double* z=snap+marks[b]*(delay?n:n+n/2)*188;
            for(auto& u:net.layers)u.snapshot(z);
        }
        if(b==blocks)break;
        int u=b*n*B;
        if(!delay && cuts[b]>=0){
            auto& layer=net.layers[1];
            auto saved=layer.w;
            // Equivalent to zeroing all five spare inputs, including those in flight.
            for(auto& w:layer.w)for(auto& row:w.q[0])for(int j=4;j<9;j++)row[j]=0;
            net.forward(x+u,replay+cuts[b]*B*n,1);
            layer.w=saved;
        }
        net.forward(x+u,p+u,-1);
        if(!delay && cuts[b]>=0){
            auto& layer=net.layers[1];
            double sum=0.;
            for(int t=0;t<layer.len;t++)for(int i=0;i<layer.n;i++){
                auto& y=layer.event(t,i).f.y;
                for(int j=4;j<9;j++)sum+=y[j]*y[j];
            }
            energy[cuts[b]]=sum/(layer.len*layer.n*5);
        }
        double ignored[18]={};
        net.backward(x+u,p+u,ignored);
        if(delay && cuts[b]>=0){
            double* f=probe+2*cuts[b]*B*n;
            for(int t=0;t<B;t++)for(int i=0;i<n;i++){
                auto& e=net.layers[0].event(t,i);
                f[t*n+i]=e.f.y[4];
                f[(t+B)*n+i]=e.dy[4];
            }
        }
    }
}
}
