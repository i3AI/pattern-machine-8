// These interventions are applied to the read path only. No target fitting.
#include "../../pm8/reciprocal.cpp"
extern "C" void inspect(int n,int start,const double* init,const int* schedule,const double* pairs,
                       const double* views,double* results,double* ratio){
    using namespace pm;
    Population net;
    for(int i=0;i<3;i++)for(int k=0;k<6;k++){
        net.w[i][k]=net.anchor[i][k]=net.reader[i][k]=init[i*6+k];
        net.sender[i][k]=init[18+i*6+k];
    }
    for(int t=0;t<n;t++){
        if(t>=start){
            int r=t-start;
            double norms[3]{};
            Ports adjusted=net.w;
            for(int i=0;i<3;i++){
                for(double v:net.w[i])norms[i]+=v*v;
                norms[i]=std::sqrt(norms[i]);
            }
            double scale=norms[1]/std::sqrt(norms[0]*norms[2]);
            ratio[r]=scale;
            for(int i=0;i<3;i++)for(double& v:adjusted[i])
                v*=i==1?1/std::sqrt(scale):std::sqrt(scale);
            for(int d=0;d<6;d++){
                int i=src[d],j=dst[d];
                V x{};
                std::copy_n(views+9*t+3*i,3,x.data());
                auto send=[](const Ports& ports,int a,int b,V u){
                    return read<2>(ports[b],emit<2>(ports[a],u));
                };
                V original=send(net.w,i,j,x);
                V balanced=send(adjusted,i,j,x);
                V bridge=original;
                if(d<2){
                    V y=send(net.w,i,1,x);
                    for(double& v:y)v=q(v,7,.3);
                    bridge=send(net.w,1,j,y);
                }
                for(int k=0;k<3;k++){
                    auto p=results+(r*6+d)*9;
                    p[k]=original[k];p[3+k]=balanced[k];p[6+k]=bridge[k];
                }
            }
        }
        V a{},b{};
        std::copy_n(pairs+6*t,3,a.data());
        std::copy_n(pairs+6*t+3,3,b.data());
        net.update(schedule[t],a,b,false);
    }
}
