// 122 base, with simultaneous transfers at the existing release. See 125/DESIGN.md.
// Reuse the disjoint exterior transport in 120. The D rows are unused.
#include "plane.cpp"
namespace ShareRule {
using namespace Plane;
using Stat=array<double,2>;
// The last site in the weight arrays is the Bridge reader, outside the tree.
extern "C" double trade125(int n,const double* data,const Map* T,Row* weights,
  Stat* estimate,double* history,Vec* previous,Moments* moment,double* forecasts,
  Stat* products,Stat* tail,double* gains,Row* log,double* samples,
  const int* capture,double* debug,
  int method,const int* order,const int* shuffle,double* accept,Stat* trials,Row* offers){
    int ns=n/2-1,root=ns-1,top=4*root,dim=4*ns;
    Route X(root,T,0),Y(root,T,2);
    vector<double> x(dim),y(dim),res(dim),base(dim),f(dim+4),c(dim+4);
    vector<double> p(dim),z(dim),bridge(dim),unit(dim);
    vector<Row> grad(dim+4);
    vector<Row> delta(dim);
    vector<double> merit(ns);
    double worst=0;
    for(int b=0;b<16;b++){
        // All proposals are simultaneous. The root has no partner.
        if(offers)std::copy_n(weights,dim,offers+b*dim);
        auto trial=trials+b*ns;
        for(int count=n/4,start=0;count>1;start+=count,count/=2){
            for(int k=0;k<4;k++)for(int col=0;col<9;col++){
                double mean=0;
                if(method==3){
                    for(int i=start;i<start+count;i++)mean+=weights[4*i+k][col];
                    mean/=count;
                }
                for(int i=start;i<start+count;i++){
                    int j=4*i+k,peer=order[b*ns+i];
                    double v=method==3?mean:weights[4*peer+k][col];
                    delta[j][col]=(method==4 && col!=8)?0.:v-weights[j][col];
                }
            }
        }
        std::fill(grad.begin(),grad.end(),Row{});
        double* g=gains+b*(ns+1);
        auto stat=products+b*(ns+1);
        for(int i=0;i<=ns;i++)
            g[i]=estimate[i][1]>0?std::clamp(estimate[i][0]/estimate[i][1],0.,1.):0.;
        for(int t=b*32;t<(b+1)*32;t++){
            std::copy_n(data+t*n,n,x.begin());
            for(int i=0;i<root;i++)for(int k=0;k<2;k++)
                x[n+2*i+k]=dot(T[i][k],x.data()+4*i);
            for(int i=0;i<=ns;i++)for(int a=0;a<4;a++){
                int l=4*std::min(i,root),j=4*i+a;
                f[j]=weights[j][8];
                for(int k=0;k<4;k++)f[j]+=weights[j][k]*x[l+k]+weights[j][4+k]*history[l+k];
                c[j]=g[i]*f[j];
            }
            for(int k=0;k<4;k++){
                p[top+k]=c[top+k];z[top+k]=0;
                bridge[top+k]=c[dim+k];unit[top+k]=f[top+k];
            }
            for(int i=root-1;i>=0;i--)for(int k=0;k<4;k++){
                int j=4*i+k,u=n+2*i;
                double a=T[i][2][k],h=T[i][3][k];
                p[j]=c[j]+a*p[u]+h*p[u+1];
                z[j]=c[j]+a*z[u]+h*z[u+1];
                bridge[j]=(j<n?c[j]:0)+a*bridge[u]+h*bridge[u+1];
                unit[j]=f[j]+a*unit[u]+h*unit[u+1];
            }
            for(int k=0;k<n;k++){
                forecasts[t*n+k]=p[k];forecasts[(512+t)*n+k]=c[k];
                forecasts[(1024+t)*n+k]=bridge[k];forecasts[(1536+t)*n+k]=z[k];
                forecasts[(2048+t)*n+k]=unit[k];
            }
            // Only now consult the observation. Upper labels use the issued
            // lower contributions, including their causal strengths.
            std::copy_n(data+(t+1)*n,n,y.begin());
            for(int i=0;i<ns;i++){
                for(int k=0;k<4;k++){
                    int j=4*i+k;res[j]=y[j]-c[j];
                    if(j<n)base[j]=res[j];
                }
                if(i<root)for(int k=0;k<2;k++){
                    y[n+2*i+k]=dot(T[i][2+k],res.data()+4*i);
                    base[n+2*i+k]=dot(T[i][2+k],base.data()+4*i);
                }
            }
            double actual=0,total=0;
            for(int k=0;k<n;k++)actual+=sq(y[k])-sq(y[k]-p[k]);
            for(int i=0;i<=ns;i++)for(int k=0;k<4;k++){
                int l=4*std::min(i,root),j=4*i+k;
                double target=i==ns?base[top+k]:y[j],e=target-f[j];
                stat[i][0]+=f[j]*target;stat[i][1]+=sq(f[j]);
                if(t==511){tail[i][0]+=f[j]*target;tail[i][1]+=sq(f[j]);}
                if(i<ns)total+=2*c[j]*target-sq(c[j]);
                for(int u=0;u<4;u++){
                    grad[j][u]+=e*x[l+u];grad[j][4+u]+=e*history[l+u];
                }
                grad[j][8]+=e;
                if(i<root){
                    double d=delta[j][8];
                    for(int k=0;k<4;k++)d+=delta[j][k]*x[l+k]+delta[j][4+k]*history[l+k];
                    trial[i][0]+=d*e;trial[i][1]+=d*d;
                }
            }
            worst=std::max(worst,std::abs(total-actual)/(1+std::abs(actual)));
            X.measure(n,root,x);Y.measure(n,root,y);
            for(int i=0;i<root;i++){
                auto &m=moment[(t/256)*root+i];
                for(int k=0;k<4;k++){
                    int j=4*i+k;
                    for(int u=0;u<4;u++){
                        m[0][k][u]+=x[j]*Y.ext[i][u];m[0][k][4+u]+=history[j]*Y.ext[i][u];
                        m[1][k][u]+=res[j]*X.ext[i][u];m[1][k][4+u]+=res[j]*previous[i][u];
                    }
                }
                previous[i]=X.ext[i];
            }
            if(capture[t]>=0){
                int ix=capture[t];
                std::copy_n(weights,dim+4,log+ix*(dim+4));
                double* ptr=samples+ix*4*(dim+4);
                std::copy_n(x.begin(),dim,ptr);std::copy_n(history,dim,ptr+dim+4);
                std::copy_n(f.begin(),dim+4,ptr+2*(dim+4));
                std::copy_n(y.begin(),dim,ptr+3*(dim+4));
                std::copy_n(base.data()+top,4,ptr+3*(dim+4)+dim);
            }
            if(debug){
                double* d=debug+t*4*dim;
                std::copy_n(f.begin(),dim,d);std::copy_n(y.begin(),dim,d+dim);
                std::copy_n(base.begin(),dim,d+2*dim);std::copy_n(x.begin(),dim,d+3*dim);
            }
            std::copy_n(x.begin(),dim,history);
        }
        for(int i=0;i<root;i++){
            double u=trial[i][1]>0?std::clamp(trial[i][0]/trial[i][1],0.,.5):0.;
            if(method==1 || (method==6 && i>=n/4))u=0.;
            if(method==2)u=.25;
            if(method==3)u=.5;
            merit[i]=u;
        }
        for(int j=0;j<dim+4;j++)for(int k=0;k<9;k++)
            weights[j][k]+=.12*std::clamp(grad[j][k]/32,-1.,1.);
        for(int i=0;i<root;i++){
            double a=method==5?merit[shuffle[b*ns+i]]:merit[i];
            accept[b*ns+i]=a;
            for(int j=4*i;j<4*i+4;j++)for(int k=0;k<9;k++)weights[j][k]+=a*delta[j][k];
        }
        for(int i=0;i<=ns;i++)for(int k=0;k<2;k++)
            estimate[i][k]=.75*estimate[i][k]+stat[i][k]/128;
    }
    return worst;
}
}
