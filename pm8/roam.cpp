// Continuous 122 hierarchy, conserved local competitions in 126/DESIGN.md.
// Reuse the disjoint exterior transport in 120. The D rows are unused.
#include "plane.cpp"
namespace Dormant {
using namespace Plane;
using Stat=array<double,2>;
// The last site in the weight arrays is the Bridge reader, outside the tree.
extern "C" double roam126(int n,const double* data,const Map* T,Row* weights,
  Stat* estimate,double* history,Vec* previous,Moments* moment,double* forecasts,
  Stat* products,Stat* tail,double* gains,Row* log,double* samples,
  const int* capture,double* debug,
  int method,const int* order,const int* shuffle,double* accept,Stat* trials,Row* spare,Row* hold,double* alternate,Row* offers){
    int ns=n/2-1,root=ns-1,top=4*root,dim=4*ns;
    Route X(root,T,0),Y(root,T,2);
    vector<double> x(dim),y(dim),res(dim),base(dim),f(dim+4),c(dim+4);
    vector<double> p(dim),z(dim),bridge(dim),unit(dim);
    vector<Row> grad(dim+4);
    vector<Row> next(dim),rest(dim),grad2(dim);
    vector<double> merit(ns);
    double worst=0;
    for(int b=0;b<16;b++){
        if(offers){
            std::copy_n(weights,dim,offers+2*b*dim);
            std::copy_n(spare,dim,offers+(2*b+1)*dim);
        }
        auto trial=trials+b*ns;
        std::fill(grad2.begin(),grad2.end(),Row{});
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
                if(i<ns){
                    double trialf=spare[j][8],alt=hold[j][8];
                    for(int k=0;k<4;k++){
                        trialf+=spare[j][k]*x[l+k]+spare[j][4+k]*history[l+k];
                        alt+=hold[j][k]*x[l+k]+hold[j][4+k]*history[l+k];
                    }
                    double e2=target-trialf;
                    for(int u=0;u<4;u++){
                        grad2[j][u]+=e2*x[l+u];grad2[j][4+u]+=e2*history[l+u];
                    }
                    grad2[j][8]+=e2;
                    trial[i][0]+=e*e;trial[i][1]+=e2*e2;
                    alternate[b*ns+i]+=sq(target-alt);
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
        for(int i=0;i<ns;i++)merit[i]=method!=1 && method!=4 && trial[i][1]<trial[i][0];
        for(int i=0;i<ns;i++){
            bool switcher=merit[method==5?shuffle[b*ns+i]:i];
            accept[b*ns+i]=switcher;
            for(int j=4*i;j<4*i+4;j++){
                rest[j]=switcher?weights[j]:spare[j];
                for(int k=0;k<9;k++){
                    hold[j][k]=weights[j][k]+.12*std::clamp(grad[j][k]/32,-1.,1.);
                    next[j][k]=switcher?spare[j][k]+.12*std::clamp(grad2[j][k]/32,-1.,1.):hold[j][k];
                }
            }
        }
        for(int i=0;i<ns;i++){
            int peer=method==2 || (method==6 && i>=n/4)?i:order[b*ns+i];
            for(int k=0;k<4;k++){
                int j=4*i+k,pj=4*peer+k;
                weights[j]=next[j];
                spare[j]=method==3 && i<root?next[pj]:rest[pj];
            }
        }
        if(method==4){
            for(int count=n/4,start=0;count>1;start+=count,count/=2)
                for(int k=0;k<4;k++)for(int col=0;col<9;col++){
                    double mean=0;
                    for(int i=start;i<start+count;i++)mean+=next[4*i+k][col];
                    for(int i=start;i<start+count;i++)weights[4*i+k][col]=mean/count;
                }
        }
        for(int j=dim;j<dim+4;j++)for(int k=0;k<9;k++)
            weights[j][k]+=.12*std::clamp(grad[j][k]/32,-1.,1.);
        for(int i=0;i<=ns;i++)for(int k=0;k<2;k++)
            estimate[i][k]=.75*estimate[i][k]+stat[i][k]/128;
    }
    return worst;
}
}
