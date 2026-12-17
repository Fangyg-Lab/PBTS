#include <cmath>
#include <random>
#include <cstdint>

static void force(const double* r,const double* center,const double* k,int dim,double h,double wall,int model,double* f){
    double x=r[0],y=r[1];
    if(model==1){ f[0]=-12*x-4*y; f[1]=-4*x-20*y; }
    else {
        f[0]=-(4*1.34549*x*x*x+3*1.90211*x*x*y+2*3.92705*x*y*y-2*6.44246*x-1.90211*y*y*y+5.58721*y+1.33481);
        f[1]=-(1.90211*x*x*x+2*3.92705*x*x*y-3*1.90211*x*y*y+5.58721*x+4*1.34549*y*y*y-2*5.55754*y+0.904586);
    }
    for(int j=0;j<dim;j++){
        double q=r[j]-center[j];
        f[j]+=k[j];
        if(q>h)f[j]-=2*wall*(q-h);
        if(q< -h)f[j]-=2*wall*(q+h);
    }
}
extern "C" void evaluate_force(const double* r,const double* c,const double* k,int dim,double h,double wall,int model,double* f){force(r,c,k,dim,h,wall,model,f);}
extern "C" int simulate(double* r,double* v,const double* c,const double* k,int dim,double h,double wall,int model,int steps,double dt,double gamma,int stride,uint64_t seed,double* out){
    std::mt19937_64 gen(seed);std::normal_distribution<double> normal(0.0,1.0);
    double damp=std::exp(-gamma*dt),noise=std::sqrt(1-damp*damp),f[2];
    force(r,c,k,dim,h,wall,model,f);
    int frame=0;
    for(int n=0;n<=steps;n++){
        if(n%stride==0){for(int j=0;j<2;j++){out[4*frame+j]=r[j];out[4*frame+2+j]=v[j];}frame++;}
        if(n==steps)break;
        for(int j=0;j<2;j++){
            v[j]+=.5*dt*f[j];r[j]+=.5*dt*v[j];
            v[j]=damp*v[j]+noise*normal(gen);r[j]+=.5*dt*v[j];
        }
        force(r,c,k,dim,h,wall,model,f);
        for(int j=0;j<2;j++)v[j]+=.5*dt*f[j];
        if(!std::isfinite(r[0]+r[1]+v[0]+v[1]) || std::abs(r[0])+std::abs(r[1])>100)return -1;
    }
    return frame;
}
