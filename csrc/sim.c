/* Simulators of the deterministic and lattice systems of FracMotif-15K. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef struct{uint64_t s[4];}rng;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void seed(rng*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);}
static inline uint64_t nx(rng*r){uint64_t*s=r->s,o=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return o;}
static inline double un(rng*r){return (nx(r)>>11)*0x1.0p-53;}
static inline uint32_t bel(rng*r,uint32_t n){return (uint32_t)(((nx(r)>>32)*(uint64_t)n)>>32);}

double sim_logistic(double r,double x,long burn,long N,double*o){ double L=0; for(long i=0;i<burn;i++) x=r*x*(1-x);
  for(long i=0;i<N;i++){ o[i]=x; double g=fabs(r*(1-2*x)); L+=log(g<1e-300?1e-300:g); x=r*x*(1-x);} return L/N; }
double sim_tent(double mu,double x,long burn,long N,double*o){ for(long i=0;i<burn;i++) x=mu*(x<0.5?x:1-x);
  for(long i=0;i<N;i++){ o[i]=x; x=mu*(x<0.5?x:1-x);} return log(mu); }
double sim_henon(double a,double b,double x,double y,long burn,long N,double*o){ double u=1,v=0,L=0; long cnt=0;
  for(long i=0;i<burn+N;i++){ if(i>=burn) o[i-burn]=x; double nu=-2*a*x*u+v,nv=b*u; double X=1-a*x*x+y; y=b*x; x=X;
    double g=hypot(nu,nv); u=nu/g; v=nv/g; if(i>=burn){L+=log(g);cnt++;} if(fabs(x)>1e6) return NAN; } return L/cnt; }
/* flows: type 0 Lorenz(sigma,rho,beta), 1 Rossler(a,b,c); RK4, tangent vector for the exponent */
static void fl(int ty,const double*p,const double*x,const double*v,double*f,double*g){
  if(ty==0){ f[0]=p[0]*(x[1]-x[0]); f[1]=x[0]*(p[1]-x[2])-x[1]; f[2]=x[0]*x[1]-p[2]*x[2];
    g[0]=p[0]*(v[1]-v[0]); g[1]=v[0]*(p[1]-x[2])-x[0]*v[2]-v[1]; g[2]=v[0]*x[1]+x[0]*v[1]-p[2]*v[2]; }
  else { f[0]=-x[1]-x[2]; f[1]=x[0]+p[0]*x[1]; f[2]=p[1]+x[2]*(x[0]-p[2]);
    g[0]=-v[1]-v[2]; g[1]=v[0]+p[0]*v[1]; g[2]=v[2]*(x[0]-p[2])+x[2]*v[0]; } }
double sim_flow(int ty,const double*p,const double*x0,double dt,long sub,long burn,long N,double*o){
  double x[3],v[3]={1,0.3,-0.2}; memcpy(x,x0,24); double L=0; 
  for(long i=-burn;i<N;i++){ if(i>=0) o[i]=x[0];
    for(long s=0;s<sub;s++){ double k[4][3],l[4][3],y[3],w[3]; fl(ty,p,x,v,k[0],l[0]);
      for(int q=1;q<4;q++){ double h=q==3?dt:dt/2; for(int c=0;c<3;c++){y[c]=x[c]+h*k[q-1][c]; w[c]=v[c]+h*l[q-1][c];} fl(ty,p,y,w,k[q],l[q]); }
      for(int c=0;c<3;c++){ x[c]+=dt/6*(k[0][c]+2*k[1][c]+2*k[2][c]+k[3][c]); v[c]+=dt/6*(l[0][c]+2*l[1][c]+2*l[2][c]+l[3][c]); } }
    double g=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); for(int c=0;c<3;c++) v[c]/=g; if(i>=0) L+=log(g); }
  return L/(N*sub*dt); }
/* Mackey-Glass: RK4 with cubic-Hermite delayed values; tangent history for the exponent */
double sim_mg(double beta,double gam,double nn,double tau,int m,long sub,long burn,long N,uint64_t sd,double*o){
  double dt=tau/m; rng r; seed(&r,sd); long tot=(burn+N)*sub+m+2; double*x=malloc(8*tot),*f=malloc(8*tot),*v=malloc(8*tot),*fv=malloc(8*tot);
  double c0=0.6+0.8*un(&r); double ph=6.283185307179586*un(&r);
  for(int i=0;i<=m;i++){ x[i]=c0+0.1*sin(ph+6.2831853*i/m); v[i]=un(&r)-0.5; f[i]=0.1*6.2831853/tau*cos(ph+6.2831853*i/m); fv[i]=0; }
  double L=0; long T0=burn*sub; 
  #define G(z) (beta*(z)/(1+pow((z),nn)))
  #define DG(z) (beta*(1+(1-nn)*pow((z),nn))/((1+pow((z),nn))*(1+pow((z),nn))))
  for(long i=m;i<tot-1;i++){ long j=i-m; double xa=x[j],xb=x[j+1],xm=(xa+xb)/2+dt/8*(f[j]-f[j+1]); double va=v[j],vb=v[j+1],vm=(va+vb)/2+dt/8*(fv[j]-fv[j+1]);
    double k1=G(xa)-gam*x[i],k2=G(xm)-gam*(x[i]+dt/2*k1),k3=G(xm)-gam*(x[i]+dt/2*k2),k4=G(xb)-gam*(x[i]+dt*k3);
    double l1=DG(xa)*va-gam*v[i],l2=DG(xm)*vm-gam*(v[i]+dt/2*l1),l3=DG(xm)*vm-gam*(v[i]+dt/2*l2),l4=DG(xb)*vb-gam*(v[i]+dt*l3);
    f[i]=k1; fv[i]=l1; x[i+1]=x[i]+dt/6*(k1+2*k2+2*k3+k4); v[i+1]=v[i]+dt/6*(l1+2*l2+2*l3+l4); f[i+1]=G(x[j+1])-gam*x[i+1]; fv[i+1]=DG(x[j+1])*v[i+1-m]-gam*v[i+1];
    if((i-m+1)%m==0){ double g=0; for(long q=i+1-m;q<=i+1;q++) g+=v[q]*v[q]; g=sqrt(g/(m+1)); for(long q=i+1-m;q<=i+1;q++){v[q]/=g;fv[q]/=g;} if(i-m>=T0) L+=log(g); } }
  for(long i=0;i<N;i++) o[i]=x[m+(burn+i)*sub];
  double T=(tot-1-m-T0)*dt; free(x);free(f);free(v);free(fv); return L/T; }
/* Caputo system of order q, Adams-Bashforth-Moulton (Diethelm-Ford-Freed), full memory.
   ty 0 Lorenz; ty 2 linear test D^q y=-y in every component */
static void ff(int ty,const double*p,const double*x,double*f){ if(ty==0){f[0]=p[0]*(x[1]-x[0]); f[1]=x[0]*(p[1]-x[2])-x[1]; f[2]=x[0]*x[1]-p[2]*x[2];} else {f[0]=-x[0];f[1]=-x[1];f[2]=-x[2];} }
void sim_frac(int ty,const double*p,double q,const double*x0,double h,long n,double*X){
  double*F=malloc(8*3*(n+1)),*b=malloc(8*(n+2)),*a=malloc(8*(n+2)); double*F0=F,*F1=F+(n+1),*F2=F+2*(n+1);
  double hq=pow(h,q),cb=hq/tgamma(q+1),ca=hq/tgamma(q+2);
  /* reversed storage of weights so inner loops are straight dot products */
  for(long k=0;k<=n;k++){ b[n-k]=pow(k+1.0,q)-pow((double)k,q); a[n-k]=pow(k+2.0,q+1)+pow((double)k,q+1)-2*pow(k+1.0,q+1); }
  double x[3]; memcpy(x,x0,24); double f[3]; ff(ty,p,x,f); F0[0]=f[0];F1[0]=f[1];F2[0]=f[2]; X[0]=x[0];X[1]=x[1];X[2]=x[2];
  for(long j=0;j<n;j++){ double P0=0,P1=0,P2=0,C0=0,C1=0,C2=0; const double*bb=b+n-j,*aa=a+n-j;
    for(long k=1;k<=j;k++){ double u=F0[k],v=F1[k],w=F2[k],B=bb[k],A=aa[k]; P0+=B*u;P1+=B*v;P2+=B*w;C0+=A*u;C1+=A*v;C2+=A*w; }
    P0+=bb[0]*F0[0];P1+=bb[0]*F1[0];P2+=bb[0]*F2[0];
    double a0=pow((double)j,q+1)-(j-q)*pow(j+1.0,q); C0+=a0*F0[0];C1+=a0*F1[0];C2+=a0*F2[0];
    double y[3]={x0[0]+cb*P0,x0[1]+cb*P1,x0[2]+cb*P2}; ff(ty,p,y,f);
    for(int it=0;it<1;it++){ y[0]=x0[0]+ca*(C0+f[0]); y[1]=x0[1]+ca*(C1+f[1]); y[2]=x0[2]+ca*(C2+f[2]); ff(ty,p,y,f); }
    F0[j+1]=f[0];F1[j+1]=f[1];F2[j+1]=f[2]; double*o=X+3*(j+1); o[0]=y[0];o[1]=y[1];o[2]=y[2]; }
  free(F);free(b);free(a); }
/* 2D Ising, random-site Glauber dynamics, periodic; magnetisation per site once per sweep */
void sim_ising(int L,double T,long burn,long N,uint64_t sd,double*o){ rng r; seed(&r,sd); int n=L*L; int8_t*s=malloc(n); int M=0;
  int up=un(&r)<0.5?1:-1; for(int i=0;i<n;i++){ s[i]=T<2.2?up:(un(&r)<0.5?1:-1); M+=s[i]; }
  double pr[9]; for(int e=-4;e<=4;e++) pr[e+4]=1/(1+exp(-2.0*e/T));
  for(long t=-burn;t<N;t++){ for(int k=0;k<n;k++){ int i=bel(&r,n),x=i%L,y=i/L; int e=s[y*L+(x+1)%L]+s[y*L+(x+L-1)%L]+s[((y+1)%L)*L+x]+s[((y+L-1)%L)*L+x];
      int ns=un(&r)<pr[e+4]?1:-1; M+=ns-s[i]; s[i]=ns; } if(t>=0) o[t]=(double)M/n; } free(s); }
/* ASEP ring, random sequential; observable sum_i (i/L) n_i once per sweep */
/* Recorded value: sum of the particle positions divided by the ring length L, that is, K/L times the arithmetic mean position. */
void sim_asep(int L,int K,double p,long burn,long N,uint64_t sd,double*o){ rng r; seed(&r,sd); int8_t*n=calloc(L,1); int c=0; while(c<K){int i=bel(&r,L); if(!n[i]){n[i]=1;c++;}}
  long S=0; for(int i=0;i<L;i++) if(n[i]) S+=i;
  for(long t=-burn;t<N;t++){ for(int k=0;k<L;k++){ int i=bel(&r,L); if(!n[i]) continue; int j=un(&r)<p?(i+1)%L:(i+L-1)%L; if(!n[j]){n[i]=0;n[j]=1;S+=j-i;} } if(t>=0) o[t]=(double)S/L; } free(n); }
