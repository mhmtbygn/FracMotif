/* Fast lag statistics for surrogate tests: d = 3 motifs, embedding delay, block scale, Jensen-Shannon divergence at alpha = 1. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
static inline uint64_t mix(uint64_t z){ z+=0x9e3779b97f4a7c15ULL; z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static double xlx(double p){ return p>0?p*log(p):0; }
/* mirror 0: x is a path, and reversal reads the motif backwards. mirror 1: x is a series of increments, which reversal reads backwards with changed sign.
   X: rows x n. out: rows. Ties are ordered by a random number attached to the sample. counts (rows x 6) may be NULL. */
void nl_irrev(const double*X,long rows,long n,int scale,int delay,int lag,int mirror,uint64_t seed,double*out,double*F){
  static const int RR[2][6]={{5,3,4,1,2,0},{0,2,1,4,3,5}}; const int*R=RR[mirror!=0]; long m=n/scale; double*y=malloc(8*m); int*c=malloc(4*m);
  for(long r=0;r<rows;r++){ const double*x=X+r*n+(n-m*scale); uint64_t sd=mix(seed+r);
    if(scale==1) for(long i=0;i<m;i++) y[i]=x[i]; else for(long i=0;i<m;i++){ double s=0; for(int j=0;j<scale;j++) s+=x[i*scale+j]; y[i]=s; }
    long M=m-2*delay,T=M-lag; long h[36]={0},f[6]={0};
    if(T<1){ out[r]=0; continue; }
    #define GT(a,b) (y[a]>y[b]||(y[a]==y[b]&&mix(sd^(uint64_t)(a))>mix(sd^(uint64_t)(b))))
    for(long i=0;i<M;i++){ long a=i+delay,b=i+2*delay; c[i]=2*(GT(i,a)+GT(i,b))+GT(a,b); f[c[i]]++; }
    for(long i=0;i<T;i++) h[6*c[i]+c[i+lag]]++;
    double J=0; for(int i=0;i<6;i++) for(int j=0;j<6;j++){ double p=(double)h[6*i+j]/T,q=(double)h[6*R[j]+R[i]]/T; J+=(xlx(p)+xlx(q))/2-xlx((p+q)/2); }
    out[r]=J>0?J:0; if(F) for(int k=0;k<6;k++) F[6*r+k]=(double)f[k]/M; }
  free(y); free(c); }
/* ASEP ring with the same random stream as sim_asep; six observables per sweep:
   0 sawtooth sum(i n_i)/L, that is, the sum of the particle positions divided by the ring length L and not by the number of particles K (it equals K/L times the arithmetic mean position; a positive factor leaves every ordinal motif unchanged), 1 the same without the seam jump (net hops / L), 2 seam crossings per sweep (net), 3 sum cos(z_i) n_i with z = 2 pi i / L, 4 sum [cos(z_i) + sin(2 z_i)/2] n_i, which no reflection leaves unchanged, 5 occupation of half the ring */
typedef struct{uint64_t s[4];}rng;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static inline uint64_t nx(rng*r){uint64_t*s=r->s,o=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return o;}
static inline double un(rng*r){return (nx(r)>>11)*0x1.0p-53;}
static inline uint32_t bel(rng*r,uint32_t n){return (uint32_t)(((nx(r)>>32)*(uint64_t)n)>>32);}
void nl_asep(int L,int K,double p,long burn,long N,uint64_t sd,double*o){ rng r; for(int i=0;i<4;i++) r.s[i]=sm(&sd); int8_t*n=calloc(L,1); int c=0; while(c<K){int i=bel(&r,L); if(!n[i]){n[i]=1;c++;}}
  double*cs=malloc(8*L),*sn=malloc(8*L); for(int i=0;i<L;i++){cs[i]=cos(6.283185307179586*i/L);sn[i]=cs[i]+.5*sin(12.566370614359172*i/L);}
  long S=0,J=0,Q=0; for(int i=0;i<L;i++) if(n[i]) S+=i;
  for(long t=-burn;t<N;t++){ Q=0; for(int k=0;k<L;k++){ int i=bel(&r,L); if(!n[i]) continue; int f=un(&r)<p; int j=f?(i+1)%L:(i+L-1)%L; if(!n[j]){n[i]=0;n[j]=1;S+=j-i;J+=f?1:-1; if(j-i==1-L)Q++; if(j-i==L-1)Q--; } }
    if(t>=0){ double a=0,b=0; int h=0; for(int i=0;i<L;i++) if(n[i]){a+=cs[i];b+=sn[i]; h+=i<L/2;} double*q=o+6*t; q[0]=(double)S/L;q[1]=(double)J/L;q[2]=Q;q[3]=a;q[4]=b;q[5]=h; } }
  free(n);free(cs);free(sn); }
/* one step per sample with a parameter path: kind 0 logistic map x -> r x (1-x), kind 1 AR(1) with unit stationary variance at every phi */
void nl_path(int kind,const double*par,const double*e,double x,long N,double*o){
  if(kind==0) for(long i=0;i<N;i++){ x=par[i]*x*(1-x); o[i]=x; }
  else for(long i=0;i<N;i++){ double f=par[i]; x=f*x+sqrt(1-f*f)*e[i]; o[i]=x; } }
/* two inner steps of the amplitude-adjusted surrogates, single precision: replace the modulus of every coefficient, and give rank k of every row the value Z[k] (20-bit keys, two radix passes) */
void nl_modulus(float*q,long rows,long m,const float*amp){ for(long r=0;r<rows;r++){ float*z=q+2*r*m; for(long k=0;k<m;k++){ float a=sqrtf(z[2*k]*z[2*k]+z[2*k+1]*z[2*k+1]); float s=a>0?amp[k]/a:0; z[2*k]*=s; z[2*k+1]*=s; } } }
void nl_remap(float*Y,long rows,long n,const float*Z){ uint32_t*k=malloc(4*n); uint32_t*a=malloc(4*n),*b=malloc(4*n);
  for(long r=0;r<rows;r++){ float*y=Y+r*n,m=0; for(long i=0;i<n;i++){ float v=fabsf(y[i]); m=v>m?v:m; } float s=m>0?524287.f/m:0; for(long i=0;i<n;i++) k[i]=(uint32_t)(y[i]*s+524288.f);
    uint32_t h[1025]={0},g[1025]={0}; for(long i=0;i<n;i++){ h[(k[i]&1023)+1]++; g[(k[i]>>10)+1]++; } for(int i=0;i<1024;i++){ h[i+1]+=h[i]; g[i+1]+=g[i]; }
    for(long i=0;i<n;i++) a[h[k[i]&1023]++]=i; for(long i=0;i<n;i++) b[g[k[a[i]]>>10]++]=a[i]; for(long i=0;i<n;i++) y[b[i]]=Z[i]; }
  free(k);free(a);free(b); }
/* Caputo-Lorenz system, the same predictor-corrector scheme as sim_frac. exact = 1 computes the quadrature weights in extended precision; exact = 0 repeats the double-precision second differences of sim_frac, whose rounding error grows like k^(q+1) */
static void florenz(const double*p,const double*x,double*f){ f[0]=p[0]*(x[1]-x[0]); f[1]=x[0]*(p[1]-x[2])-x[1]; f[2]=x[0]*x[1]-p[2]*x[2]; }
void nl_frac(const double*p,double q,const double*x0,double h,long n,int exact,double*X){
  double*F0=malloc(8*(n+1)),*F1=malloc(8*(n+1)),*F2=malloc(8*(n+1)),*b=malloc(8*(n+2)),*a=malloc(8*(n+2)); double hq=pow(h,q),cb=hq/tgamma(q+1),ca=hq/tgamma(q+2);
  for(long k=0;k<=n;k++){ if(exact){ b[n-k]=(double)(powl(k+1.0L,q)-powl((long double)k,q)); a[n-k]=(double)(powl(k+2.0L,q+1.0L)+powl((long double)k,q+1.0L)-2*powl(k+1.0L,q+1.0L)); }
    else { b[n-k]=pow(k+1.0,q)-pow((double)k,q); a[n-k]=pow(k+2.0,q+1)+pow((double)k,q+1)-2*pow(k+1.0,q+1); } }
  double f[3]; florenz(p,x0,f); F0[0]=f[0];F1[0]=f[1];F2[0]=f[2]; X[0]=x0[0];X[1]=x0[1];X[2]=x0[2];
  for(long j=0;j<n;j++){ double P0=0,P1=0,P2=0,C0=0,C1=0,C2=0; const double*bb=b+n-j,*aa=a+n-j;
    #pragma omp simd reduction(+:P0,P1,P2,C0,C1,C2)
    for(long k=1;k<=j;k++){ P0+=bb[k]*F0[k];P1+=bb[k]*F1[k];P2+=bb[k]*F2[k];C0+=aa[k]*F0[k];C1+=aa[k]*F1[k];C2+=aa[k]*F2[k]; }
    P0+=bb[0]*F0[0];P1+=bb[0]*F1[0];P2+=bb[0]*F2[0]; double a0=exact?(double)(powl((long double)j,q+1.0L)-(j-(long double)q)*powl(j+1.0L,q)):pow((double)j,q+1)-(j-q)*pow(j+1.0,q); C0+=a0*F0[0];C1+=a0*F1[0];C2+=a0*F2[0];
    double y[3]={x0[0]+cb*P0,x0[1]+cb*P1,x0[2]+cb*P2}; florenz(p,y,f); y[0]=x0[0]+ca*(C0+f[0]); y[1]=x0[1]+ca*(C1+f[1]); y[2]=x0[2]+ca*(C2+f[2]); florenz(p,y,f);
    F0[j+1]=f[0];F1[j+1]=f[1];F2[j+1]=f[2]; X[3*(j+1)]=y[0];X[3*(j+1)+1]=y[1];X[3*(j+1)+2]=y[2]; }
  free(F0);free(F1);free(F2);free(a);free(b); }
/* Growth of a small perturbation of the Caputo-Lorenz system (same scheme, extended-precision weights). At step start[s] the offset del is added to x, and the difference to the unperturbed
   trajectory is followed for K steps with the full memory. The common part of the memory cancels, so only the differences of the right-hand side after the perturbation are summed. D: ns x (K+1), Euclidean distance. */
void nl_frac_growth(const double*p,double q,const double*x0,double h,long n,const long*start,long ns,long K,double del,double*X,double*D){
  double*F=malloc(24*(n+1)),*PB=malloc(24*(n+1)),*FB=malloc(24*(n+1)),*b=malloc(8*(n+2)),*a=malloc(8*(n+2)),*G=malloc(24*(K+1)); double hq=pow(h,q),cb=hq/tgamma(q+1),ca=hq/tgamma(q+2);
  double*F0=malloc(8*(n+1)),*F1=malloc(8*(n+1)),*F2=malloc(8*(n+1));
  for(long k=0;k<=n;k++){ b[n-k]=(double)(powl(k+1.0L,q)-powl((long double)k,q)); a[n-k]=(double)(powl(k+2.0L,q+1.0L)+powl((long double)k,q+1.0L)-2*powl(k+1.0L,q+1.0L)); }
  double f[3]; florenz(p,x0,f); for(int c=0;c<3;c++){ F[c]=f[c]; X[c]=x0[c]; } F0[0]=f[0];F1[0]=f[1];F2[0]=f[2];
  for(long j=0;j<n;j++){ double P0=0,P1=0,P2=0,C0=0,C1=0,C2=0; const double*bb=b+n-j,*aa=a+n-j;
    #pragma omp simd reduction(+:P0,P1,P2,C0,C1,C2)
    for(long k=1;k<=j;k++){ P0+=bb[k]*F0[k];P1+=bb[k]*F1[k];P2+=bb[k]*F2[k];C0+=aa[k]*F0[k];C1+=aa[k]*F1[k];C2+=aa[k]*F2[k]; }
    P0+=bb[0]*F0[0];P1+=bb[0]*F1[0];P2+=bb[0]*F2[0]; double a0=(double)(powl((long double)j,q+1.0L)-(j-(long double)q)*powl(j+1.0L,q)); C0+=a0*F0[0];C1+=a0*F1[0];C2+=a0*F2[0];
    double y[3]={x0[0]+cb*P0,x0[1]+cb*P1,x0[2]+cb*P2}; florenz(p,y,f); for(int c=0;c<3;c++){ PB[3*(j+1)+c]=y[c]; FB[3*(j+1)+c]=f[c]; }
    y[0]=x0[0]+ca*(C0+f[0]); y[1]=x0[1]+ca*(C1+f[1]); y[2]=x0[2]+ca*(C2+f[2]); florenz(p,y,f); F0[j+1]=f[0];F1[j+1]=f[1];F2[j+1]=f[2]; for(int c=0;c<3;c++){ F[3*(j+1)+c]=f[c]; X[3*(j+1)+c]=y[c]; } }
  for(long s=0;s<ns;s++){ long j0=start[s]; double z[3]={X[3*j0]+del,X[3*j0+1],X[3*j0+2]}; florenz(p,z,f); for(int c=0;c<3;c++) G[c]=f[c]-F[3*j0+c]; D[s*(K+1)]=fabs(del);
    for(long i=0;i<K;i++){ long j=j0+i; double P[3]={0,0,0},A[3]={0,0,0}; for(long k=0;k<=i;k++){ double wb=b[n-(i-k)],wa=a[n-(i-k)]; for(int c=0;c<3;c++){ P[c]+=wb*G[3*k+c]; A[c]+=wa*G[3*k+c]; } }
      double y[3]; for(int c=0;c<3;c++) y[c]=PB[3*(j+1)+c]+cb*P[c]+(c==0?del:0); florenz(p,y,f); double d[3],r=0; for(int c=0;c<3;c++){ d[c]=ca*(A[c]+f[c]-FB[3*(j+1)+c])+(c==0?del:0); y[c]=X[3*(j+1)+c]+d[c]; r+=d[c]*d[c]; }
      florenz(p,y,f); for(int c=0;c<3;c++) G[3*(i+1)+c]=f[c]-F[3*(j+1)+c]; D[s*(K+1)+i+1]=sqrt(r); } }
  free(F);free(PB);free(FB);free(a);free(b);free(G);free(F0);free(F1);free(F2); }
