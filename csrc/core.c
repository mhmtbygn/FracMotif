/* FracMotif compiled core: motif coding, fractional memory, transitions. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* w_alpha(k) by the recurrence w(k)=w(k-1)(k-1+alpha)/k */
void fm_kernel(double alpha, long n, double *w){
  w[0]=1.0; for(long k=1;k<n;k++) w[k]=w[k-1]*((double)k-1.0+alpha)/(double)k;
}
/* Ordinal code: lexicographic rank of the rank vector. Ties are resolved by the
   dither u, which is attached to the sample, so coding commutes with reversal. */
static inline int less_(const double*x,const double*u,long a,long b){
  if(x[a]<x[b]) return 1; if(x[a]>x[b]) return 0; return u[a]<u[b];
}
long fm_encode(const double*x,const double*u,long N,int d,int delay,int32_t*s){
  static const int fact[8]={1,1,2,6,24,120,720,5040};
  long M=N-(long)(d-1)*delay; if(M<1) return 0;
  #pragma GCC ivdep
  for(long t=0;t<M;t++){
    int code=0;
    for(int i=0;i<d;i++){ int c=0; long a=t+(long)i*delay;
      for(int j=i+1;j<d;j++) c+=less_(x,u,t+(long)j*delay,a);
      code+=c*fact[d-1-i]; }
    s[t]=code; }
  return M;
}
/* End-point memory F for A orders. W: A x n kernels. out: A x M */
void fm_memory(const int32_t*s,long n,int M,const double*W,int A,long ldw,double*out){
  memset(out,0,sizeof(double)*A*M);
  for(int a=0;a<A;a++){ const double*w=W+a*ldw; double*o=out+a*M; double tot=0;
    for(long k=0;k<n;k++){ o[s[n-1-k]]+=w[k]; tot+=w[k]; }
    for(int m=0;m<M;m++) o[m]/=tot; }
}
/* Joint transitions, A x T x M x M, normalised by the kernel mass of valid pairs */
void fm_transitions(const int32_t*s,long n,int M,const double*W,int A,long ldw,const int*lags,int T,double*out){
  long MM=(long)M*M; memset(out,0,sizeof(double)*A*T*MM);
  int32_t*p=malloc(sizeof(int32_t)*n);
  for(int l=0;l<T;l++){ long tau=lags[l],nv=n-tau; if(nv<1) continue;
    for(long k=0;k<nv;k++) p[k]=s[n-1-k-tau]*M+s[n-1-k];
    for(int a=0;a<A;a++){ const double*w=W+a*ldw; double*o=out+((long)a*T+l)*MM; double tot=0;
      for(long k=0;k<nv;k++){ o[p[k]]+=w[k]; tot+=w[k]; }
      double it=1.0/tot; for(long q=0;q<MM;q++) o[q]*=it; } }
  free(p);
}
/* Return times of motif m: mean, second moment, and E[w_alpha(R)] for A orders */
void fm_returns(const int32_t*s,long n,int M,const double*W,int A,long ldw,double*cnt,double*mean,double*sq,double*out){
  long*last=malloc(sizeof(long)*M); for(int m=0;m<M;m++){last[m]=-1;cnt[m]=mean[m]=sq[m]=0;}
  memset(out,0,sizeof(double)*A*M);
  for(long t=0;t<n;t++){ int m=s[t]; if(last[m]>=0){ long r=t-last[m]; cnt[m]+=1; mean[m]+=r; sq[m]+=(double)r*r;
      for(int a=0;a<A;a++) out[a*M+m]+=W[a*ldw+r]; } last[m]=t; }
  for(int m=0;m<M;m++) if(cnt[m]>0){ mean[m]/=cnt[m]; sq[m]/=cnt[m]; for(int a=0;a<A;a++) out[a*M+m]/=cnt[m]; }
  free(last);
}
/* Block end-point memory of a 0/1 indicator for one order: mean square error about p,
   sums over consecutive blocks of length n */
void fm_block_mse(const uint8_t*I,long N,const double*w,long n,double p,double*sse,long*nb){
  double tot=0; for(long k=0;k<n;k++) tot+=w[k];
  for(long b=0;(b+1)*n<=N;b++){ const uint8_t*e=I+(b+1)*n-1; double v=0; for(long k=0;k<n;k++) v+=w[k]*e[-k];
    v=v/tot-p; *sse+=v*v; *nb+=1; }
}
