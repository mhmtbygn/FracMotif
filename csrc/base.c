/* Baseline statistics with quadratic cost. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
double bl_sampen(const double*x,long n,int m,double r){ long A=0,B=0; for(long i=0;i<n-m;i++) for(long j=i+1;j<n-m;j++){ int ok=1; for(int k=0;k<m;k++) if(fabs(x[i+k]-x[j+k])>r){ok=0;break;} if(ok){B++; if(fabs(x[i+m]-x[j+m])<=r) A++;} }
  if(B==0) return 0; if(A==0) A=1; return -log((double)A/B); }
/* RQA, 3-dim delay embedding (max norm): recurrence rate, determinism, mean diagonal, diagonal entropy */
void bl_rqa(const double*x,long n,int del,double eps,double*o){ long m=n-2*del; long rec=0,det=0,nl=0; long*h=calloc(m+1,sizeof(long));
  for(long g=1;g<m;g++){ long run=0; for(long i=0;i+g<m;i++){ long j=i+g; int ok=fabs(x[i]-x[j])<=eps&&fabs(x[i+del]-x[j+del])<=eps&&fabs(x[i+2*del]-x[j+2*del])<=eps; if(ok){run++;rec++;} else { if(run) h[run]++; run=0; } } if(run) h[run]++; }
  double sum=0,H=0; for(long l=2;l<=m;l++){ det+=l*h[l]; nl+=h[l]; } for(long l=2;l<=m;l++) if(h[l]){ double p=(double)h[l]/nl; H-=p*log(p);} (void)sum;
  o[0]=2.0*rec/((double)m*(m-1)); o[1]=rec?(double)det/rec:0; o[2]=nl?(double)det/nl:0; o[3]=H; free(h); }
/* natural and horizontal visibility degree sequences (divide by definition scan) */
void bl_vis(const double*x,long n,int*kn,int*kh,int*kin,int*kout){ memset(kn,0,4*n);memset(kh,0,4*n);memset(kin,0,4*n);memset(kout,0,4*n);
  for(long i=0;i<n-1;i++){ double ms=-INFINITY,mx=-INFINITY; int hd=0; for(long j=i+1;j<n;j++){ double s=(x[j]-x[i])/(j-i); if(s>ms){kn[i]++;kn[j]++;ms=s;}
      if(!hd){ if(mx<x[i]&&mx<x[j]){kh[i]++;kh[j]++;kout[i]++;kin[j]++;} if(x[j]>mx) mx=x[j]; if(mx>=x[i]) hd=1; } } } }
