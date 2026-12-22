// Exact constrained nearest-point search: Leech points in trio order, three octad sections.
// Key = (err*2^20)<<14 | |y|^2, int64, so a min carries the norm of the winner.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define LM 24            // levels 0..24
#define NL (LM+1)
#define INF ((int64_t)1<<60)
typedef int64_t K;
static const int LEV[7]={0,1,3,6,10,15,21};
static int VAL[4][7],CLS[7];
static int npat; static uint8_t PAT[3][128]; static int ID[3][256];
static int nE; static int E_s[1024],E_t[1024],E_p[1024];      // middle edges: left state, right state, pattern id
static int P_s[128];                                           // prefix pattern -> left state
static int S_t[128];                                           // suffix pattern -> right state
void setup(const int*val,const int*cls,const uint8_t*pat,const int*es,const int*et,const int*ep,const int*ps,const int*st){
  for(int o=0;o<4;o++)for(int r=0;r<7;r++)VAL[o][r]=val[o*7+r];
  for(int r=0;r<7;r++)CLS[r]=cls[r];
  memcpy(PAT,pat,384);for(int s=0;s<3;s++)for(int i=0;i<128;i++)ID[s][PAT[s][i]]=i;
  memcpy(E_s,es,4096);memcpy(E_t,et,4096);memcpy(E_p,ep,4096);memcpy(P_s,ps,512);memcpy(S_t,st,512);
}
// table T[pattern id][class][bin]: least key at exact bin. mode 0: bin=level; mode 1: bin=|y|^2/q (q=4 even, 8 odd), NB bins
static void section(const double*z,int s,int p,int mode,int NB,K*T){
  int q=p?8:4; static __thread K a[256*2*64],b[256*2*64];
  int n=1; for(int c=0;c<2;c++)for(int l=0;l<NB;l++)a[c*NB+l]=INF; a[0]=0;
  // odd squares sum to 8 mod 8 only over the section: bin on (y^2-1)/8 for p=1
  for(int j=0;j<8;j++){                       // pattern bit j is added at position j
    for(int i=0;i<2*n*2*NB;i++)b[i]=INF;
    for(int bit=0;bit<2;bit++)for(int r=0;r<7;r++){
      int v=VAL[p+2*bit][r];double d=z[j]-v;K e=((K)(d*d*1048576.0+0.5)<<14)|(K)(v*v);
      int w=mode?(p?(v*v-1)/8:v*v/4):LEV[r]; if(w>=NB)continue; int cl=CLS[r];
      for(int m=0;m<n;m++)for(int c=0;c<2;c++){K*o=b+((m|bit<<j)*2+(c^cl))*NB+w;const K*in=a+(m*2+c)*NB;
        for(int l=0;l<NB-w;l++){K x=in[l]+e;o[l]=x<o[l]?x:o[l];}}
    }
    n*=2;memcpy(a,b,sizeof(K)*n*2*NB);
  }
  for(int i=0;i<128;i++)memcpy(T+i*2*NB,a+PAT[s][i]*2*NB,sizeof(K)*2*NB);
}
static inline void cum(K*T,int NB){for(int i=0;i<256;i++)for(int l=1;l<NB;l++)if(T[i*NB+l-1]<T[i*NB+l])T[i*NB+l]=T[i*NB+l-1];}
#define TS (128*2*NL)
// cumulative level tables for nb blocks and nf scales: out[b][f][p][3][TS]
void tables(const double*z,int nb,int nf,K*out){
  for(int b=0;b<nb;b++)for(int f=0;f<nf;f++)for(int p=0;p<2;p++)for(int s=0;s<3;s++){
    K*T=out+((((size_t)b*nf+f)*2+p)*3+s)*TS;section(z+((size_t)b*nf+f)*24+8*s,s,p,0,NL,T);cum(T,NL);}
}
// a set: na left states with cap A[i], nc right states with cap C[j], nt transitions (i,j,cap of the middle section)
static K join(const K*T,int p,int na,const int*A,int nc,const int*C,int nt,const int*ti,const int*tj,const int*tb){
  K L[64][2][32],R[64][2][32],M[2][32];
  for(int s=0;s<64;s++)for(int c=0;c<2;c++){for(int i=0;i<na;i++)L[s][c][i]=INF;for(int i=0;i<nc;i++)R[s][c][i]=INF;}
  for(int w=0;w<128;w++)for(int c=0;c<2;c++)for(int i=0;i<na;i++){K x=T[(w*2+c)*NL+A[i]],*o=&L[P_s[w]][c][i];if(x<*o)*o=x;}
  for(int w=0;w<128;w++)for(int c=0;c<2;c++)for(int i=0;i<nc;i++){K x=T[2*TS+(w*2+c)*NL+C[i]],*o=&R[S_t[w]][c][i];if(x<*o)*o=x;}
  K best=INF;
  for(int e=0;e<1024;e++){
    const K*m0=T+TS+(E_p[e]*2)*NL,*m1=m0+NL;
    for(int k=0;k<nt;k++){K b0=m0[tb[k]],b1=m1[tb[k]];const int i=ti[k],j=tj[k];
      for(int c=0;c<2;c++){K l=L[E_s[e]][c][i],r0=R[E_t[e]][p^c][j],r1=R[E_t[e]][p^c^1][j];
        K x=l+b0+r0,y=l+b1+r1;x=y<x?y:x;best=x<best?x:best;}}
  }
  return best;
}
void evalset(const K*T,int nb,int nf,int na,const int*A,int nc,const int*C,int nt,const int*ti,const int*tj,const int*tb,K*out){
  for(int b=0;b<nb;b++)for(int f=0;f<nf;f++){K m=INF;for(int p=0;p<2;p++){K x=join(T+(((size_t)b*nf+f)*2+p)*3*TS,p,na,A,nc,C,nt,ti,tj,tb);if(x<m)m=x;}out[(size_t)b*nf+f]=m;}
}
// the ball |y|^2 <= R2, and the shared level budget as a check
void ball(const double*z,int nb,int nf,int R2,K*out){
  static __thread K T[3][128*2*64];
  for(int b=0;b<nb;b++)for(int f=0;f<nf;f++){K best=INF;const double*zz=z+((size_t)b*nf+f)*24;
    for(int p=0;p<2;p++){int NB=p?(R2-24)/8+1:R2/4+1;
      for(int s=0;s<3;s++)section(zz+8*s,s,p,1,NB,T[s]);cum(T[2],NB);
      static __thread K L[64][2][64],R[64][2][64];
      for(int s=0;s<64;s++)for(int c=0;c<2;c++)for(int i=0;i<NB;i++)L[s][c][i]=R[s][c][i]=INF;
      for(int w=0;w<128;w++)for(int c=0;c<2;c++)for(int i=0;i<NB;i++){K x=T[0][(w*2+c)*NB+i],*o=&L[P_s[w]][c][i];if(x<*o)*o=x;x=T[2][(w*2+c)*NB+i];o=&R[S_t[w]][c][i];if(x<*o)*o=x;}
      for(int e=0;e<1024;e++)for(int c=0;c<2;c++)for(int d=0;d<2;d++){const K*l=L[E_s[e]][c],*r=R[E_t[e]][p^c^d],*m=T[1]+(E_p[e]*2+d)*NB;
        for(int i=0;i<NB;i++){if(l[i]>=INF)continue;for(int j=0;j<NB-i;j++){K x=l[i]+m[j]+r[NB-1-i-j];if(x<best)best=x;}}}
    }
    out[(size_t)b*nf+f]=best;}
}
