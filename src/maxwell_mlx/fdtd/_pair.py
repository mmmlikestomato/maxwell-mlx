"""Two adjacent x cells per thread for uniform material TMz point solves."""

PAIR = """
#pragma clang fp contract(off)
threadgroup float E[512], V[512];
int x=thread_position_in_threadgroup.y, y=thread_position_in_threadgroup.x;
int i=int(threadgroup_position_in_grid.y)*(32-2*R)+2*x-R;
int j=int(threadgroup_position_in_grid.x)*(32-2*R)+y-R;
int l=x*32+y;
float2 e,u,v,pu,pv,pa,pb,cu,cv,decay,gain,source;
float3 neutral=float3(0,0,1);
float3 mu=(j>=0 && j<Y-1 && (j<Q || j>=Y-1-Q))?float3(sy[3*j],sy[3*j+1],sy[3*j+2]):neutral;
float3 my=(j>0 && j<Y-1 && (j<Q || j>=Y-Q))?float3(ey[3*j-3],ey[3*j-2],ey[3*j-1]):neutral;
float2 bv,av,kv,ba,aa,ka;
#pragma clang loop unroll(full)
for(int h=0;h<2;h++){
 int z=i+h,k=z*Y+j;
 bool valid=z>=0 && z<X && j>=0 && j<Y;
 bool uok=valid && j<Y-1, vok=valid && z<X-1;
 bool inner=uok && vok && z>0 && j>0;
 bool mv=vok && (z<P || z>=X-1-P);
 bool ma=inner && (z<P || z>=X-P);
 e[h]=valid?ez[k]:0;
 u[h]=uok?hx[k-z]:0;
 v[h]=vok?hy[k]:0;
 cu[h]=uok?cy[0]:0; cv[h]=vok?cx[0]:0;
 decay[h]=inner?ca[0]:0; gain[h]=inner?cb[0]:0;
 source[h]=inner && k==S?1.f:0.f;
 pu[h]=uok && (j<Q || j>=Y-1-Q)?phx[z*2*Q+(j<Q?j:j+2*Q-Y+1)]:0;
 pv[h]=mv?phy[(z<P?z:z+2*P-X+1)*Y+j]:0;
 pa[h]=ma?pex[(z<P?z-1:z+2*P-X-1)*(Y-2)+j-1]:0;
 pb[h]=inner && (j<Q || j>=Y-Q)?pey[(z-1)*2*(Q-1)+(j<Q?j-1:j+2*Q-Y-1)]:0;
 bv[h]=mv?sx[3*z]:0; av[h]=mv?sx[3*z+1]:0; kv[h]=mv?sx[3*z+2]:1;
 ba[h]=ma?ex[3*z-3]:0; aa[h]=ma?ex[3*z-2]:0; ka[h]=ma?ex[3*z-1]:1;
}
#if defined(ASYNC_TILE)
#pragma clang loop unroll(full)
#endif
for(int r=0;r<R;r++){
 E[l]=e.x;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float2 right=simd_shuffle_down(e,ushort(1));
 float2 dy=((y<31?right:e)-e)*inv[1];
 float2 dx=(float2(e.y,E[l+(x<15)*32])-e)*inv[0];
 pu=mu.x*pu+mu.y*dy; dy=mu.z*dy+pu;
 pv=bv*pv+av*dx; dx=kv*dx+pv;
 u=u-cu*dy; v=v+cv*dx;
 V[l]=v.y;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 dx=(v-float2(V[l-(x>0)*32],v.x))*inv[0];
 float2 left=simd_shuffle_up(u,ushort(1));
 dy=(u-(y>0?left:u))*inv[1];
 pa=ba*pa+aa*dx; dx=ka*dx+pa;
 pb=my.x*pb+my.y*dy; dy=my.z*dy+pb;
 e=decay*e+gain*(dx-dy)+source*wave[r];
}
#pragma clang loop unroll(full)
for(int h=0;h<2;h++){
 int z=i+h,k=z*Y+j;
 if(z>=0 && z<X && j>=0 && j<Y && 2*x+h>=R && 2*x+h<32-R && y>=R && y<32-R){
  oe[k]=e[h];
  if(j<Y-1){
   ou[k-z]=u[h];
   if(j<Q || j>=Y-1-Q) o1[z*2*Q+(j<Q?j:j+2*Q-Y+1)]=pu[h];
  }
  if(z<X-1){
   ov[k]=v[h];
   if(z<P || z>=X-1-P) o2[(z<P?z:z+2*P-X+1)*Y+j]=pv[h];
  }
  if(z>0 && z<X-1 && j>0 && j<Y-1){
   if(z<P || z>=X-P) o3[(z<P?z-1:z+2*P-X-1)*(Y-2)+j-1]=pa[h];
   if(j<Q || j>=Y-Q) o4[(z-1)*2*(Q-1)+(j<Q?j-1:j+2*Q-Y-1)]=pb[h];
  }
 }
}
"""
