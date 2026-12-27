"""Experimental Metal TMz propagator with overlapping space-time tiles."""

import time
from functools import lru_cache

import mlx.core as mx

from .fast import PointPlan

# A tile owns its core and reads a halo one cell deep per fused step.
# All threads (including padding) must reach both barriers each step.
_SOURCE = """
#pragma clang fp contract(off)
threadgroup float E[W*H], V[W*H];
#ifndef RESIDENT_SIMD
threadgroup float U[W*H];
#endif
int x=thread_position_in_threadgroup.y, y=thread_position_in_threadgroup.x;
int b=threadgroup_position_in_grid.z;
int i=int(threadgroup_position_in_grid.y)*(H-2*R)+x-R;
int j=int(threadgroup_position_in_grid.x)*(W-2*R)+y-R;
int l=x*W+y, k=i*Y+j, t=b*X*Y+k;
int m=(b*X+i)*(Y-1)+j, n=b*(X-1)*Y+k;
bool valid=i>=0 && j>=0 && i<X && j<Y;
bool uok=valid && j<Y-1, vok=valid && i<X-1;
bool inside=uok && vok && i>0 && j>0;
int a=(i-1)*(Y-2)+j-1;
bool mu=uok && (j<Q || j>=Y-1-Q), mv=vok && (i<P || i>=X-1-P);
bool mxp=inside && (i<P || i>=X-P), myp=inside && (j<Q || j>=Y-Q);
int iu=(b*X+i)*2*Q+(j<Q?j:j+2*Q-Y+1);
int iv=(b*2*P+(i<P?i:i+2*P-X+1))*Y+j;
int ia=(b*2*(P-1)+(i<P?i-1:i+2*P-X-1))*(Y-2)+j-1;
int ib=(b*(X-2)+i-1)*2*(Q-1)+(j<Q?j-1:j+2*Q-Y-1);
float u=uok?hx[m]:0, v=vok?hy[n]:0, e=valid?ez[t]:0;
float pu=mu?phx[iu]:0, pv=mv?phy[iv]:0, pa=mxp?pex[ia]:0, pb=myp?pey[ib]:0;
float cu=uok?cy[i*(Y-1)+j]:0, cv=vok?cx[k]:0;
float decay=inside?ca[a]:0, gain=inside?cb[a]:0;
bool owner=valid && x>=R && x<H-R && y>=R && y<W-R;
#ifdef RESIDENT_SIMD
// Interior lanes use the identity profile, including tiles crossing a PML.
float3 neutral=float3(0,0,1);
float3 pu_coeff=mu?float3(sy[3*j],sy[3*j+1],sy[3*j+2]):neutral;
float3 pv_coeff=mv?float3(sx[3*i],sx[3*i+1],sx[3*i+2]):neutral;
float3 pa_coeff=mxp?float3(ex[3*i-3],ex[3*i-2],ex[3*i-1]):neutral;
float3 pb_coeff=myp?float3(ey[3*j-3],ey[3*j-2],ey[3*j-1]):neutral;
#endif
for(int r=0;r<R;r++){
    E[l]=e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef RESIDENT_SIMD
    // A row occupies one SIMD group. All lanes participate, even in the halo.
    float right=simd_shuffle_down(e,ushort(1));
    float dy=((y<W-1?right:e)-e)*inv[1];
#else
    float dy=(E[l+(y<W-1)]-e)*inv[1];
#endif
    float dx=(E[l+(x<H-1)*W]-e)*inv[0];
#ifdef RESIDENT_SIMD
    pu=pu_coeff.x*pu+pu_coeff.y*dy;
    dy=pu_coeff.z*dy+pu;
    pv=pv_coeff.x*pv+pv_coeff.y*dx;
    dx=pv_coeff.z*dx+pv;
#else
    if(mu){
        pu=sy[3*j]*pu+sy[3*j+1]*dy;
        dy=sy[3*j+2]*dy+pu;
    }
    if(mv){
        pv=sx[3*i]*pv+sx[3*i+1]*dx;
        dx=sx[3*i+2]*dx+pv;
    }
#endif
    u=u-cu*dy;
    v=v+cv*dx;
#ifndef RESIDENT_SIMD
    U[l]=u;
#endif
    V[l]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dx=(v-V[l-(x>0)*W])*inv[0];
#ifdef RESIDENT_SIMD
    float left=simd_shuffle_up(u,ushort(1));
    dy=(u-(y>0?left:u))*inv[1];
#else
    dy=(u-U[l-(y>0)])*inv[1];
#endif
#ifdef RESIDENT_SIMD
    pa=pa_coeff.x*pa+pa_coeff.y*dx;
    dx=pa_coeff.z*dx+pa;
    pb=pb_coeff.x*pb+pb_coeff.y*dy;
    dy=pb_coeff.z*dy+pb;
#else
    if(mxp){
        pa=ex[3*(i-1)]*pa+ex[3*(i-1)+1]*dx;
        dx=ex[3*(i-1)+2]*dx+pa;
    }
    if(myp){
        pb=ey[3*(j-1)]*pb+ey[3*(j-1)+1]*dy;
        dy=ey[3*(j-1)+2]*dy+pb;
    }
#endif
    e=inside?decay*e+gain*(dx-dy)+(k==S?wave[(r)*B+b]:0.0f):0.0f;
    if(RECORD && owner) oe[r*X*Y*B+t]=e;
}
if(owner){
    if(!RECORD) oe[t]=e;
    if(uok) ou[m]=u;
    if(vok) ov[n]=v;
    if(mu) o1[iu]=pu;
    if(mv) o2[iv]=pv;
    if(mxp) o3[ia]=pa;
    if(myp) o4[ib]=pb;
}
"""


@lru_cache(maxsize=64)
def _kernel(x, y, p, q, site, b, h, w, r, record):
    return mx.fast.metal_kernel(
        name="space_time_tmz",
        header=f"constant int X={x},Y={y},P={p},Q={q},S={site},B={b},W={w},H={h},R={r},RECORD={int(record)};",
        input_names=[
            "ez",
            "hx",
            "hy",
            "phx",
            "phy",
            "pex",
            "pey",
            "ca",
            "cb",
            "cx",
            "cy",
            "sx",
            "sy",
            "ex",
            "ey",
            "inv",
            "wave",
        ],
        output_names=["oe", "ou", "ov", "o1", "o2", "o3", "o4"],
        source=_SOURCE,
    )


def _advance(spec, args, state, wave, i, r, record=False):
    b = wave.shape[1]
    x, y, p, q, site, h, w = spec
    kernel = _kernel(x, y, p, q, site, b, h, w, r, record)

    def groups(n, d):
        return (n + d - 2 * r - 1) // (d - 2 * r)

    shapes = [a.shape for a in state]
    if record:
        shapes[0] = (r, *shapes[0])
    return kernel(
        inputs=[*state, *args, wave[i : i + r]],
        grid=(groups(y, w) * w, groups(x, h) * h, b),
        threadgroup=(w, h, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * 7,
    )


@lru_cache(maxsize=32)
def _compiled(spec, depth):
    # Only geometry is static. Materials and step coefficients are inputs
    # so reusing the executable cannot freeze a previous Simulation.
    @mx.compile
    def chunk(w, *inputs):
        fields, args = inputs[:7], inputs[7:]
        for i in range(0, w.shape[0], depth):
            fields = _advance(spec, args, fields, w, i, min(depth, w.shape[0] - i))
        return tuple(fields)

    return chunk


class TilePlan(PointPlan):
    """Same input and output as PointPlan. Depth controls redundant halo width."""

    def __init__(self, solver, point, depth=None, tile=(32, 32), *, pipeline=False):
        self.pipeline = pipeline
        super().__init__(solver, point, engine="metal")
        if depth is None:
            depth = 4 if self.nx * self.ny <= 65536 else 3
        if (
            tile not in ((16, 16), (16, 32), (32, 32), (32, 16))
            or type(depth) is not int
            or depth not in (1, 2, 3, 4, 5)
        ):
            raise ValueError("invalid tile or depth")
        self.spec = (
            self.nx,
            self.ny,
            self.px,
            self.py,
            point[0] * self.ny + point[1],
            *tile,
        )
        self.depth = depth

    def initial(self, b):
        x, y, p, q = self.nx, self.ny, self.px, self.py
        sizes = (
            x * 2 * q,
            2 * p * y,
            2 * max(p - 1, 0) * (y - 2),
            (x - 2) * 2 * max(q - 1, 0),
        )
        shapes = [(b, x, y), (b, x, y - 1), (b, x - 1, y)] + [
            (b, max(s, 1)) for s in sizes
        ]
        return tuple(mx.zeros(s) for s in shapes)

    def _advance_one(self, state, wave):
        return _advance(self.spec, self.args, state, wave, 0, 1)

    def _record(self, state, wave, i):
        r = min(self.depth, wave.shape[0] - i)
        return _advance(self.spec, self.args, state, wave, i, r, record=True)

    def __call__(self, wave, stats=None):
        if (
            mx.default_device() != mx.gpu
            or wave.ndim != 2
            or wave.dtype != mx.float32
            or min(wave.shape) < 1
        ):
            raise ValueError("expected Metal and nonempty float32 (time,batch)")
        n, b = wave.shape
        state = self.initial(b)
        # A smaller batch graph bounds simultaneous live field buffers.
        pipelined = self.pipeline and b == 1
        tiles = 4 if b > 1 or pipelined else 8
        pending = None
        submit = wait = 0.0
        stride = tiles * self.depth
        chunk = _compiled(self.spec, self.depth)
        for i in range(0, n, stride):
            if stats is not None:
                start = time.perf_counter()
            state = chunk(wave[i : i + stride], *state, *self.args)
            if pipelined:
                # Submit before waiting so at most two windows overlap.
                mx.async_eval(*state)
                if stats is not None:
                    submitted = time.perf_counter()
                    submit += submitted - start
                if pending is not None:
                    mx.eval(*pending)
                    if stats is not None:
                        wait += time.perf_counter() - submitted
                pending = state
            elif (i // stride + 1) % (1 if b > 1 else 4) == 0:
                mx.eval(*state)
        if stats is not None and pipelined:
            start = time.perf_counter()
            mx.eval(*state)
            stats.update(submit_s=submit, wait_s=wait + (time.perf_counter() - start))
        return state[:3]


@mx.compile
def accumulate(lines, cos, sin, real, imag):
    """Match the scalar monitor's summation order over one temporal tile."""
    expand = (slice(None),) + (None,) * (lines.ndim - 1)
    for k in range(lines.shape[0]):
        real = real + cos[k][expand] * lines[k][None, ...]
        imag = imag + sin[k][expand] * lines[k][None, ...]
    return real, imag
