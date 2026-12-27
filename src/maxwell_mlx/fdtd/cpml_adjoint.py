"""Two gather kernels for the transpose of the seven-state TMz CPML step."""

from functools import lru_cache

import mlx.core as mx

from .fast import _profile

# For psi' = b psi + a D and F' = F + c (k D + psi'):
# t = bar(psi') + c bar(F'), bar(psi) = b t, bar(D) = k c bar(F') + a t.
# Only the interior electric nodes participate in the first transpose.
_PREFIX = """
#pragma clang fp contract(off)
int k=thread_position_in_grid.x, i=k/Y, j=k%Y, m=k-i;
int a=(i-1)*(Y-2)+j-1;
bool inside=i>0 && j>0 && i<X-1 && j<Y-1;
"""
_E = """
float q=inside?cb[a]*be[k]:0;
float tx=inside?ax[a]+q:0, ty=inside?ay[a]-q:0;
if(inside){
    ox[a]=ex[3*(i-1)]*tx;
    oy[a]=ey[3*(j-1)]*ty;
}
if(j<Y-1){
    float here=inside?ty*ey[3*j-2]-q*ey[3*j-1]:0;
    float next=0;
    if(i>0 && i<X-1 && j<Y-2){
        float s=cb[a+1]*be[k+1];
        next=(ay[a+1]-s)*ey[3*j+1]-s*ey[3*j+2];
    }
    ou[m]=bu[m]+(here-next)*inv[1];
}
if(i<X-1){
    float here=inside?tx*ex[3*i-2]+q*ex[3*i-1]:0;
    float next=0;
    if(j>0 && j<Y-1 && i<X-2){
        float s=cb[a+Y-2]*be[k+Y];
        next=(ax[a+Y-2]+s)*ex[3*i+1]+s*ex[3*i+2];
    }
    ov[k]=bv[k]+(here-next)*inv[0];
}
"""
_H = """
float left=0, right=0, down=0, up=0;
if(j>0){
    float s=-cy[m-1]*bu[m-1];
    down=(au[m-1]+s)*sy[3*j-2]+s*sy[3*j-1];
}
if(j<Y-1){
    float s=-cy[m]*bu[m], t=au[m]+s;
    uu[m]=sy[3*j]*t;
    up=t*sy[3*j+1]+s*sy[3*j+2];
}
if(i>0){
    float s=cx[k-Y]*bv[k-Y];
    left=(av[k-Y]+s)*sx[3*i-2]+s*sx[3*i-1];
}
if(i<X-1){
    float s=cx[k]*bv[k], t=av[k]+s;
    vv[k]=sx[3*i]*t;
    right=t*sx[3*i+1]+s*sx[3*i+2];
}
oe[k]=(inside?ca[a]*be[k]:0)+(left-right)*inv[0]+(down-up)*inv[1];
"""


@lru_cache(maxsize=16)
def _kernels(x, y):
    header = f"constant int X={x}, Y={y};"
    e = mx.fast.metal_kernel(
        name="transpose_cpml_e",
        header=header,
        input_names=["be", "bu", "bv", "ax", "ay", "cb", "ex", "ey", "inv"],
        output_names=["ou", "ov", "ox", "oy"],
        source=_PREFIX + _E,
    )
    h = mx.fast.metal_kernel(
        name="transpose_cpml_h",
        header=header,
        input_names=["be", "bu", "bv", "au", "av", "ca", "cx", "cy", "sx", "sy", "inv"],
        output_names=["oe", "uu", "vv"],
        source=_PREFIX + _H,
    )
    return e, h


def metal_vjp(ca, cb, cx, cy, c, inv_dx, inv_dy, shapes):
    """Match adjoint2d._make_compiled_adjoint_vjp without MLX autodiff."""
    if mx.default_device() != mx.gpu:
        raise ValueError("Metal transpose requires GPU")
    x, y = shapes[0]
    e, h = _kernels(x, y)
    ex, ey, sx, sy = (_profile(c, k) for k in ("ex", "ey", "hx", "hy"))
    inv = mx.array([inv_dx, inv_dy], dtype=mx.float32)
    opts = {"grid": (x * y, 1, 1), "threadgroup": (256, 1, 1)}

    def step(be, bu, bv, au, av, ax, ay):
        u, v, ox, oy = e(
            inputs=[be, bu, bv, ax, ay, cb, ex, ey, inv],
            output_shapes=[shapes[i] for i in (1, 2, 5, 6)],
            output_dtypes=[mx.float32] * 4,
            **opts,
        )
        z, uu, vv = h(
            inputs=[be, u, v, au, av, ca, cx, cy, sx, sy, inv],
            output_shapes=[shapes[i] for i in (0, 3, 4)],
            output_dtypes=[mx.float32] * 3,
            **opts,
        )
        return z, u, v, uu, vv, ox, oy

    return step
