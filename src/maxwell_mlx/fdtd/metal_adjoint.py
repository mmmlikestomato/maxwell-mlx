"""Experimental native Metal transpose for the lossless square-grid PEC benchmark."""

from functools import lru_cache

import mlx.core as mx

from .solver2d import _step_tmz_pec


@lru_cache(maxsize=16)
def _blocks(x, y, point, dt, dx):
    # Transpose of the two Yee updates, in reverse order. Each thread
    # gathers the two adjacent contributions, so no atomics are needed.
    header = f"constant int X={x}, Y={y};"
    prefix = """
    #pragma clang fp contract(off)
    int k=thread_position_in_grid.x, i=k/Y, j=k%Y, m=k-i;
    float dt=params[0], inv=params[1];
    """
    transpose_e = mx.fast.metal_kernel(
        name="pec_transpose_e",
        header=header,
        input_names=["eps", "be", "bu", "bv", "u", "v", "grad", "params"],
        output_names=["ou", "ov", "og"],
        source=prefix
        + """
    float q=be[k]*(dt/eps[k]);
    if(j+1<Y) ou[m]=bu[m]-(q-be[k+1]*(dt/eps[k+1]))*inv;
    if(i+1<X) ov[k]=bv[k]-(be[k+Y]*(dt/eps[k+Y])-q)*inv;
    float g=grad[k];
    if(i>0 && j>0 && i+1<X && j+1<Y){
        float curl=(v[k]-v[k-Y])*inv-(u[m]-u[m-1])*inv;
        g-=q*curl/eps[k];
    }
    og[k]=g;
    """,
    )
    transpose_h = mx.fast.metal_kernel(
        name="pec_transpose_h",
        header=header,
        input_names=["be", "bu", "bv", "params"],
        output_names=["oe"],
        source=prefix
        + """
    if(i==0 || j==0 || i==X-1 || j==Y-1){oe[k]=0;return;}
    oe[k]=be[k]+dt*inv*((bu[m]-bu[m-1])+(bv[k-Y]-bv[k]));
    """,
    )

    def replay(eps, w, e, u, v):
        c = dt / eps[1:-1, 1:-1]
        for k in range(w.size):
            e, u, v = _step_tmz_pec(e, u, v, 1.0, c, dt, dt, 1 / dx, 1 / dx)
            e = e.at[point].add(w[k])
            yield e, u, v

    @mx.compile
    def forward(eps, w, e, u, v):
        for state in replay(eps, w, e, u, v):
            pass
        return state

    @mx.compile
    def backward(eps, w, e, u, v, be, bu, bv, grad, params):
        common = {"grid": (x * y, 1, 1), "threadgroup": (256, 1, 1)}
        history = [(a, b) for _, a, b in replay(eps, w, e, u, v)]
        for a, b in reversed(history):
            bu, bv, grad = transpose_e(
                inputs=[eps, be, bu, bv, a, b, grad, params],
                output_shapes=[a.shape, b.shape, eps.shape],
                output_dtypes=[mx.float32] * 3,
                **common,
            )
            (be,) = transpose_h(
                inputs=[be, bu, bv, params],
                output_shapes=[eps.shape],
                output_dtypes=[mx.float32],
                **common,
            )
        return be, bu, bv, grad

    return forward, backward


def metal_terminal_gradient(eps, drive, point, dt, dx, *, span=32):
    """Match fast.terminal_gradient for a prescribed additive Ez drive.

    Returns the terminal sum of Ez squared and its first derivative w.r.t.
    relative permittivity. No CPML, loss, source derivative or higher AD.
    """
    if (
        mx.default_device() != mx.gpu
        or eps.dtype != mx.float32
        or drive.dtype != mx.float32
    ):
        raise ValueError("Metal float32 required")
    if (
        eps.ndim != 2
        or drive.ndim != 1
        or drive.size == 0
        or type(span) is not int
        or not 1 <= span <= 64
    ):
        raise ValueError("expected 2D epsilon, 1D drive and span 1..64")
    x, y = eps.shape
    if not (0 < point[0] < x - 1 and 0 < point[1] < y - 1 and dt > 0 and dx > 0):
        raise ValueError("interior point and positive spacings required")
    forward, backward = _blocks(x, y, tuple(point), float(dt), float(dx))
    state = (mx.zeros((x, y)), mx.zeros((x, y - 1)), mx.zeros((x - 1, y)))
    saved = []
    for i in range(0, drive.size, span):
        w = drive[i : i + span]
        saved.append((w, state))
        state = forward(eps, w, *state)
        mx.eval(*state)
    value = mx.sum(state[0] ** 2)
    bars = (
        2 * state[0],
        mx.zeros_like(state[1]),
        mx.zeros_like(state[2]),
        mx.zeros_like(eps),
    )
    params = mx.array([dt, 1 / dx], dtype=mx.float32)
    while saved:
        w, fields = saved.pop()
        bars = backward(eps, w, *fields, *bars, params)
        mx.eval(*bars)
    return value, bars[-1]
