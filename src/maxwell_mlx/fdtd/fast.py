"""Experimental final-state TMz plans. Metal forward only, MLX for autodiff."""

from functools import lru_cache

import mlx.core as mx

from .solver2d import _step_tmz_cpml, _step_tmz_pec


@lru_cache(maxsize=32)
def _metal(nx, ny, px, py, ix, iy):
    # The electric profiles exclude the outer PEC nodes. Pack the two
    # edge strips contiguously, keeping independent x/y memory at corners.
    header = f"""
    constant uint X={nx}, Y={ny}, P={px}, Q={py};
    constant uint S={ix * ny + iy};
    """
    prefix = """
    // Match the rounded products of the MLX step even after the pulse has left.
    #pragma clang fp contract(off)
    uint t=thread_position_in_grid.x;
    uint b=t/(X*Y), k=t%(X*Y), i=k/Y, j=k%Y;
    """
    h = mx.fast.metal_kernel(
        name="tmz_magnetic",
        header=header,
        input_names=["ez", "hx", "hy", "phx", "phy", "cx", "cy", "sx", "sy", "inv"],
        output_names=["u", "v", "ox", "oy"],
        source=prefix
        + """
    if(j+1<Y){
        uint a=i*(Y-1)+j, m=b*X*(Y-1)+a;
        float d=(ez[t+1]-ez[t])*inv[1];
        if(j<Q || j>=Y-1-Q){
            uint l=(b*X+i)*2*Q+(j<Q?j:j+2*Q-(Y-1));
            float z=sy[3*j]*phx[l]+sy[3*j+1]*d;
            ox[l]=z; d=sy[3*j+2]*d+z;
        }
        u[m]=hx[m]-cy[a]*d;
    }
    if(i+1<X){
        uint m=b*(X-1)*Y+k;
        float d=(ez[t+Y]-ez[t])*inv[0];
        if(i<P || i>=X-1-P){
            uint l=(b*2*P+(i<P?i:i+2*P-(X-1)))*Y+j;
            float z=sx[3*i]*phy[l]+sx[3*i+1]*d;
            oy[l]=z; d=sx[3*i+2]*d+z;
        }
        v[m]=hy[m]+cx[k]*d;
    }
    """,
    )
    e = mx.fast.metal_kernel(
        name="tmz_electric",
        header=header,
        input_names=[
            "ez",
            "hx",
            "hy",
            "pex",
            "pey",
            "ca",
            "cb",
            "sx",
            "sy",
            "inv",
            "drive",
        ],
        output_names=["result", "ox", "oy"],
        source=prefix
        + """
    if(i==0 || i==X-1 || j==0 || j==Y-1){result[t]=0;return;}
    uint a=(i-1)*(Y-2)+j-1;
    uint m=b*(X-1)*Y+k, n=(b*X+i)*(Y-1)+j;
    float dx=(hy[m]-hy[m-Y])*inv[0], dy=(hx[n]-hx[n-1])*inv[1];
    if(i<P || i>=X-P){
        uint l=(b*2*(P-1)+(i<P?i-1:i+2*P-X-1))*(Y-2)+j-1;
        float z=sx[3*(i-1)]*pex[l]+sx[3*(i-1)+1]*dx;
        ox[l]=z; dx=sx[3*(i-1)+2]*dx+z;
    }
    if(j<Q || j>=Y-Q){
        uint l=(b*(X-2)+i-1)*2*(Q-1)+(j<Q?j-1:j+2*Q-Y-1);
        float z=sy[3*(j-1)]*pey[l]+sy[3*(j-1)+1]*dy;
        oy[l]=z; dy=sy[3*(j-1)+2]*dy+z;
    }
    result[t]=ca[a]*ez[t]+cb[a]*(dx-dy)+(k==S?drive[b]:0.0f);
    """,
    )
    return h, e


def _profile(c, axis):
    if c is None:
        return mx.zeros((1,))
    return mx.stack(
        [getattr(c, name + axis).reshape(-1) for name in ("b_", "a_", "inv_k_")], axis=1
    )


class PointPlan:
    """Reusable final-field TMz plan for one point per independent waveform.

    Inputs are additive Ez increments, shape (time,batch), float32. For
    physical current multiply half-step samples by -cb at the source.
    Output Ez,Hx,Hy has leading batch axis. No monitor/snapshot support.
    """

    def __init__(self, solver, point, *, engine="mlx", block=8):
        if solver.polarization != "TMz" or engine not in ("mlx", "metal"):
            raise ValueError("TMz and mlx or metal required")
        if not isinstance(block, int) or not 1 <= block <= 32:
            raise ValueError("block must be 1..32")
        if len(point) != 2 or any(not isinstance(i, int) or i <= 0 for i in point):
            raise ValueError("positive interior index required")
        solver._validate_tmz_interior(point)
        if not all(isinstance(x, int) for x in point):
            raise ValueError("integer point required")
        g = solver.grid
        self.nx, self.ny = g.nx, g.ny
        self.block = block
        self.engine = engine
        self.chunks = {}
        self.px, self.py = g.npml_x, g.npml_y
        c = solver.cpml
        self.pml = c is not None
        coeff = (solver._ca_ez, solver._cb_ez, solver._ch_x, solver._ch_y)
        inv = (1 / g.dx, 1 / g.dy)
        if engine == "metal":
            if mx.default_device() != mx.gpu:
                raise ValueError("Metal requires GPU")
            self.kernels = _metal(g.nx, g.ny, self.px, self.py, *point)
            self.args = (
                *coeff,
                *(_profile(c, a) for a in ("hx", "hy", "ex", "ey")),
                mx.array(inv, dtype=mx.float32),
            )
        else:
            profile = (
                tuple(
                    getattr(c, n + a)
                    for a in ("ex", "ey", "hx", "hy")
                    for n in ("b_", "a_", "inv_k_")
                )
                if c
                else ()
            )
            self.args = (*coeff, *profile)
            step = _step_tmz_cpml if c else _step_tmz_pec

            def chunk(wave, *args):
                state = args[: 7 if c else 3]
                params = args[len(state) :]
                for i in range(wave.shape[0]):
                    e, *rest = step(*state, *params, *inv)
                    state = (e.at[point].add(wave[i, 0]), *rest)
                return state

            self.chunk = mx.compile(chunk)

    def __call__(self, wave):
        if wave.ndim != 2 or wave.dtype != mx.float32 or min(wave.shape) < 1:
            raise ValueError("expected nonempty float32 (time,batch)")
        n, b = wave.shape
        x, y = self.nx, self.ny
        shapes = [(x, y), (x, y - 1), (x - 1, y)]
        if self.engine == "mlx":
            if b != 1:
                raise ValueError("use metal for batch > 1")
            if self.pml:
                shapes += shapes[1:] + [(x - 2, y - 2)] * 2
            state = tuple(mx.zeros(s) for s in shapes)
            for i in range(0, n, self.block):
                state = self.chunk(wave[i : i + self.block], *state, *self.args)
                if (i // self.block + 1) % max(1, 32 // self.block) == 0:
                    mx.eval(*state)
            return tuple(v[None] for v in state[:3])
        if mx.default_device() != mx.gpu:
            raise ValueError("Metal requires GPU")
        p, q = self.px, self.py
        sizes = [
            x * 2 * q,
            2 * p * y,
            2 * max(p - 1, 0) * (y - 2),
            (x - 2) * 2 * max(q - 1, 0),
        ]
        shapes = [(b, *s) for s in shapes] + [(b, max(s, 1)) for s in sizes]
        e, hx, hy, phx, phy, pex, pey = [mx.zeros(s) for s in shapes]
        state = (e, hx, hy, phx, phy, pex, pey)
        if b not in self.chunks:
            self.chunks.clear()
            self.chunks[b] = self._compile_metal(b, shapes)
        chunk = self.chunks[b]
        for i in range(0, n, self.block):
            state = chunk(wave[i : i + self.block], *state, *self.args)
            if (i // self.block + 1) % 2 == 0:
                mx.eval(*state)
        return state[:3]

    def _compile_metal(self, b, shapes):
        x, y = self.nx, self.ny
        hstep, estep = self.kernels
        common = {
            "grid": (b * x * y, 1, 1),
            "threadgroup": (256, 1, 1),
            "output_dtypes": [mx.float32] * 4,
        }

        def chunk(
            wave, e, hx, hy, phx, phy, pex, pey, ca, cb, cx, cy, sx, sy, ex, ey, inv
        ):
            for i in range(wave.shape[0]):
                hx, hy, phx, phy = hstep(
                    inputs=[e, hx, hy, phx, phy, cx, cy, sx, sy, inv],
                    output_shapes=shapes[1:5],
                    **common,
                )
                e, pex, pey = estep(
                    inputs=[e, hx, hy, pex, pey, ca, cb, ex, ey, inv, wave[i]],
                    output_shapes=[shapes[0], *shapes[5:]],
                    grid=common["grid"],
                    threadgroup=common["threadgroup"],
                    output_dtypes=[mx.float32] * 3,
                )
            return e, hx, hy, phx, phy, pex, pey

        return mx.compile(chunk)


def terminal_gradient(eps, drive, point, dt, dx, *, span=32):
    """PEC square cells, unit permeability. Differentiate sum(Ez_final**2).

    drive is an additive field increment, independent of eps. span=0 uses
    full reverse mode. Positive span retains only block-boundary states.
    """
    if (
        eps.ndim != 2
        or drive.ndim != 1
        or drive.size == 0
        or span < 0
        or min(eps.shape) < 3
    ):
        raise ValueError("invalid PEC grid, waveform or checkpoint interval")
    x, y = eps.shape
    if not (0 < point[0] < x - 1 and 0 < point[1] < y - 1 and dt > 0 and dx > 0):
        raise ValueError("interior point and positive spacings required")
    state = (mx.zeros((x, y)), mx.zeros((x, y - 1)), mx.zeros((x - 1, y)))

    def advance(material, e, hx, hy, wave):
        cb = dt / material[1:-1, 1:-1]
        for k in range(wave.size):
            e, hx, hy = _step_tmz_pec(e, hx, hy, 1.0, cb, dt, dt, 1 / dx, 1 / dx)
            e = e.at[point].add(wave[k])
        return e, hx, hy

    if not span:

        def loss(m):
            return mx.sum(advance(m, *state, drive)[0] ** 2)

        return mx.value_and_grad(loss)(eps)
    saved = []
    for i in range(0, drive.size, span):
        w = drive[i : i + span]
        saved.append((state, w))
        state = advance(eps, *state, w)
        mx.eval(*state)
    value = mx.sum(state[0] ** 2)
    bars = [2 * state[0], mx.zeros_like(state[1]), mx.zeros_like(state[2])]
    grad = mx.zeros_like(eps)
    while saved:
        fields, w = saved.pop()
        _, (part, *bars) = mx.vjp(advance, [eps, *fields, w], [*bars])
        bars = bars[:3]
        grad = grad + part
        mx.eval(grad, *bars)
    return value, grad
