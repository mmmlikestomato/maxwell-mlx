"""Experimental objectives and convergence checks for wavelength routing."""

import numpy as np


def stable(rows, tolerance=0.005):
    """Require two successive small changes and identical selection decisions."""
    if len(rows) < 3:
        return False
    for a, b in zip(rows[-3:-1], rows[-2:], strict=True):
        if b["steps"] <= a["steps"] or any(
            a[k] != b[k] for k in ("ranking", "accepted")
        ):
            return False
        x, y = np.asarray(a["power"]), np.asarray(b["power"])
        if x.shape != y.shape or not np.max(abs(x - y)) < tolerance:
            return False
    return True


def residuals(power, limit=0.01):
    """Minimum intended power and signed individual leakage violations.

    Last axis contains (desired, undesired) normalized powers per condition.
    """
    p = np.asarray(power, float)
    if (
        p.ndim < 2
        or p.shape[-1] != 2
        or not p.size
        or not np.isfinite(p).all()
        or (p < 0).any()
    ):
        raise ValueError("finite nonnegative power pairs required")
    if not 0 <= limit <= 1:
        raise ValueError("invalid leakage limit")
    return float(p[..., 0].min()), p[..., 1].ravel() - limit


def rank(row):
    return max(0.0, row["violation"]), -row["minimum"]


def optimize(measure, start, bounds, method, budget=96, limit=0.01, seed=60):
    """Maximize worst transmission. Keep all physical evaluations, including rejects."""
    from scipy.optimize import minimize

    lo, hi = np.asarray(bounds, float).T
    start = np.asarray(start, float)
    if (
        start.shape != lo.shape
        or not np.isfinite([lo, hi, start]).all()
        or (lo >= hi).any()
        or (start < lo).any()
        or (start > hi).any()
    ):
        raise ValueError("invalid design box or start")
    if (
        method not in ("random", "minimax", "augmented")
        or type(budget) is not int
        or budget < 1
    ):
        raise ValueError("invalid method or budget")
    history = []
    cache = {}

    class Budget(Exception):
        pass

    def sample(u):
        key = tuple(u)
        if key not in cache:
            if len(history) >= budget:
                raise Budget
            x = lo + u * (hi - lo)
            p = np.array(measure(x), dtype=float, copy=True)
            low, g = residuals(p, limit)
            history.append(
                {
                    "x": x.tolist(),
                    "power": p.tolist(),
                    "minimum": low,
                    "violation": float(g.max()),
                }
            )
            cache[key] = p
        return cache[key]

    u = (start - lo) / (hi - lo)
    low, _ = residuals(sample(u), limit)
    z = np.r_[u, low]

    def inequalities(z):
        p = sample(z[:-1])
        return np.r_[z[-1] - p[..., 0].ravel(), p[..., 1].ravel() - limit]

    box = [(0.0, 1.0)] * len(z)
    try:
        if method == "random":
            rng = np.random.default_rng(seed)
            for _ in range(budget - 1):
                sample(rng.random(len(u)))
        elif method == "minimax":
            # First minimize the maximum positive violation if the seed is infeasible.
            if history[0]["violation"] > 0:
                phase = minimize(
                    lambda v: v[-1],
                    np.r_[u, history[0]["violation"]],
                    method="SLSQP",
                    bounds=box,
                    constraints={
                        "type": "ineq",
                        "fun": lambda v: v[-1] + limit - sample(v[:-1])[..., 1].ravel(),
                    },
                    options={"ftol": 1e-10, "maxiter": budget},
                )
                z[:-1] = phase.x[:-1]
                z[-1] = sample(z[:-1])[..., 0].min()
            result = minimize(
                lambda v: -v[-1],
                z,
                method="SLSQP",
                bounds=box,
                constraints={"type": "ineq", "fun": lambda v: -inequalities(v)},
                options={"ftol": 1e-10, "maxiter": budget},
            )
            # A boundary returned a few ulps outside the constraint must be
            # re-evaluated just inside it, without relaxing the limit.
            end = result.x[:-1]
            if sample(end)[..., 1].max() > limit and history[0]["violation"] <= 0:
                sample(end + 1e-9 * (u - end))
        else:
            multipliers = np.zeros_like(inequalities(z))
            penalty = 10.0
            for _ in range(8):

                def loss(v, lam=multipliers, rho=penalty):
                    positive = np.maximum(0, lam + rho * inequalities(v))
                    return -v[-1] + positive @ positive / (2 * rho)

                result = minimize(
                    loss, z, bounds=box, method="L-BFGS-B", options={"maxiter": 6}
                )
                z = result.x
                multipliers = np.maximum(0, multipliers + penalty * inequalities(z))
                penalty *= 3
    except Budget:
        pass
    return history


def strips(y, width, gap, bias=0.0, minimum=0.12):
    """Signed distance to two symmetric strips. All lengths are in µm."""
    if (
        not np.isfinite([width, gap, bias, minimum]).all()
        or minimum <= 0
        or min(width + 2 * bias, gap - 2 * bias) < minimum - 1e-12
    ):
        raise ValueError("minimum line or gap violated")
    return np.abs(np.abs(y) - (width + gap) / 2) - width / 2 - bias


def occupancy(y, width, gap, bias, dx):
    """Cell-averaged strip occupancy and derivatives w.r.t. width and gap.

    Exact for dx below both feature sizes. At cell boundary ties use the
    midpoint of the one-sided derivatives.
    """
    if not 0 < dx <= 0.12:
        raise ValueError("cell size must be in (0,0.12] µm")
    d = strips(y, width, gap, bias)
    side = np.sign(np.abs(y) - (width + gap) / 2)
    slope = (
        np.where(np.isclose(abs(d), dx / 2, rtol=0, atol=1e-12), 0.5, abs(d) < dx / 2)
        / dx
    )
    return np.clip(0.5 - d / dx, 0, 1), slope * (1 + side) / 2, slope * side / 2


def advance_level_set(phi, velocity, dx, dt):
    """One Godunov upwind step for phi_t + velocity * |grad phi| = 0.

    Uniform 2-D grid, negative inside, zero normal difference at outer faces.
    Velocity is in length/time. This update does not reinitialize distance or
    enforce fabrication limits. Recheck both phases after moving the interface.
    """
    phi = np.asarray(phi, float)
    if phi.ndim != 2 or min(phi.shape) < 2 or not np.isfinite(phi).all():
        raise ValueError("finite 2-D level set required")
    speed = np.broadcast_to(np.asarray(velocity, float), phi.shape)
    if (
        not np.isfinite(speed).all()
        or not np.isfinite([dx, dt]).all()
        or min(dx, dt) <= 0
    ):
        raise ValueError("finite speed and positive grid/time steps required")
    if 2 * dt * np.max(abs(speed)) > dx:
        raise ValueError("level-set CFL limit exceeded")
    squared = np.zeros_like(phi)
    for axis in (0, 1):
        slopes = np.diff(phi, axis=axis) / dx
        padding = [(0, 0), (0, 0)]
        padding[axis] = (1, 0)
        back = np.pad(slopes, padding)
        padding[axis] = (0, 1)
        forward = np.pad(slopes, padding)
        # Reverse the stencil for negative normal speeds.
        up = np.where(speed >= 0, back, -back)
        down = np.where(speed >= 0, -forward, forward)
        squared += np.maximum(0, np.maximum(up, down)) ** 2
    return phi - dt * speed * np.sqrt(squared)


def compare_windows(rows):
    """Compare every shorter window with the final window, without re-solving."""
    ref = rows[-1]
    result = []
    prev = None
    for row in rows:
        t = np.array(row["power"])
        delta = abs(t - ref["power"])
        flags = np.array(row["accepted"])
        accepted = np.array(ref["accepted"])
        result.append(
            {
                "steps": row["steps"],
                "change": None if prev is None else float(abs(t - prev).max()),
                "target_error": float(delta.diagonal(axis1=2, axis2=3).max()),
                "leak_error": float(
                    max(delta[..., 0, 1].max(), delta[..., 1, 0].max())
                ),
                "ranking_match": row["ranking"] == ref["ranking"],
                "false_accepts": int(np.sum(flags & ~accepted)),
                "false_rejects": int(np.sum(~flags & accepted)),
            }
        )
        prev = t
    return {
        "reference": ref["steps"],
        "status": "stable" if ref["stable"] else "cap reached without convergence",
        "windows": result,
    }
