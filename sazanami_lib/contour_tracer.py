"""Iso-Fermat contour tracer in 2D macro frame with adaptive arc length.

For a composite Fermat potential

    phi(x) = 0.5 |x - y|^2 - Psi(x)

we trace iso-Fermat curves {phi(x) = tau} as continuous polygonal arcs
in (x1, x2). The arc-length step `ds` is adaptive: when the path is in
the influence radius of a subhalo of scale rs_sub, ds is at most a
fraction of rs_sub; otherwise ds is bounded by a curvature-aware
default. This gives the user-requested "fine grid near saddle / coarse
grid far from saddle" behavior.

I(tau) = oint_{phi=tau} ds / |grad phi| is accumulated along the trace
(this is the standard MultiContour integrand).

This module is intentionally pure-Python and depends only on a Psi
object that exposes ``psi``, ``dpsi_vec``, ``ddpsi_vec``. Newton in 1D
on the normal direction is used as a corrector after each predictor
step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Fermat helpers
# ---------------------------------------------------------------------------

def fermat_value(Psi, y_code: float, x: np.ndarray) -> float:
    return float(0.5 * ((x[0] - y_code) ** 2 + x[1] ** 2)
                 - Psi.psi(float(x[0]), float(x[1])))


def fermat_grad(Psi, y_code: float, x: np.ndarray) -> np.ndarray:
    d1, d2 = Psi.dpsi_vec(float(x[0]), float(x[1]))
    return np.array([x[0] - y_code - d1, x[1] - d2], dtype=float)


def fermat_hessian(Psi, y_code: float, x: np.ndarray) -> np.ndarray:
    d11, d12, d22 = Psi.ddpsi_vec(float(x[0]), float(x[1]))
    return np.array([[1.0 - d11, -d12], [-d12, 1.0 - d22]], dtype=float)


# ---------------------------------------------------------------------------
# Corrector: project x to the iso-Fermat curve
# ---------------------------------------------------------------------------

def project_to_level_set(
    Psi,
    y_code: float,
    tau: float,
    x_init: np.ndarray,
    *,
    max_iter: int = 50,
    tol: float = 1.0e-10,
) -> tuple[np.ndarray, bool]:
    """Project ``x_init`` to the curve {phi=tau} by moving along grad phi.

    Returns (x_projected, success). On success, |phi(x_projected) - tau|
    is below ``tol`` (in absolute units of phi).
    """
    x = np.asarray(x_init, dtype=float).copy()
    for _ in range(max_iter):
        f = fermat_value(Psi, y_code, x) - tau
        if abs(f) < tol:
            return x, True
        g = fermat_grad(Psi, y_code, x)
        g2 = float(np.dot(g, g))
        if g2 < 1.0e-30:
            return x, False
        x = x - (f / g2) * g
    return x, False


# ---------------------------------------------------------------------------
# Step-size control
# ---------------------------------------------------------------------------

@dataclass
class TracerOptions:
    ds_min: float = 1.0e-7
    ds_max: float = 5.0e-2
    safety: float = 0.3
    sub_factor: float = 0.5
    curv_factor: float = 0.3
    sub_proximity: float = 3.0
    max_steps: int = 200_000
    close_tol_factor: float = 2.0
    R_outer: float = 1.5
    project_max_iter: int = 50
    project_tol: float = 1.0e-10


def _adaptive_ds(
    x: np.ndarray,
    grad: np.ndarray,
    sub_centers: np.ndarray,
    sub_rs: np.ndarray,
    opts: TracerOptions,
) -> float:
    """Pick step size based on proximity to subs and local curvature.

    Heuristics (pick the smallest of the candidates):
    - ds_max (default coarse step)
    - sub_factor * (rs of any nearby sub)
    - curv_factor / |grad phi|  (where curvature gets large, |grad| can be small)
    """
    candidates = [opts.ds_max]

    if sub_centers.size > 0:
        diffs = sub_centers - x[None, :]
        dists = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))
        rs = sub_rs
        within = dists < opts.sub_proximity * rs
        if within.any():
            local_scale = np.maximum(
                rs[within] * opts.sub_factor,
                dists[within] * 0.5 * opts.sub_factor,
            )
            candidates.append(float(local_scale.min()))

    gnorm = float(np.linalg.norm(grad))
    if gnorm > 1.0e-20:
        candidates.append(opts.curv_factor / gnorm)

    ds = max(min(candidates) * opts.safety, opts.ds_min)
    return min(ds, opts.ds_max)


# ---------------------------------------------------------------------------
# Trace a single contour
# ---------------------------------------------------------------------------

@dataclass
class TraceResult:
    points: np.ndarray
    arc_length: np.ndarray
    grad_norm: np.ndarray
    integrand: np.ndarray
    I_tau: float
    closed: bool
    escaped: bool
    n_steps: int
    failure_reason: str = ""


def trace_closed_contour(
    Psi,
    y_code: float,
    tau: float,
    x_start: np.ndarray,
    sub_centers: np.ndarray | None = None,
    sub_rs: np.ndarray | None = None,
    *,
    opts: TracerOptions = TracerOptions(),
    initial_direction: int = +1,
) -> TraceResult:
    """Walk along {phi=tau} from x_start until closure or escape."""
    if sub_centers is None:
        sub_centers = np.zeros((0, 2), dtype=float)
        sub_rs = np.zeros(0, dtype=float)
    sub_centers = np.asarray(sub_centers, dtype=float)
    sub_rs = np.asarray(sub_rs, dtype=float)

    x0, ok = project_to_level_set(Psi, y_code, tau, x_start,
                                  max_iter=opts.project_max_iter,
                                  tol=opts.project_tol)
    if not ok:
        return TraceResult(
            points=np.array([x_start]), arc_length=np.zeros(1),
            grad_norm=np.zeros(1), integrand=np.zeros(1),
            I_tau=0.0, closed=False, escaped=False, n_steps=0,
            failure_reason="initial projection failed",
        )

    pts = [x0.copy()]
    gnorms = []
    integ = []
    arc = [0.0]
    cum = 0.0
    closed = False
    escaped = False
    ds_init = None
    reason = ""

    x = x0.copy()
    direction_sign = +1 if initial_direction > 0 else -1
    for step in range(opts.max_steps):
        g = fermat_grad(Psi, y_code, x)
        gnorm = float(np.linalg.norm(g))
        if gnorm < 1.0e-20:
            reason = "grad phi vanished (critical point on contour)"
            break
        gnorms.append(gnorm)
        tang = direction_sign * np.array([-g[1], g[0]]) / gnorm
        ds = _adaptive_ds(x, g, sub_centers, sub_rs, opts)
        if ds_init is None:
            ds_init = ds
        x_pred = x + ds * tang
        x_new, ok = project_to_level_set(
            Psi, y_code, tau, x_pred,
            max_iter=opts.project_max_iter,
            tol=opts.project_tol,
        )
        if not ok:
            reason = f"corrector failed at step {step}"
            break
        ds_actual = float(np.linalg.norm(x_new - x))
        integ.append(ds_actual / max(gnorm, 1.0e-30))
        cum += ds_actual
        arc.append(cum)
        pts.append(x_new.copy())

        if step > 20 and np.linalg.norm(x_new - x0) < opts.close_tol_factor * ds_init:
            closed = True
            break
        if np.linalg.norm(x_new) > opts.R_outer:
            escaped = True
            reason = f"escaped R_outer={opts.R_outer:.4f} at step {step}"
            break

        x = x_new

    points = np.asarray(pts, dtype=float)
    arc_length = np.asarray(arc, dtype=float)
    if len(pts) > len(gnorms):
        gnorms.append(float(np.linalg.norm(fermat_grad(Psi, y_code, pts[-1]))))
    grad_norm = np.asarray(gnorms, dtype=float)
    integrand = np.asarray(integ, dtype=float)
    if len(integrand) == 0:
        I_tau = 0.0
    else:
        I_tau = float(np.sum(integrand))

    return TraceResult(
        points=points, arc_length=arc_length, grad_norm=grad_norm,
        integrand=integrand, I_tau=I_tau,
        closed=closed, escaped=escaped, n_steps=len(pts) - 1,
        failure_reason=reason,
    )


# ---------------------------------------------------------------------------
# Find a starting point on a level set near a critical point
# ---------------------------------------------------------------------------

def find_start_on_contour(
    Psi,
    y_code: float,
    tau: float,
    x_cp: np.ndarray,
    *,
    direction: np.ndarray | None = None,
    r_init: float = 1.0e-3,
    r_max: float = 1.0,
    n_radii: int = 60,
    tol: float = 1.0e-10,
) -> np.ndarray | None:
    """Search radially from a critical point for a point on {phi=tau}."""
    if direction is None:
        direction = np.array([1.0, 0.0])
    direction = np.asarray(direction, dtype=float)
    dnorm = np.linalg.norm(direction)
    if dnorm < 1.0e-20:
        return None
    direction = direction / dnorm

    radii = np.geomspace(r_init, r_max, n_radii)
    for r in radii:
        x0 = np.asarray(x_cp, dtype=float) + r * direction
        x_proj, ok = project_to_level_set(Psi, y_code, tau, x0,
                                          max_iter=80, tol=tol)
        if ok:
            return x_proj
    return None


__all__ = [
    "TracerOptions",
    "TraceResult",
    "fermat_value",
    "fermat_grad",
    "fermat_hessian",
    "project_to_level_set",
    "trace_closed_contour",
    "find_start_on_contour",
]
