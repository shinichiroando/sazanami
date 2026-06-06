"""Saddle global contour solver: per-image F_saddle(w) from full Psi.

Workflow:
1. Build heavy-only Psi and full Psi (host + heavy + all light subs)
2. Sample I(tau) on a log-spaced grid around tau_sad for both lenses
3. Compute Delta I(tau) = I_full(tau) - I_heavy(tau)  -- this isolates the
   WO sub modulation of the saddle's log singularity (smooth min/max
   contributions cancel since they are virtually unchanged by subs)
4. Filon-FT to get Delta F(w) = (w/2pi i) integral of Delta I exp(iw tau) dtau
5. F_saddle_full(w) = F_GO_sad + Delta F(w)
   where F_GO_sad = -i sqrt|mu_sad| exp(iw tau_sad)
6. Return |F_saddle_full|/|F_GO_sad| as the WO modulation envelope

The contour tracer is a robust variant: the start point is chosen
**perpendicular to the saddle-min axis** so the radial Newton search
cannot drift onto sub-induced auxiliary loops near the saddle (the WO
sub cloud is concentrated along the saddle position).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sazanami_lib.contour_tracer import (
    TracerOptions,
    trace_closed_contour,
    project_to_level_set,
)


# ---------------------------------------------------------------------------
# Robust start-point finder
# ---------------------------------------------------------------------------

def find_start_main_contour(
    Psi,
    y_code: float,
    tau: float,
    x_center: np.ndarray,
    x_avoid: np.ndarray,
    *,
    perp_seed_radii: Sequence[float] | None = None,
    project_tol: float = 1.0e-10,
    project_max_iter: int = 80,
) -> np.ndarray | None:
    """Find a point on {phi=tau} on the main contour around ``x_center``.

    Strategy: search radially from ``x_center`` in directions
    perpendicular to ``x_center - x_avoid``. The "avoid" point is where
    sub-induced auxiliary loops are concentrated (the saddle in our
    case), so going perpendicular ensures the radial ray does not
    pierce any auxiliary feature.

    Tries radii at multiple values and two perpendicular signs; returns
    the FIRST point that projects successfully onto the level set.
    """
    if perp_seed_radii is None:
        perp_seed_radii = (5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1, 3e-1)
    axis = x_center - x_avoid
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-20:
        return None
    perp = np.array([-axis[1], axis[0]]) / axis_norm
    for sgn in (+1, -1):
        for r in perp_seed_radii:
            x0 = x_center + sgn * r * perp
            x_proj, ok = project_to_level_set(
                Psi, y_code, tau, x0,
                max_iter=project_max_iter, tol=project_tol,
            )
            if ok:
                return x_proj
    return None


# ---------------------------------------------------------------------------
# Single-tau driver
# ---------------------------------------------------------------------------

def compute_I_tau(
    Psi,
    y_code: float,
    tau: float,
    x_center: np.ndarray,
    x_avoid: np.ndarray,
    sub_centers: np.ndarray | None = None,
    sub_rs: np.ndarray | None = None,
    opts: TracerOptions | None = None,
) -> tuple[float, bool, int]:
    """Return (I_tau, closed, n_steps)."""
    if opts is None:
        opts = TracerOptions(ds_max=2e-3, R_outer=2.5,
                              max_steps=30_000, safety=0.25)
    x_start = find_start_main_contour(Psi, y_code, tau, x_center, x_avoid)
    if x_start is None:
        return (np.nan, False, 0)
    res = trace_closed_contour(
        Psi, y_code, tau, x_start,
        sub_centers=sub_centers, sub_rs=sub_rs, opts=opts,
    )
    return (res.I_tau, res.closed, res.n_steps)


# ---------------------------------------------------------------------------
# Filon-FT for oscillatory integrals
# ---------------------------------------------------------------------------

def filon_ft_vectorised(
    tau: np.ndarray,
    f: np.ndarray,
    w_arr: np.ndarray,
) -> np.ndarray:
    """Compute integral_{tau} f(tau) * exp(i w tau) dtau via piecewise-linear
    Filon quadrature, vectorised over w.

    Uses analytic integration of (a + b*tau) * exp(i*w*tau) over each
    segment; robust for arbitrary w.
    """
    tau = np.asarray(tau, dtype=float)
    f = np.asarray(f, dtype=np.complex128)
    w = np.asarray(w_arr, dtype=float)
    t0 = tau[:-1]
    t1 = tau[1:]
    dt = t1 - t0
    f0 = f[:-1]
    f1 = f[1:]
    b = (f1 - f0) / dt
    e0 = np.exp(1j * np.outer(t0, w))
    e1 = np.exp(1j * np.outer(t1, w))
    w_safe = np.where(np.abs(w) < 1e-14, 1.0, w)
    iw = 1j * w_safe
    I1 = (e1 - e0) / iw[None, :]
    I2 = (dt[:, None] * e1) / iw[None, :] - (e1 - e0) / (iw[None, :] ** 2)
    seg = f0[:, None] * I1 + b[:, None] * I2
    is_zero = np.abs(w) < 1e-14
    if is_zero.any():
        trap = (0.5 * (f0 + f1) * dt)[:, None]
        seg[:, is_zero] = trap
    return seg.sum(axis=0)


# ---------------------------------------------------------------------------
# Per-seed full worker
# ---------------------------------------------------------------------------

@dataclass
class SaddleFwResult:
    seed: int
    tau_grid: np.ndarray
    I_heavy: np.ndarray
    I_full: np.ndarray
    closed_heavy: np.ndarray
    closed_full: np.ndarray
    n_heavy: np.ndarray
    n_full: np.ndarray
    phi_min: float
    phi_sad: float
    mu_sad: float
    w_macro: np.ndarray
    F_sad: np.ndarray
    F_GO_sad: np.ndarray
    info: dict


def compute_saddle_Fw_one_seed(
    seed: int,
    *,
    macro_builder,
    w_macro: np.ndarray,
    tau_offset_log_range: tuple[float, float] = (1.0e-10, 5.0e-3),
    n_tau_each_side: int = 40,
) -> SaddleFwResult:
    """Run the full Direction γ pipeline for a single seed."""
    macro, micro, Psi_heavy, Psi_full, sub_centers, sub_rs = macro_builder(seed)
    img_min = next(im for im in macro.images if im["type"] == "minimum")
    img_sad = next(im for im in macro.images if im["type"] == "saddle")
    phi_min = float(img_min["fermat"])
    phi_sad = float(img_sad["fermat"])
    mu_sad = float(1.0 / abs(img_sad["detA"]))
    x_min = np.array([img_min["x1_code"], img_min["x2_code"]])
    x_sad = np.array([img_sad["x1_code"], img_sad["x2_code"]])
    x_max_origin = np.array([0.0, 0.0])

    offs = np.geomspace(tau_offset_log_range[0], tau_offset_log_range[1],
                         n_tau_each_side)
    tau_grid = np.concatenate([phi_sad - offs[::-1], phi_sad + offs])
    tau_grid = np.sort(tau_grid)

    n_tau = tau_grid.size
    I_h = np.full(n_tau, np.nan)
    I_f = np.full(n_tau, np.nan)
    closed_h = np.zeros(n_tau, dtype=bool)
    closed_f = np.zeros(n_tau, dtype=bool)
    n_h = np.zeros(n_tau, dtype=int)
    n_f = np.zeros(n_tau, dtype=int)

    opts = TracerOptions(ds_max=2e-3, R_outer=2.5,
                          max_steps=30_000, safety=0.25)

    for i, tau in enumerate(tau_grid):
        if tau < phi_sad:
            x_center = x_min
            x_avoid = x_sad
        else:
            x_center = x_max_origin
            x_avoid = x_sad
        I_h[i], closed_h[i], n_h[i] = compute_I_tau(
            Psi_heavy, macro.y_code, tau, x_center, x_avoid,
            None, None, opts,
        )
        I_f[i], closed_f[i], n_f[i] = compute_I_tau(
            Psi_full, macro.y_code, tau, x_center, x_avoid,
            sub_centers, sub_rs, opts,
        )

    delta_I = I_f - I_h
    bad = ~(np.isfinite(I_h) & np.isfinite(I_f)
            & closed_h & closed_f)
    if bad.any():
        good_idx = np.where(~bad)[0]
        bad_idx = np.where(bad)[0]
        if good_idx.size >= 2:
            delta_I[bad_idx] = np.interp(
                tau_grid[bad_idx], tau_grid[good_idx], delta_I[good_idx],
            )

    dI_exp = filon_ft_vectorised(
        tau_grid, delta_I.astype(np.complex128), w_macro,
    )
    Delta_F = (w_macro / (2.0 * np.pi * 1j)) * dI_exp

    F_GO_sad = -1j * np.sqrt(mu_sad) * np.exp(1j * w_macro * phi_sad)
    F_sad = F_GO_sad + Delta_F

    return SaddleFwResult(
        seed=seed,
        tau_grid=tau_grid,
        I_heavy=I_h, I_full=I_f,
        closed_heavy=closed_h, closed_full=closed_f,
        n_heavy=n_h, n_full=n_f,
        phi_min=phi_min, phi_sad=phi_sad, mu_sad=mu_sad,
        w_macro=w_macro,
        F_sad=F_sad, F_GO_sad=F_GO_sad,
        info=dict(
            n_subs_total=int(sub_centers.shape[0]),
            x_sad=tuple(x_sad), x_min=tuple(x_min),
        ),
    )


__all__ = [
    "find_start_main_contour",
    "compute_I_tau",
    "filon_ft_vectorised",
    "compute_saddle_Fw_one_seed",
    "SaddleFwResult",
]
