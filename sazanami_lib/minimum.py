"""sazanami_lib.minimum -- minimum-image wave-optics F(w)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import sici

import dataclasses

from sazanami_lib.contour_tracer import (
    TracerOptions,
    fermat_grad,
    fermat_hessian,
    fermat_value,
    trace_closed_contour,
)
from sazanami_lib.solver import (
    filon_ft_vectorised,
    find_start_main_contour,
)

# Optional C fast path (built via sazanami_lib/wo_trace_c/Makefile).
# Falls back transparently to the pure-Python tracer if unavailable.
try:
    from sazanami_lib.wo_trace_c.wo_trace_c import (
        C_AVAILABLE as _C_OK,
        lens_to_comps as _lens_to_comps,
        min_trace_single_c as _min_c,
        saddle_one_s_c as _sad_c,
        build_tnfw_comps as _build_tnfw,
        set_radtab as _set_radtab,
    )
except Exception:
    _C_OK = False

# Optional tNFW full-lens saddle-trace override: when set by
# compute_saddle_fw_wo(tnfw_n=...), _sad_trace_single traces the
# physical tNFW comps (gate-validated type-4 + radtab) for the
# FULL lens instead of _lens_to_comps(Psi) (the 2-NFW-diff). The
# GO trace (sub_centers=None) is unaffected. None => legacy
# 2-NFW-diff behaviour (back-compat).
_TNFW_FULL = None        # (arr, n, radtab) or None

USE_C = bool(_C_OK)


from sazanami_lib.core import (  # noqa: F401
    MIN_ACC, SAD_ACC,
    _ShiftedPsi, WOImage, _classify, refine_wo_image,
    analytic_step_ft, analytic_log_ft,
    _const_tail_ft, _logtail_ft,
    _pool_init, _pool_one, _parallel_trace,
)


@dataclass
class MinFwResult:
    s_grid: np.ndarray
    I_GO: np.ndarray
    I_full: np.ndarray
    closed_GO: np.ndarray
    closed_full: np.ndarray
    phi_GO: float
    phi_full: float
    mu_GO: float
    mu_full: float
    w_WO: np.ndarray
    F_full: np.ndarray
    F_GO: np.ndarray
    delta_R: np.ndarray
    info: dict


def _min_trace_single(Psi, y_code, img: WOImage, s,
                      sub_centers, sub_rs, opts, max_steps_cap):
    """One closed minimum contour at offset ``s``. Returns (I, closed)."""
    s = float(s)
    x_avoid = img.x - np.array([1.0, 0.0])
    lam = np.linalg.eigvalsh(img.A)
    lam_min = float(np.min(np.abs(lam)))
    lam_max = float(np.max(np.abs(lam)))
    ds_div = MIN_ACC["ds_div"]
    ptol_fac = MIN_ACC["ptol_fac"]
    proj_iter = MIN_ACC["proj_iter"]
    if USE_C:
        # tNFW full-lens override (mirrors _sad_trace_single):
        # only the FULL trace (subs present); GO passes
        # sub_centers=None and keeps the macro Psi. radtab
        # installed for this call, cleared after.
        if (_TNFW_FULL is not None and sub_centers is not None):
            t_arr, t_n, t_rad = _TNFW_FULL
            _set_radtab(t_rad)
            try:
                out = _min_c((t_arr, t_n), y_code, img.phi, s,
                             img.x, x_avoid, lam_min, lam_max,
                             sub_centers, sub_rs, opts,
                             max_steps_cap, ds_div=ds_div,
                             ptol_fac=ptol_fac,
                             proj_iter=proj_iter)
            finally:
                _set_radtab(None)
            return out
        return _min_c(_lens_to_comps(Psi), y_code, img.phi, s,
                      img.x, x_avoid, lam_min, lam_max,
                      sub_centers, sub_rs, opts, max_steps_cap,
                      ds_div=ds_div, ptol_fac=ptol_fac,
                      proj_iter=proj_iter)
    psi_s = _ShiftedPsi(Psi, img.phi)
    r_small = np.sqrt(2.0 * s / lam_max)
    r_big = np.sqrt(2.0 * s / lam_min)
    radii = np.geomspace(max(0.05 * r_small, 1e-6), 8.0 * r_big, 40)
    ptol = ptol_fac * max(1.0, s)
    x_start = find_start_main_contour(
        psi_s, y_code, s, img.x, x_avoid,
        perp_seed_radii=tuple(radii), project_tol=ptol)
    if x_start is None:
        return (np.nan, False)
    # Scale-relative corrector tolerance (|phi_offset| ~ s) and a
    # contour-size step floor so the step count cannot explode at large s.
    o = dataclasses.replace(
        opts,
        ds_max=float(np.clip(r_big / ds_div, 1e-9, opts.ds_max)),
        ds_min=max(1e-12, r_big / (75.0 * ds_div)),
        project_tol=ptol,
        project_max_iter=int(proj_iter),
        max_steps=max_steps_cap,
    )
    res = trace_closed_contour(
        psi_s, y_code, s, x_start,
        sub_centers=sub_centers, sub_rs=sub_rs, opts=o)
    return (res.I_tau, res.closed)


# --- process-pool driver (GLoW lenses pickle cleanly) -----------------


def _trace_I_over_s(Psi, y_code, img: WOImage, s_grid,
                    sub_centers, sub_rs, opts, *,
                    verbose: bool = False, tag: str = "",
                    max_steps_cap: int = 80_000,
                    n_workers: int = 1):
    """Trace closed minimum contours over ``s`` (serial or process-pool).

    Works on the shifted potential so the level value is ``s`` (O(1)),
    not |phi| ~ 1e6.
    """
    if n_workers > 1:
        return _parallel_trace(
            "min", Psi, y_code, img, s_grid, sub_centers, sub_rs, opts,
            n_workers=n_workers, max_steps_cap=max_steps_cap,
            verbose=verbose, tag=tag)

    import time as _time
    I = np.full(s_grid.size, np.nan)
    closed = np.zeros(s_grid.size, dtype=bool)
    for i, s in enumerate(s_grid):
        t0 = _time.time()
        val, cl = _min_trace_single(
            Psi, y_code, img, s, sub_centers, sub_rs, opts, max_steps_cap)
        I[i] = val
        closed[i] = cl
        if verbose:
            print(f"  [{tag}] s={float(s):.3e} ({i+1}/{s_grid.size}) "
                  f"closed={cl} I={val:.5e} {_time.time()-t0:.1f}s",
                  flush=True)
    return I, closed


def compute_minimum_fw_wo(wo, w_WO: np.ndarray, *,
                          s_lo: float = 1e-3, s_hi: float = 150.0,
                          n_s: int = 60, verbose: bool = False,
                          n_workers: int = 1,
                          macro_subtract: bool = False,
                          tail_correct: bool = True,
                          tnfw_n: float | None = None,
                          window_transition: float = 0.0,
                          opts: TracerOptions | None = None) -> MinFwResult:
    """Corrected-recipe minimum F(w) in the WO frame.

    F_min(w) = √μ + (w/2πi) · FilonFT_s[ I(φ+s) - 2π√μ ]
    per lens (full = Psi_GO+WO subs; GO baseline = Psi_GO), each
    SELF-REFERENCED to its own image arrival time: the e^{iwφ}
    reference phase is NOT applied (fix 2026-07-17). This matches
    GLoW's ``Fw_FFT_C`` convention (I(tau) for a single lens is
    referenced to the minimum's own arrival time by construction) and
    the minimum-image contract assumed by the detection statistic
    (F_GO = √μ, real, no w-dependent phase — the min npz schema has no
    ``min_phifull`` field to strip it with, unlike the saddle's
    ``sad_phifull``).
    Before the fix e^{iw·img.phi} was baked in unconditionally, so any
    nonzero img.phi wound the phase across the band (full ±180°
    scatter at production w-ranges) and inflated any rho computed from
    F_full by orders of magnitude. Callers that need the
    absolute frame-referenced F can re-apply
    ``exp(1j*w_WO*phi_full)`` / ``exp(1j*w_WO*phi_GO)`` from the
    returned fields.

    ``macro_subtract`` MUST stay False for the minimum: the quadratic
    minimum's matched analytic macro template is exactly the constant
    2π√μ (its FT is the analytic step — √μ once self-referenced), so
    this per-lens formula IS already the rigorous reconstruction —
    there is no extra macro to subtract (unlike the saddle's arccosh).
    This default is validated against the independent legacy GLoW
    Psi_Ext result to ~0.04% (smoothed). ``macro_subtract=True``
    assembles F_full from F_GO plus the compact residual delta_R
    instead (with self-referencing the two lenses' phases coincide, so
    the historical spurious (e^{iwφ_g}-e^{iwφ_f})·macro term is gone);
    it is kept only for diagnostics.
    """
    if wo.image_type != "minimum":
        raise ValueError("compute_minimum_fw_wo expects image_type='minimum'")
    if opts is None:
        opts = TracerOptions(ds_max=5e-2, R_outer=1e9,
                             max_steps=250_000, safety=0.2,
                             curv_factor=0.15)

    img_GO = refine_wo_image(wo.Psi_GO_WO, wo.y_W, (0.0, 0.0), "minimum")
    img_full = refine_wo_image(wo.Psi_full_WO, wo.y_W, img_GO.x, "minimum")

    s_grid = np.geomspace(s_lo, s_hi, n_s)

    # Physical tNFW full lens (general n; n=inf abrupt). Routes
    # the FULL minimum trace through the gate-validated type-4
    # comps (clean analytic far field psi->M_t ln r, which the
    # recipe's empirical _logtail_ft fits naturally). n_workers
    # forced to 1 (the module-global override is process-local).
    global _TNFW_FULL
    if tnfw_n is not None:
        n_workers = 1
        _TNFW_FULL = _build_tnfw(_lens_to_comps(wo.Psi_full_WO),
                                 n=tnfw_n)
    try:
        I_g, cl_g = _trace_I_over_s(
            wo.Psi_GO_WO, wo.y_W, img_GO, s_grid,
            None, None, opts, verbose=verbose, tag="GO",
            n_workers=n_workers)
        I_f, cl_f = _trace_I_over_s(
            wo.Psi_full_WO, wo.y_W, img_full, s_grid,
            wo.sub_centers_WO, wo.sub_rs_WO, opts, verbose=verbose,
            tag="full", n_workers=n_workers)
    finally:
        _TNFW_FULL = None

    twopi = 2.0 * np.pi
    R_g = I_g - twopi * np.sqrt(img_GO.mu)
    R_f = I_f - twopi * np.sqrt(img_full.mu)

    def _fill(R, cl):
        R = R.copy()
        bad = ~(np.isfinite(R) & cl)
        if bad.any():
            good = np.where(~bad)[0]
            if good.size >= 2:
                R[bad] = np.interp(s_grid[bad], s_grid[good], R[good])
            else:
                R[bad] = 0.0
        return R

    R_g = _fill(R_g, cl_g)
    R_f = _fill(R_f, cl_f)
    delta_R = R_f - R_g

    # F = √μ e^{iwφ} + (w/2πi) e^{iwφ} ∫ R(s) e^{iws} ds
    s_ext = np.concatenate([[0.0], s_grid])
    pref = w_WO / (2.0 * np.pi * 1j)

    # Macro-only baseline F_GO (Psi_GO_WO has no WO subs -> R_g is the
    # pure anharmonic-macro deviation). This carries ALL the
    # seed-universal non-compact macro structure.
    s_hi_eff = float(s_grid[-1])

    # GLoW-faithful Tukey edge taper (port of GLoW freq_domain
    # `window_transition`). The seed-dependent residual ring is the
    # Filon truncation step of the non-decaying R(s) at s_hi. GLoW
    # avoids it by smoothly tapering I_reg to 0 at the τ-window edge
    # (Tukey) instead of a hard cut, with a large τ window so the
    # tapered region is far out. The GSL adaptive tracer now keeps
    # R(s) machine-accurate to large s, so this is faithful and
    # low-bias. When windowing, the parametric tail is dropped (the
    # taper, not an extrapolation, handles the edge — exactly GLoW).
    # window_transition=0.0 -> unchanged legacy behaviour.
    _use_win = window_transition > 0.0
    if _use_win:
        wt = float(np.clip(window_transition, 1e-3, 1.0))
        n_s_act = s_grid.size
        i_a = int(round((1.0 - wt) * n_s_act))
        Wtuk = np.ones(n_s_act, dtype=float)
        if i_a < n_s_act - 1:
            k = np.arange(i_a, n_s_act)
            Wtuk[i_a:] = 0.5 * (1.0 + np.cos(
                np.pi * (k - i_a) / float(n_s_act - 1 - i_a)))
        Wtuk_ext = np.concatenate([[1.0], Wtuk])

    def _ftR(R):
        """(windowed) Filon FT of R over s, + analytic tail unless
        the Tukey taper is handling the edge."""
        Rext = np.concatenate([[0.0], R]).astype(np.complex128)
        if _use_win:
            Rext = Rext * Wtuk_ext
            return filon_ft_vectorised(s_ext, Rext, w_WO)
        return filon_ft_vectorised(s_ext, Rext, w_WO) + _tail(R)

    def _tail(R):
        if not tail_correct:
            return 0.0
        fin_mask = np.isfinite(R)
        if fin_mask.sum() < 8:
            return 0.0
        gi = np.where(fin_mask)[0]
        ls = np.log(s_grid[gi])
        RR = R[gi]
        # Auto-select the outer window in which R(s) is genuinely
        # log-linear (a0 + c·log s) and fit there. The sub-induced
        # residual reaches its a0+c·log s asymptote at a DIFFERENT s
        # per seed (the clean regime starts beyond each seed's outer
        # subs), so a fixed outer-1/3 window catches a pre-asymptotic
        # slice for some seeds and a post-asymptotic one for others —
        # the demonstrated source of the seed-dependent residual ring.
        # Scan candidate window starts; pick the one whose in-window
        # linear-in-log-s fit residual (relative to the R scale) is
        # smallest, tie-broken toward the LARGER (more asymptotic)
        # window. Now robust because the GSL adaptive tracer keeps
        # R(s) machine-accurate out to large s.
        npts = gi.size
        best = None
        for frac in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
            i0 = int(npts * frac)
            if npts - i0 < 6:
                continue
            x, y = ls[i0:], RR[i0:]
            c, a0 = np.polyfit(x, y, 1)
            resid = np.sqrt(np.mean((y - (a0 + c * x)) ** 2))
            scale = np.sqrt(np.mean(y ** 2)) + 1e-30
            # prefer low relative residual; mild bonus for wider window
            score = resid / scale - 0.05 * (1.0 - frac)
            if best is None or score < best[0]:
                best = (score, float(a0), float(c), resid / scale)
        if best is None:
            n_out = max(8, R.size // 3)
            x = ls[npts - n_out:]
            y = RR[npts - n_out:]
            c, a0 = np.polyfit(x, y, 1)
            return _logtail_ft(float(a0), float(c), s_hi_eff, w_WO)
        _, a0, c, relres = best
        # If no window is even roughly log-linear, the single-log model
        # is inapplicable -> fall back to the (numerically measured)
        # constant outer value (no spurious slope extrapolation).
        if relres > 0.5:
            return _const_tail_ft(float(np.median(RR[-5:])),
                                  s_hi_eff, w_WO)
        return _logtail_ft(a0, c, s_hi_eff, w_WO)

    # Each per-lens F is self-referenced to its own image arrival time:
    # NO e^{iw phi} reference phase (see docstring; phi_GO/phi_full are
    # returned for callers that need the absolute reference).
    F_GO = np.sqrt(img_GO.mu) + pref * _ftR(R_g)

    if macro_subtract:
        # Sub modulation from the COMPACT residual delta_R only; the
        # non-compact macro is fully in F_GO and cancels in the ratio.
        # Mirrors the validated saddle macro_subtract fix.
        ft_d = filon_ft_vectorised(
            s_ext, np.concatenate([[0.0], delta_R]).astype(np.complex128),
            w_WO)
        F_full = (F_GO
                  + (np.sqrt(img_full.mu) - np.sqrt(img_GO.mu))
                  + pref * ft_d)
    else:
        F_full = np.sqrt(img_full.mu) + pref * _ftR(R_f)

    return MinFwResult(
        s_grid=s_grid, I_GO=I_g, I_full=I_f,
        closed_GO=cl_g, closed_full=cl_f,
        phi_GO=img_GO.phi, phi_full=img_full.phi,
        mu_GO=img_GO.mu, mu_full=img_full.mu,
        w_WO=w_WO, F_full=F_full, F_GO=F_GO, delta_R=delta_R,
        info=dict(
            n_wo_subs=wo.n_wo_subs, beta=wo.beta, xi0_WO=wo.xi0_WO,
            x_GO=tuple(img_GO.x), x_full=tuple(img_full.x),
        ),
    )


# ---------------------------------------------------------------------------
# Saddle path: open-arc trace, saddle-aligned difference, analytic log
# ---------------------------------------------------------------------------
