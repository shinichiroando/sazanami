"""sazanami_lib.saddle -- saddle-image wave-optics F(w).

Drop this module for a minimum-only (v1) build; sazanami_lib.core and
sazanami_lib.minimum do not import it.
"""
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


def analytic_invs_ft(C_plus: float, C_minus: float, s_hi: float,
                     w: np.ndarray) -> np.ndarray:
    """Two-sided analytic FT of a 1/|s| saddle far-field tail.

    The saddle sub-residual rho(s) = I_full - I_quad decays as a
    power law rho ~ C_pm / |s| at large |s| (derived: the sub
    monopole deflection M/r feeds the contour integral as a
    convergent 1/tau correction; rho*s then shows a weak ln s/s
    rise as the dominant sub becomes enclosed. That ln term is
    actually LEADING-order in rho*s (b*ln(range) ~ C over the outer
    window; see analytic_invs_logs_ft), yet its effect on the final
    envelope |F_full|/|F_GO| is negligible -- measured |dEnv| <~ 6e-6
    (relative <~ 2e-4) at n_s_side=100, and identically 0 at the
    production n_s_side=45 where the plateau fit is guard-zeroed --
    because tail_c0 matches the tail to rho at the window edge and
    the common macro template cancels the shared tail in the ratio.
    So the ln refinement is dropped here (tail_logs=False)). Its analytic
    transform beyond the Filon window uses the cosine/sine integral

        J(x) = int_{s_hi}^inf e^{iws}/s ds = -Ci(x) + i(pi/2 - Si(x)),
        x = w*s_hi   (w>0),

    so the two-sided tail is

        int_{|s|>s_hi} (C/|s|) e^{iws} ds = C_plus*J + C_minus*conj(J).

    C_plus, C_minus are the per-branch coefficients fitted on the
    outer (1/s-plateau) portion of the traced residual. Returns a
    complex array shaped like ``w``.
    """
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    si, ci = sici(w[nz] * s_hi)
    Jp = -ci + 1j * (np.pi / 2.0 - si)
    out[nz] = C_plus * Jp + C_minus * np.conj(Jp)
    return out


def _lns_over_s_ft(s_hi: float, w: np.ndarray) -> np.ndarray:
    """One-sided FT of the ``ln s / s`` saddle far-tail term, w>0:

        K(w, s_hi) = ∫_{s_hi}^∞ (ln s / s) e^{iws} ds.

    Unlike the pure ``1/s`` tail (``analytic_invs_ft``, a Ci/Si form),
    the ``ln s / s`` transform has no elementary closed form. With
    ``z = -i w`` it equals ``d/da [ z^{-a} Γ(a, z s_hi) ]_{a=0}`` (Γ =
    upper incomplete gamma), verified to machine precision against a
    direct oscillatory quadrature (mpmath ``quadosc``). The asymptotic
    IBP series for the equivalent ``∫_x^∞ (ln u/u) e^{iu} du`` is only
    ~1% accurate at our x = w·s_hi and diverges for large x, so this is
    evaluated with mpmath's high-precision derivative — cheap here
    (~0.1 s for a 200-point w grid, negligible vs the per-image trace).

    Returns a complex array shaped like ``w`` (0 where |w|≈0).
    """
    import mpmath as mp
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)
    sh = mp.mpf(float(s_hi))
    for i, wi in enumerate(w):
        if abs(float(wi)) <= 1e-12:
            continue
        z = -1j * mp.mpf(float(wi))
        out[i] = complex(
            mp.diff(lambda a: z ** (-a) * mp.gammainc(a, z * sh), 0))
    return out


def analytic_invs_logs_ft(C_plus: float, C_minus: float,
                          D_plus: float, D_minus: float,
                          s_hi: float, w: np.ndarray) -> np.ndarray:
    """Two-sided analytic FT of the (C + D·ln|s|)/|s| saddle far tail.

    The saddle sub-residual ρ(s) = I_full − I_quad decays as
    ``ρ ~ (C_pm + D_pm·ln|s|) / |s|`` at large |s| — the ``D·ln|s|``
    term is NOT sub-leading in ρ·|s| (verified: the fit gives
    ``D·ln(range)`` comparable to ``C`` over the outer window).
    Dropping it (the 1/|s|-only ``analytic_invs_ft``) would mismatch
    ρ at the Filon window edge, but in production that edge step is
    cancelled by the ``tail_c0`` C0 joint-step (``_joint_step_ft``),
    so the ENVELOPE is essentially unchanged: enabling this two-term
    refinement moves |F_full|/|F_GO| by only ``|dEnv| <~ 6e-6``
    (n_s_side=100). Production therefore
    keeps ``tail_logs=False`` and this form is the available option.

    The two-sided transform beyond the window |s|>s_hi is

        ∫_{|s|>s_hi} (C/|s| + D·ln|s|/|s|) e^{iws} ds
            = C_plus·J + C_minus·conj(J) + D_plus·K + D_minus·conj(K),

    with J = ∫_{s_hi}^∞ e^{iws}/s ds (Ci/Si form) and
    K = ∫_{s_hi}^∞ (ln s/s) e^{iws} ds (``_lns_over_s_ft``). For
    D_plus = D_minus = 0 this reduces EXACTLY to ``analytic_invs_ft``.
    """
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    si, ci = sici(w[nz] * s_hi)
    Jp = -ci + 1j * (np.pi / 2.0 - si)
    Kp = _lns_over_s_ft(s_hi, w)[nz]
    out[nz] = (C_plus * Jp + C_minus * np.conj(Jp)
               + D_plus * Kp + D_minus * np.conj(Kp))
    return out


def _joint_step_ft(rho: np.ndarray, s_grid: np.ndarray, af: np.ndarray,
                   C, s_hi: float, w: np.ndarray) -> np.ndarray:
    """Abel-regularised FT of the residual STEP at the +/- s_hi Filon/tail
    joint, ``delta_pm = rho(±s_hi) - C_pm/s_hi``.  Adding ``pref*this`` to
    the tail cancels the leading joint ring (conj-s = s_hi) left when the
    fitted 1/|s| tail does not match the traced rho exactly at the Filon
    window edge::

        +side: int_{ s_hi}^{ inf} delta_p e^{iws} ds = -delta_p e^{ iw s_hi}/(iw)
        -side: int_{-inf}^{-s_hi} delta_m e^{iws} ds = +delta_m e^{-iw s_hi}/(iw)

    ``C = (C_plus, C_minus)`` are the fitted 1/|s| coefficients per branch;
    ``af = |s_grid|``.  Used by ``compute_saddle_fw_wo(tail_c0=True)``."""
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)

    def _edge(sgn, Cb):
        m = np.where((np.sign(s_grid) == sgn) & np.isfinite(rho))[0]
        if m.size == 0:
            return 0.0
        j = int(m[np.argmax(af[m])])
        return float(rho[j] - Cb / af[j])

    dp = _edge(+1, C[0])
    dm = _edge(-1, C[1])
    nz = np.abs(w) > 1e-12
    iw = 1j * w[nz]
    out[nz] = -dp * np.exp(iw * s_hi) / iw + dm * np.exp(-iw * s_hi) / iw
    return out


def conj_lowpass_envelope(w: np.ndarray, env: np.ndarray,
                          s_cut: float) -> np.ndarray:
    """Remove conjugate-s >= ``s_cut`` content from an envelope ``env(w)``
    sampled on a UNIFORM w-grid, keeping the smooth envelope (conj-s ~ 0)
    and the physical sub fringe (conj-s = sub time delays < s_cut).

    Rationale: the Filon window [-s_abs_hi, s_abs_hi] of
    ``compute_saddle_fw_wo`` cannot carry resolvable PHYSICAL signal at
    conj-s >= s_abs_hi; the numerical joint ring (conj-s = s_abs_hi) and the
    R_cut patch cusp (conj-s = tau_p >= 3.3 s_abs_hi) live there.  Physical
    fringes sit at conj-s = sub delays, bounded by the perturbation patch,
    well below s_abs_hi.  Choosing ``s_cut`` in (max sub delay, s_abs_hi)
    removes ALL numerical artifacts while preserving the physics.

    REQUIREMENT: ``w`` must be UNIFORM and fine enough that the artifacts
    are NOT aliased below s_cut -- the conj-s Nyquist ``pi/dw`` must exceed
    the highest artifact conj-s (~tau_p).  A linear trend is removed before
    the spectral cut (so the finite-window edges do not leak a spurious
    low-conj-s component) and added back after.  NaNs in env stay NaN."""
    w = np.asarray(w, dtype=float)
    env = np.asarray(env, dtype=float)
    out = np.full_like(env, np.nan)
    good = np.isfinite(env) & np.isfinite(w)
    if int(good.sum()) < 8:
        return out
    x = w[good]
    dw = np.diff(x)
    if not np.allclose(dw, dw[0], rtol=1e-3):
        raise ValueError("conj_lowpass_envelope requires a uniform w-grid")
    y = env[good]
    a, b = np.polyfit(x, y, 1)
    trend = a * x + b
    spec = np.fft.rfft(y - trend)
    sconj = 2.0 * np.pi * np.fft.rfftfreq(x.size, d=float(dw[0]))
    spec[sconj >= s_cut] = 0.0
    out[good] = np.fft.irfft(spec, n=x.size) + trend
    return out


def saddle_quad_form(tau, lam_pos: float, lam_neg: float,
                     R_patch: float) -> np.ndarray:
    """Analytic patch-bounded quadratic-saddle I(τ) (ported verbatim
    from local_glow._saddle_quad_form).

    For a pure quadratic saddle inside |x|² ≤ R_patch², counting both
    hyperbola branches and both vertex halves:
      τ>0: I = 4√μ·arccosh(u_max),
        u_max² = x_patch²·lam_pos/(2τ),
        x_patch² = (lam_neg·R² + 2τ)/(lam_pos+lam_neg);
      τ<0: symmetric (lam_pos↔lam_neg, |τ|).
    ``lam_pos``, ``lam_neg`` are both positive (the abs eigenvalues of
    the saddle Hessian); √μ = 1/√(lam_pos·lam_neg). This is the
    seed-independent macro-saddle template (depends only on the saddle
    Hessian and R_patch, not on the subs).
    """
    tau = np.asarray(tau, dtype=float)
    sq_mu = 1.0 / np.sqrt(lam_pos * lam_neg)
    out = np.zeros_like(tau, dtype=float)
    denom = lam_pos + lam_neg
    pos = tau > 0
    if np.any(pos):
        tp = tau[pos]
        x_patch2 = (lam_neg * R_patch * R_patch + 2.0 * tp) / denom
        u_max = np.sqrt(x_patch2 * lam_pos / (2.0 * tp))
        valid = u_max > 1.0
        op = np.zeros_like(tp)
        op[valid] = 4.0 * sq_mu * np.arccosh(u_max[valid])
        out[pos] = op
    neg = tau < 0
    if np.any(neg):
        tn = -tau[neg]
        x_patch2 = (lam_pos * R_patch * R_patch + 2.0 * tn) / denom
        u_max = np.sqrt(x_patch2 * lam_neg / (2.0 * tn))
        valid = u_max > 1.0
        on = np.zeros_like(tn)
        on[valid] = 4.0 * sq_mu * np.arccosh(u_max[valid])
        out[neg] = on
    return out


def quad_macro_ft(lam_pos: float, lam_neg: float, R_patch: float,
                  w: np.ndarray, *, n_bulk: int = 20000,
                  n_bdy: int = 4000,
                  apod_cusp_frac: float | None = None) -> np.ndarray:
    """(w/2πi) ∫ I_quad(τ) e^{iwτ} dτ for the patch-bounded quadratic
    saddle, on a dense geomspace τ grid (mirrors
    local_glow._saddle_quad_FT). Accurate at all w (→ -i√μ at high w);
    the dense dedicated grid resolves the log singularity and the
    √-cusp at ±τ_p that a coarse Filon grid would mis-transform — the
    source of the seed-universal artifact.

    ``apod_cusp_frac`` (e.g. 0.7): if set, smoothly apodise (raised
    cosine -> 0) the template over |τ| ∈ [frac·τ_p, τ_p] on EACH branch,
    removing the sqrt-cusp at ±τ_p AT THE SOURCE (in the τ domain). This
    deletes the cusp's high-conjugate-s content (conj-s = τ_p) so it
    cannot alias into the physical fringe band on a coarse w-grid. Meant
    for use WITH ``macro_common_template`` in compute_saddle_fw_wo: there
    Fq is common, the apodised region cancels in |F_full|/|F_GO| to
    leading order (envelope/GLoW agreement preserved -- verified
    real-seed reld unchanged) while the residual cusp beat is removed.
    The cusp lives at |τ| = τ_p ≫ s_abs_hi (well beyond any light-sub
    delay), so apodising it does not touch the physical fringes.
    """
    tau_p_pos = 0.5 * R_patch * R_patch * lam_pos
    tau_p_neg = 0.5 * R_patch * R_patch * lam_neg
    eps = 1e-10
    geo_pos = np.geomspace(eps, tau_p_pos, n_bulk)
    geo_neg = -np.geomspace(eps, tau_p_neg, n_bulk)[::-1]
    bdy_pos = tau_p_pos - np.geomspace(eps, tau_p_pos * 0.99, n_bdy)[::-1]
    bdy_neg = -(tau_p_neg
                - np.geomspace(eps, tau_p_neg * 0.99, n_bdy)[::-1])[::-1]
    tau = np.unique(np.concatenate(
        [geo_neg, bdy_neg, np.array([0.0]), geo_pos, bdy_pos]))
    Iq = saddle_quad_form(tau, lam_pos, lam_neg, R_patch)
    if apod_cusp_frac is not None:
        frac = float(apod_cusp_frac)
        win = np.ones_like(tau)
        for tp, sgn in ((tau_p_pos, +1.0), (tau_p_neg, -1.0)):
            a = tau * sgn
            band = (a > frac * tp) & (a <= tp)
            win[band] = 0.5 * (1.0 + np.cos(
                np.pi * (a[band] - frac * tp) / ((1.0 - frac) * tp)))
            win[a > tp] = 0.0
        Iq = Iq * win
    integ = filon_ft_vectorised(tau, Iq.astype(np.complex128), w)
    return (w / (2.0 * np.pi * 1j)) * integ


# ---------------------------------------------------------------------------
# Minimum path (first sanity gate)
# ---------------------------------------------------------------------------


@dataclass
class SaddleFwResult:
    s_grid: np.ndarray       # signed offsets s = tau - phi_sad (ascending)
    I_GO: np.ndarray
    I_full: np.ndarray
    ok_GO: np.ndarray
    ok_full: np.ndarray
    phi_GO: float
    phi_full: float
    mu_GO: float
    mu_full: float
    log_coeff: float
    w_WO: np.ndarray
    F_sad_full: np.ndarray
    F_GO_sad: np.ndarray
    delta_I: np.ndarray
    info: dict


def _saddle_eig(A: np.ndarray):
    """Return (lam_pos, e_pos, lam_neg, e_neg) of the 2×2 symmetric A."""
    w, V = np.linalg.eigh(A)
    i_pos = int(np.argmax(w))
    i_neg = int(np.argmin(w))
    return (float(w[i_pos]), V[:, i_pos],
            float(w[i_neg]), V[:, i_neg])


def _trace_saddle_one_s(psi_s, y_code, s, x_sad, A,
                        sub_centers, sub_rs, R_cut, opts):
    """I(s) = sum over the two open saddle branches of ∫ ds_arc/|∇φ|.

    The saddle iso-Fermat set is two open hyperbola branches inside the
    patch (the rescaled macro min/max that would close them sit at
    |x_W| ~ 1/beta, far beyond ``R_cut``). Each branch is traced from
    its waist in both arc directions out to ``R_cut``. The absolute
    value is ``R_cut``-dependent, but the GO/full *difference* is not:
    beyond the sub cloud both integrands coincide pointwise and the
    extra tail cancels (the physical ΔI→0 cutoff; no R_patch/Tukey).
    """
    from sazanami_lib.contour_tracer import project_to_level_set

    lam_pos, e_pos, lam_neg, e_neg = _saddle_eig(A)
    if s > 0.0:
        r = np.sqrt(2.0 * s / lam_pos)
        waist = e_pos
    else:
        r = np.sqrt(2.0 * (-s) / (-lam_neg))
        waist = e_neg

    ptol = 1e-7 * max(1.0, abs(s))
    # The open saddle branch is traced only out to R_cut (just past the
    # sub cloud); the smooth quadratic tail beyond is identical for GO
    # and full and cancels in ΔĨ. The contour_tracer ``curv_factor /
    # |∇φ|`` term shrinks ds where |∇φ| is LARGE (the smooth far field)
    # — backwards for this long open arc, it makes the trace crawl and
    # never reach R_cut. Disable it (curv_factor huge); resolution near
    # subs is still handled by the sub-proximity term. ds is tied to
    # R_cut so escape happens in ~R_cut/ds_max steps regardless of s.
    # /400 verified to give ΔĨ identical to /4000 (smooth far field);
    # the cost is the sub-region refinement, not far-field resolution.
    ds_max = float(np.clip(R_cut / 400.0, 1e-3, opts.ds_max))
    o = dataclasses.replace(
        opts,
        R_outer=R_cut,
        ds_max=ds_max,
        ds_min=R_cut / 4.0e4,
        curv_factor=1.0e12,
        project_tol=ptol,
        project_max_iter=200,
        max_steps=25_000,
    )

    I_tot = 0.0
    n_ok = 0
    for sgn in (+1.0, -1.0):
        x0 = np.asarray(x_sad, dtype=float) + sgn * r * waist
        x_proj, ok = project_to_level_set(
            psi_s, y_code, s, x0, max_iter=300, tol=ptol)
        if not ok:
            continue
        branch_ok = False
        for d in (+1, -1):
            res = trace_closed_contour(
                psi_s, y_code, s, x_proj,
                sub_centers=sub_centers, sub_rs=sub_rs,
                opts=o, initial_direction=d)
            # An open branch must reach R_cut (escaped) for the arc to
            # be complete; a max_steps truncation is a partial garbage
            # integral and is rejected.
            if (res.escaped or res.closed) and np.isfinite(res.I_tau):
                I_tot += res.I_tau
                branch_ok = True
        if branch_ok:
            n_ok += 1
    return (I_tot, n_ok == 2)


def _sad_trace_single(Psi, y_code, img, s, sub_centers, sub_rs,
                      R_cut, opts):
    """One saddle offset ``s``: C fast path or pure-Python fallback."""
    if USE_C:
        lp, ep, ln, en = _saddle_eig(img.A)
        # tNFW full-lens override: only for the FULL trace (subs
        # present); the GO trace passes sub_centers=None and keeps
        # the macro Psi. radtab installed for this call, cleared
        # after (the global is process-local; single call here).
        if (_TNFW_FULL is not None and sub_centers is not None):
            t_arr, t_n, t_rad = _TNFW_FULL
            _set_radtab(t_rad)
            try:
                out = _sad_c((t_arr, t_n), y_code, img.phi,
                             float(s), img.x, lp, ln, ep, en,
                             sub_centers, sub_rs, R_cut, opts,
                             ds_div=SAD_ACC["ds_div"],
                             ptol_fac=SAD_ACC["ptol_fac"],
                             proj_iter=SAD_ACC["proj_iter"])
            finally:
                _set_radtab(None)
            return out
        return _sad_c(_lens_to_comps(Psi), y_code, img.phi, float(s),
                      img.x, lp, ln, ep, en,
                      sub_centers, sub_rs, R_cut, opts,
                      ds_div=SAD_ACC["ds_div"],
                      ptol_fac=SAD_ACC["ptol_fac"],
                      proj_iter=SAD_ACC["proj_iter"])
    psi_s = _ShiftedPsi(Psi, img.phi)
    return _trace_saddle_one_s(
        psi_s, y_code, float(s), img.x, img.A,
        sub_centers, sub_rs, R_cut, opts)


def _trace_saddle_I_over_s(Psi, y_code, img, s_grid,
                           sub_centers, sub_rs, R_cut, opts, *,
                           verbose=False, tag="", n_workers=1):
    if n_workers > 1:
        return _parallel_trace(
            "sad", Psi, y_code, img, s_grid, sub_centers, sub_rs, opts,
            n_workers=n_workers, R_cut=R_cut, verbose=verbose, tag=tag)
    import time as _time
    I = np.full(s_grid.size, np.nan)
    ok = np.zeros(s_grid.size, dtype=bool)
    for i, s in enumerate(s_grid):
        s = float(s)
        t0 = _time.time()
        val, good = _sad_trace_single(
            Psi, y_code, img, s, sub_centers, sub_rs, R_cut, opts)
        I[i] = val
        ok[i] = good
        if verbose:
            print(f"  [{tag}] s={s:+.3e} ({i+1}/{s_grid.size}) "
                  f"ok={good} I={val:.5e} {_time.time()-t0:.1f}s",
                  flush=True)
    return I, ok


def _bad_fill_impact(s_grid, I_g, Iq_g, ok_g, I_f, Iq_f, ok_f,
                     phi_g, phi_f, pref, w_WO, F_GO, F_full):
    """Bound the F(w) impact of the linearly-interpolated ok=False points.

    F is linear in rho = I - Iq; the analytic Fq and the outer-fit tail
    do not depend on the inner bad-point fill, so the only sensitivity is
    via Filon[rho]. Re-fill the bad points a second defensible way
    (monotone PCHIP through the good points) and return the relative
    Filon-channel change in F per image, plus a few summary numbers.
    Cheap (two extra Filon transforms) and changes nothing in the result.
    """
    from sazanami_lib.solver import filon_ft_vectorised as _filon

    def _refill(I_arr, Iq_arr, ok):
        rho = I_arr - Iq_arr
        bad = ~(np.isfinite(rho) & ok)
        n_bad = int(bad.sum())
        rho_lin = rho.copy()
        rho_pch = rho.copy()
        if n_bad and (~bad).sum() >= 2:
            gi = np.where(~bad)[0]
            xg = s_grid[gi]
            yg = rho[gi]
            xb = s_grid[bad]
            rho_lin[bad] = np.interp(xb, xg, yg)
            try:
                from scipy.interpolate import PchipInterpolator
                # PCHIP needs strictly increasing x; s_grid is ascending
                order = np.argsort(xg)
                rho_pch[bad] = PchipInterpolator(
                    xg[order], yg[order], extrapolate=True)(xb)
            except Exception:
                rho_pch[bad] = rho_lin[bad]
        elif n_bad:
            rho_lin[bad] = 0.0
            rho_pch[bad] = 0.0
        return rho_lin, rho_pch, n_bad, bad

    rg_lin, rg_pch, nbad_g, bad_g_mask = _refill(I_g, Iq_g, ok_g)
    rf_lin, rf_pch, nbad_f, bad_f_mask = _refill(I_f, Iq_f, ok_f)

    def _relF(rho_lin, rho_pch, phi, Fimg):
        dF = np.exp(1j * w_WO * phi) * pref * _filon(
            s_grid, (rho_pch - rho_lin).astype(np.complex128), w_WO)
        denom = np.maximum(np.abs(Fimg), 1e-30)
        rel = np.abs(dF) / denom
        return float(np.nanmax(rel)), float(np.nanmedian(rel))

    g_max, g_med = _relF(rg_lin, rg_pch, phi_g, F_GO)
    f_max, f_med = _relF(rf_lin, rf_pch, phi_f, F_full)
    # envelope |F_full|/|F_GO| relative impact (the production observable):
    # d(env)/env <= dF_full/F_full + dF_GO/F_GO (triangle bound)
    env_max = g_max + f_max
    bad_smax = 0.0
    af = np.abs(s_grid)
    if bad_g_mask.any():
        bad_smax = max(bad_smax, float(af[bad_g_mask].max()))
    if bad_f_mask.any():
        bad_smax = max(bad_smax, float(af[bad_f_mask].max()))
    return dict(
        n_bad_GO=nbad_g, n_bad_full=nbad_f,
        relF_GO_max=g_max, relF_GO_med=g_med,
        relF_full_max=f_max, relF_full_med=f_med,
        env_rel_max=env_max, bad_s_absmax=bad_smax)


def _filon_rho_interp(s_grid, rho, w, n_fine):
    """Filon FT ∫rho(s) e^{iws} ds with ``rho`` first monotone-cubic (PCHIP)
    interpolated, per branch, onto a fine geomspace s-grid of ``n_fine`` points
    per side.

    The traced ``rho`` is smooth and well-resolved by the (coarse) production
    s-grid (n_s_side=45), but the Filon FT itself under-resolves the
    oscillation e^{iws} between the sparse LARGE-s nodes at high w
    (w·Δs ≫ π) -> a grid-tied, realization-COMMON saddle fringe that grows
    toward high w. Refining only the FT grid (not the trace) removes it at
    negligible cost and is re-derivable from a saved coarse I(s). n_fine=None
    reproduces the plain coarse-grid Filon exactly.
    """
    if n_fine is None:
        return filon_ft_vectorised(s_grid, rho.astype(np.complex128), w)
    from scipy.interpolate import PchipInterpolator
    fin = np.isfinite(rho) & np.isfinite(s_grid)
    af = np.abs(s_grid[fin])
    a = np.geomspace(float(af.min()), float(af.max()), int(n_fine))
    sgf = np.concatenate([-a[::-1], a])
    rf = np.zeros_like(sgf)
    for sgn in (-1.0, 1.0):
        src = (np.sign(s_grid) == sgn) & fin
        dst = np.sign(sgf) == sgn
        if int(src.sum()) >= 2:
            rf[dst] = PchipInterpolator(
                s_grid[src], rho[src], extrapolate=True)(sgf[dst])
    return filon_ft_vectorised(sgf, rf.astype(np.complex128), w)


def compute_saddle_fw_wo(wo, w_WO: np.ndarray, *,
                         s_abs_lo: float = 1e-3,
                         s_abs_hi: float | None = None,
                         n_s_side: int = 45, verbose: bool = False,
                         n_workers: int = 1,
                         R_cut: float | None = None,
                         macro_subtract: bool = True,
                         macro_common_template: bool = False,
                         macro_cusp_apod: float | None = None,
                         analytic_Fq: bool = True,
                         tnfw_n: float | None = None,
                         tail_model: bool = False,
                         tail_c0: bool = False,
                         tail_logs: bool = False,
                         tail_theory: bool = False,
                         tail_Mt: float | None = None,
                         tail_ds_div: float = 20000.0,
                         filon_interp_n: int | None = None,
                         bad_rho_zero: bool = False,
                         bad_rho_zero_smax: float | None = None,
                         bad_impact_tol: float = 1.0e-2,
                         opts: TracerOptions | None = None) -> SaddleFwResult:
    """Corrected-recipe per-image saddle F(w) in the WO frame.

    F_sad(w) = -i√μ_f e^{iwφ_f}
               + (w/2πi) e^{iwφ_f} [ FilonFT_s(J) + analytic_log_ft ]

    where, with each lens traced about its OWN saddle and aligned in
    s = τ - φ_sad,
        ΔĨ(s) = I_full(φ_f+s) - I_GO(φ_g+s),
        J(s)  = ΔĨ(s) - c·log|s|,   c = -(√μ_f - √μ_g),
    so J is smooth and compactly supported (→0 outside the sub cloud).
    The envelope is |F_sad_full| / |F_GO_sad| with the point GO
    baseline F_GO_sad = -i√μ_g e^{iwφ_g}.

    ``s_abs_hi=None`` (the default) derives the Filon window from
    the band as ``1/min|w_WO|`` (band-relevant |s| ≲ 1/w_min).
    This is REQUIRED, not a tuning knob: a larger window pulls the
    s<0 small-eigenvalue branch's non-compact pre-asymptotic tail
    into the FT (the line-64 envelope blow-up). Pass an explicit
    ``s_abs_hi`` for diagnostics only.
    """
    if wo.image_type != "saddle":
        raise ValueError("compute_saddle_fw_wo expects image_type='saddle'")
    if opts is None:
        opts = TracerOptions(ds_max=5e-2, R_outer=1e9,
                             max_steps=80_000, safety=0.2,
                             curv_factor=0.15)

    img_GO = refine_wo_image(wo.Psi_GO_WO, wo.y_W, (0.0, 0.0), "saddle")
    img_full = refine_wo_image(wo.Psi_full_WO, wo.y_W, img_GO.x, "saddle")

    if R_cut is None:
        if wo.n_wo_subs:
            rmax = float(np.max(np.linalg.norm(wo.sub_centers_WO, axis=1)))
            R_cut = 1.25 * rmax + 3.0 * float(np.max(wo.sub_rs_WO))
        else:
            R_cut = 40.0
        R_cut = max(R_cut, 30.0)

    # Band-derived s_abs_hi. The Filon window MUST stop at the
    # band-relevant level |s| ≲ 1/w_min: beyond it the s<0
    # (small-eigenvalue) open arc is pre-asymptotic and its
    # R_cut-truncated tail is non-compact / R_cut-unstable
    # garbage; Filoning over it is the line-64 regression
    # (seed2 s_hi-sweep: rms(env-1) 0.020 at s_hi≈1/w_min=100
    # vs 0.94–1.67 at s_hi=150–300). The s_hi-converged clean
    # value sits at s_hi≈1/w_min. Validated independently by the
    # saddle tNFW area-method arbiter (ours_GSL==true I ~1e-3 in
    # this band). The hardcoded 300 default is KNOWN-WRONG for
    # the LISA band — do NOT restore it; pass an explicit
    # s_abs_hi only for diagnostics.
    if s_abs_hi is None:
        if tail_model:
            # tail_model handles the 1/|s| far field analytically
            # (analytic_invs_ft), so the Filon window is extended to
            # the 1/s-plateau (|s| >~ few x 10^3, well past the light
            # subs) where C_pm can be fit, NOT cut at 1/w_min. The
            # old line-64 blow-up was hard truncation of the non-
            # compact tail; here that tail is added analytically.
            s_abs_hi = 6000.0
        else:
            w_min = float(np.min(np.abs(np.asarray(w_WO, dtype=float))))
            s_abs_hi = max(1.0 / w_min, 10.0) if w_min > 0.0 else 100.0
    s_abs = np.geomspace(s_abs_lo, s_abs_hi, n_s_side)
    s_grid = np.concatenate([-s_abs[::-1], s_abs])

    # tail_model traces to large |s| where the base SAD_ACC ds_div=400
    # silently drops half-arcs (h0 clipped to 0.1; the dropout reports
    # ok=True). The dropout-safe control is the STEP h0 = R_cut/ds_div,
    # NOT ds_div itself: a fixed ds_div gives coarser h0 for larger
    # R_cut and leaves dropouts (multi-seed rms blow-up). So set ds_div
    # = R_cut / h0_target with h0_target=0.01 (well below the ~0.02
    # dropout-safe ceiling found on seed 2), floored at tail_ds_div.
    # Restored in the finally below.
    _sad_acc_save = dict(SAD_ACC)
    if tail_model:
        # Keep the (small-eigenvalue) -side Filon window well inside
        # the patch: the -side level reaches R_cut at |s| =
        # |lam_-| R_cut^2 / 2, and its boundary cusp leaks inward.
        # Require s_abs_hi <= 0.3 * that, i.e. bump R_cut up to
        # sqrt(2 s_abs_hi / (0.3 |lam_-|)) if the sub-extent default
        # is smaller. (The +side limit lam_+ R_cut^2/2 is far larger
        # and never binds.) Verified to remove the residual ~1%
        # R_cut-dependence of the envelope (seed 2: env converges for
        # R_cut >= ~600 once the cusp is pushed out).
        _ln_abs = abs(_saddle_eig(img_full.A)[2])
        _Rc_need = np.sqrt(2.0 * s_abs_hi / (0.3 * _ln_abs))
        R_cut = float(max(R_cut, _Rc_need))
        _h0_target = 0.01
        SAD_ACC["ds_div"] = max(float(tail_ds_div), R_cut / _h0_target)
        SAD_ACC["ptol_fac"] = min(SAD_ACC["ptol_fac"], 1.0e-10)
        SAD_ACC["proj_iter"] = max(SAD_ACC["proj_iter"], 2000)
        # NOTE: n_workers is NO LONGER forced to 1 here. The tightened SAD_ACC
        # above is now snapshotted into the spawned workers by _pool_init (see
        # _parallel_trace initargs), so the parallel trace uses the SAME
        # accuracy as the serial path. Validated parallel==serial F(w).

    # Physical tNFW full lens (general n; n=inf abrupt). Builds
    # the gate-validated type-4 comps from the BMO pairs and
    # routes the FULL saddle trace through them (clean analytic
    # far field psi->M_t ln r). n_workers forced to 1 (the
    # module-global override does not cross spawned workers).
    global _TNFW_FULL
    _sum_Mt = float("nan")
    if tnfw_n is not None:
        n_workers = 1
        _cb = _lens_to_comps(wo.Psi_full_WO)
        _TNFW_FULL = _build_tnfw(_cb, n=tnfw_n)
        from sazanami_lib.wo_trace_c.wo_trace_c import (
            _pair_nfw as _pn)
        from sazanami_lib import tnfw as _TN
        _sum_Mt = float(np.sum([
            _TN.tnfw_psi_alpha(p["psi0p"], p["rsp"], p["rt"],
                               tnfw_n, np.array([8.0 * p["rt"]]))[2]
            for p in _pn(_cb)[0]]))
    try:
        I_g, ok_g = _trace_saddle_I_over_s(
            wo.Psi_GO_WO, wo.y_W, img_GO, s_grid,
            None, None, R_cut, opts, verbose=verbose, tag="GO",
            n_workers=n_workers)
        I_f, ok_f = _trace_saddle_I_over_s(
            wo.Psi_full_WO, wo.y_W, img_full, s_grid,
            wo.sub_centers_WO, wo.sub_rs_WO, R_cut, opts,
            verbose=verbose, tag="full", n_workers=n_workers)
    finally:
        _TNFW_FULL = None
        SAD_ACC.clear()
        SAD_ACC.update(_sad_acc_save)

    c = -(np.sqrt(img_full.mu) - np.sqrt(img_GO.mu))
    delta_I = I_f - I_g
    if tnfw_n is not None:
        # tNFW far field is a CLEAN single log (unlike the
        # 2-NFW-diff ln^2-ln^2). Use the removable single-log
        # coefficient fitted on the outer per-branch tail (the
        # well-defined c that compactifies J; reported via
        # log_coeff). Falls back to the mu-difference if the fit
        # is ill-posed.
        try:
            _a = np.abs(s_grid)
            _ok = ok_g & ok_f & np.isfinite(delta_I)
            cs = []
            for _bsel in (s_grid > 0, s_grid < 0):
                _m = _ok & _bsel & (_a > 0.4 * s_abs_hi)
                if _m.sum() >= 5:
                    cs.append(np.polyfit(np.log(_a[_m]),
                                         delta_I[_m], 1)[0])
            if cs:
                c = float(np.mean(cs))
        except Exception:
            pass
    pref = w_WO / (2.0 * np.pi * 1j)

    def _fill(arr, ok):
        bad = ~(np.isfinite(arr) & ok)
        if bad.any():
            good = np.where(~bad)[0]
            arr = arr.copy()
            if good.size >= 2:
                arr[bad] = np.interp(s_grid[bad], s_grid[good], arr[good])
            else:
                arr[bad] = 0.0
        return arr

    bad_impact = None
    if macro_subtract:
        # Matched analytic macro-saddle template subtracted PER LENS
        # about its own saddle, so the Filon residual is the genuine
        # sub-only deviation (the universal macro/log/√-cusp structure
        # — the seed-universal artifact — is transformed analytically
        # on a dense grid instead of by coarse Filon). Restores the
        # ∫R_g-equivalent the difference-only recipe dropped.
        lp_g, _, ln_g, _ = _saddle_eig(img_GO.A)
        lp_f, _, ln_f, _ = _saddle_eig(img_full.A)
        if macro_common_template:
            # Use the GO macro template for BOTH images so Fq is COMMON and
            # the unphysical R_cut patch-cusp (conj-s = tau_p = 1/2 R_cut^2
            # |lam_-|) cancels EXACTLY in |F_sad_full|/|F_GO_sad|. The
            # genuine sub signal is then carried entirely by
            # Filon[rho_f - rho_g] = Filon[I_full - I_GO]. The per-image
            # split (lp_f != lp_g) otherwise leaks the sub's deflection of
            # the image Hessian into the noisy per-image Fq channel, which
            # (a) buries weak physical fringes and (b) leaves a non-
            # cancelling cusp ring in the envelope. Validated: real-seed
            # GLoW Fw_FFT_C agreement preserved/improved; toy single-sub
            # physical fringe at conj-s=s_k recovered ~50-2e9x.
            lp_f, ln_f = lp_g, ln_g
        Iq_g = saddle_quad_form(s_grid, lp_g, -ln_g, R_cut)
        Iq_f = saddle_quad_form(s_grid, lp_f, -ln_f, R_cut)
        if bad_rho_zero:
            # Strategy-1 for the residual ok=False points: instead of
            # interpolating I (the legacy _fill), pin rho := 0 there, i.e.
            # set I := the analytic quadratic-saddle value Iq. This is
            # RIGOROUS where the failing point sits inside the near-saddle
            # region (|s| small, waist radius << the sub cloud extent):
            # there I_traced == Iq up to the (vanishing) sub deviation, so
            # rho = I - Iq -> 0 exactly. The escape-required tracer fails
            # precisely at those small-|s|, strongly-asymmetric-saddle
            # points (verified: all 11 seed-1 failures at |s|<=2.3, waist
            # r<=6.6 << sub r~222). A guard (bad_rho_zero_smax) restricts
            # the zeroing to |s| <= smax so any (unexpected) failure in the
            # sub region still interpolates and is flagged, never silently
            # zeroed where rho is genuinely non-zero.
            af_bz = np.abs(s_grid)
            smax = (float(bad_rho_zero_smax)
                    if bad_rho_zero_smax is not None else np.inf)

            def _fill_zero(I_arr, Iq_arr, ok):
                bad = ~(np.isfinite(I_arr) & ok)
                rho = I_arr - Iq_arr
                near = bad & (af_bz <= smax)
                far = bad & (af_bz > smax)
                rho = rho.copy()
                rho[near] = 0.0
                if far.any():
                    # outside the rigorous near-saddle zone: keep the
                    # legacy interpolation of rho and warn (should not
                    # happen for the known failure mode).
                    good = np.where(~bad)[0]
                    if good.size >= 2:
                        rho[far] = np.interp(s_grid[far], s_grid[good],
                                             (I_arr - Iq_arr)[good])
                    else:
                        rho[far] = 0.0
                    if verbose:
                        print(f"  [bad_rho_zero] WARNING {int(far.sum())} "
                              f"ok=False point(s) at |s|>{smax:g} "
                              f"interpolated (rho may be non-zero there)",
                              flush=True)
                return rho

            rho_g = _fill_zero(I_g, Iq_g, ok_g)
            rho_f = _fill_zero(I_f, Iq_f, ok_f)
        else:
            rho_g = _fill(I_g - Iq_g, ok_g)
            rho_f = _fill(I_f - Iq_f, ok_f)
        if analytic_Fq:
            # Analytic GO macro template: with the macro linearised into the
            # pure-quadratic Psi_Ext, the saddle has F_q = -i sqrt(mu) EXACTLY at
            # all w (the Fresnel integral of a quadratic phase is exact), so we
            # use the closed form rather than the dense Filon transform of the
            # patch-bounded I_quad (quad_macro_ft). This is exact and cheaper, and
            # it removes the unphysical patch-edge sqrt-cusp fringe (the
            # macro_cusp_apod apodisation is then unnecessary) and the small
            # finite-w patch artifact. The singularity subtraction is unaffected:
            # rho = I - I_quad is still smooth at s=0 (the -2 sqrt(mu) log
            # cancels), so its coarse Filon stays accurate, and
            # F -> -i sqrt(mu_full) e^{iw phi} at high w is recovered via rho.
            Fq_g = (-1j * np.sqrt(img_GO.mu)
                    * np.ones_like(w_WO, dtype=np.complex128))
            Fq_f = (Fq_g if macro_common_template
                    else -1j * np.sqrt(img_full.mu)
                    * np.ones_like(w_WO, dtype=np.complex128))
        else:
            Fq_g = quad_macro_ft(lp_g, -ln_g, R_cut, w_WO,
                                 apod_cusp_frac=macro_cusp_apod)
            Fq_f = Fq_g if macro_common_template else quad_macro_ft(
                lp_f, -ln_f, R_cut, w_WO, apod_cusp_frac=macro_cusp_apod)
        tail_g = np.zeros_like(w_WO, dtype=np.complex128)
        tail_f = np.zeros_like(w_WO, dtype=np.complex128)
        if tail_model:
            # Fit the 1/|s| coefficient C_pm on the outer (plateau)
            # part of each branch [tail_fit_lo, s_abs_hi] and add the
            # analytic Ci/Si tail beyond s_abs_hi. Makes the result
            # truncation/R_cut-independent without tracing past the
            # dominant sub (validated: incl-sub0 brute vs this tail
            # agree to ~4e-4 sqrt(mu)).
            tail_fit_lo = 0.3 * s_abs_hi
            af = np.abs(s_grid)

            def _fit_C(rho, sgn):
                m = ((np.sign(s_grid) == sgn) & (af > tail_fit_lo)
                     & (af < s_abs_hi) & np.isfinite(rho))
                if int(m.sum()) < 4:
                    return 0.0
                a = af[m]
                return float(np.sum(rho[m] / a) / np.sum(1.0 / a ** 2))

            def _fit_CD(rho, sgn):
                # Two-term outer fit: rho*|s| ~ C + D*ln|s|. The D*ln|s|
                # term is leading-order for the saddle (verified: D*ln
                # (range) ~ C), so the pure-1/|s| fit (_fit_C) mismatches
                # rho at the window edge -> |F| fringe. Returns (C, D).
                m = ((np.sign(s_grid) == sgn) & (af > tail_fit_lo)
                     & (af < s_abs_hi) & np.isfinite(rho))
                if int(m.sum()) < 4:
                    return 0.0, 0.0
                a = af[m]
                D, C = np.polyfit(np.log(a), rho[m] * a, 1)
                return float(C), float(D)

            # C_eff carries the per-branch tail VALUE coefficient used by
            # the C0 joint-step: for the pure 1/|s| tail it is C; for the
            # (C+D ln|s|)/|s| tail the matched edge value is
            # C + D ln(s_hi), folded in so the joint residual
            # rho(s_hi) - C_eff/s_hi is the true step.
            if tail_theory:
                # Parameter-FREE tail: a,b are fixed by the enclosed monopole,
                # NO fit. Per branch, b = sqrt(mu_f) M_enc and a = b (ln2 +
                # gamma), gamma = ln[(1/lp + 1/|ln|)/4]. M_enc is the
                # dimensionless mass of the subhalos WITHIN the tracing window
                # -- a sub at quadratic Fermat level s_i = (lp x1^2 - |ln| x2^2)
                # /2 is enclosed when |s_i| < s_abs_hi; the massive subs at
                # large delay sit far beyond the window (their band fringes are
                # unresolvably fine) and are excluded, so the TOTAL mass would
                # over-count. The GO image carries no subs so its tail is zero.
                # tail_Mt overrides the auto value: a 2-tuple (M+, M-) per
                # branch, or a scalar total split symmetrically. Matches the
                # fitted tail to ~1e-4.
                _lp_t, _, _ln_t, _ = _saddle_eig(img_full.A)
                _gam = np.log((1.0 / _lp_t + 1.0 / abs(_ln_t)) / 4.0)
                _sqmu = np.sqrt(img_full.mu)
                if tail_Mt is not None:
                    _Mp, _Mm = (tuple(tail_Mt)
                                if isinstance(tail_Mt, (tuple, list))
                                else (0.5 * float(tail_Mt), 0.5 * float(tail_Mt)))
                else:
                    _mt = getattr(wo, "sub_Mt_WO", None)
                    _ctr = np.asarray(wo.sub_centers_WO, dtype=float)
                    if _mt is not None and np.size(_mt) == _ctr.shape[0] \
                            and _ctr.shape[0] > 0:
                        _mt = np.asarray(_mt, dtype=float)
                        _si = (0.5 * _lp_t * _ctr[:, 0] ** 2
                               - 0.5 * abs(_ln_t) * _ctr[:, 1] ** 2)
                        _enc = np.abs(_si) < s_abs_hi
                        _Mp = float(_mt[_enc & (_si > 0.0)].sum())
                        _Mm = float(_mt[_enc & (_si < 0.0)].sum())
                    else:
                        _Mp = _Mm = 0.0
                _bp, _bm = _sqmu * _Mp, _sqmu * _Mm
                _ap, _am = _bp * (np.log(2.0) + _gam), _bm * (np.log(2.0) + _gam)
                _lsh = np.log(s_abs_hi)
                C_g = (0.0, 0.0)
                C_f = (_ap + _bp * _lsh, _am + _bm * _lsh)
                tail_f = analytic_invs_logs_ft(
                    _ap, _am, _bp, _bm, s_abs_hi, w_WO)
            elif tail_logs:
                Cg_p, Dg_p = _fit_CD(rho_g, +1)
                Cg_m, Dg_m = _fit_CD(rho_g, -1)
                Cf_p, Df_p = _fit_CD(rho_f, +1)
                Cf_m, Df_m = _fit_CD(rho_f, -1)
                lsh = np.log(s_abs_hi)
                C_g = (Cg_p + Dg_p * lsh, Cg_m + Dg_m * lsh)
                C_f = (Cf_p + Df_p * lsh, Cf_m + Df_m * lsh)
                tail_g = analytic_invs_logs_ft(
                    Cg_p, Cg_m, Dg_p, Dg_m, s_abs_hi, w_WO)
                tail_f = analytic_invs_logs_ft(
                    Cf_p, Cf_m, Df_p, Df_m, s_abs_hi, w_WO)
            else:
                C_g = (_fit_C(rho_g, +1), _fit_C(rho_g, -1))
                C_f = (_fit_C(rho_f, +1), _fit_C(rho_f, -1))
                tail_g = analytic_invs_ft(C_g[0], C_g[1], s_abs_hi, w_WO)
                tail_f = analytic_invs_ft(C_f[0], C_f[1], s_abs_hi, w_WO)
            if tail_c0:
                # C0 continuity at the Filon/tail joint: the fitted tail
                # does not match the traced rho exactly at |s|=s_abs_hi,
                # leaving a leading boundary ring (rho(s_hi)-C_eff/s_hi)
                # e^{iw s_hi}/(iw) at conj-s=s_abs_hi. Cancel it with the
                # Abel-regularised FT of that residual step (the minimum's
                # proven C0 fix, ported to the saddle two-sided tail).
                # C_eff already includes the D*ln(s_hi) term when tail_logs.
                tail_g = tail_g + _joint_step_ft(
                    rho_g, s_grid, af, C_g, s_abs_hi, w_WO)
                tail_f = tail_f + _joint_step_ft(
                    rho_f, s_grid, af, C_f, s_abs_hi, w_WO)
        F_GO_sad = np.exp(1j * w_WO * img_GO.phi) * (
            Fq_g + pref * (_filon_rho_interp(
                s_grid, rho_g, w_WO, filon_interp_n) + tail_g))
        F_sad_full = np.exp(1j * w_WO * img_full.phi) * (
            Fq_f + pref * (_filon_rho_interp(
                s_grid, rho_f, w_WO, filon_interp_n) + tail_f))
        delta_I = rho_f - rho_g

        # --- ok=False impact estimate (diagnostic; does NOT change F) ---
        # The ok=False points are linearly interpolated in rho (the _fill
        # above). F is LINEAR in rho with F = e^{iwφ}(Fq + pref(Filon[rho]
        # + tail)); Fq is analytic and `tail` is fit on the OUTER good
        # points only, so both are independent of how the (inner) bad
        # points are filled. Hence the ONLY F-sensitivity to the bad-point
        # fill is via Filon[rho]. We bound it by re-filling the bad points
        # a second, equally-defensible way (monotone PCHIP through the
        # good points) and measuring ΔF = e^{iwφ} pref Filon[rho_pchip -
        # rho_linear] relative to |F|. Small -> the interpolation is
        # immaterial (ignore). Large -> flag: the missing I(τ) genuinely
        # moves F and the result there is uncertain.
        bad_impact = _bad_fill_impact(
            s_grid, I_g, Iq_g, ok_g, I_f, Iq_f, ok_f,
            img_GO.phi, img_full.phi, pref, w_WO,
            F_GO_sad, F_sad_full)
        delta_I = rho_f - rho_g
    else:
        log_template = c * np.log(np.abs(s_grid))
        J = _fill(delta_I - log_template, ok_g & ok_f)
        ft_J = filon_ft_vectorised(s_grid, J.astype(np.complex128), w_WO)
        log_ft = analytic_log_ft(float(c), float(s_abs_hi), w_WO)
        F_GO_sad = -1j * np.sqrt(img_GO.mu) * np.exp(
            1j * w_WO * img_GO.phi)
        F_sad_full = (-1j * np.sqrt(img_full.mu)
                      * np.exp(1j * w_WO * img_full.phi)
                      + pref * np.exp(1j * w_WO * img_full.phi)
                      * (ft_J + log_ft))

    # ok=False impact verdict: env_rel_max is a triangle bound on the
    # relative change of the production observable |F_full|/|F_GO| when the
    # bad points are re-filled (PCHIP vs linear). Below bad_impact_tol the
    # interpolation is immaterial (ignore); above it, flag the realization.
    n_bad_tot = int((~ok_g).sum() + (~ok_f).sum())
    if bad_impact is not None:
        bad_flag = bool(bad_impact["env_rel_max"] > bad_impact_tol)
        bad_impact_val = float(bad_impact["env_rel_max"])
        if verbose and n_bad_tot:
            tag = "FLAG" if bad_flag else "ok"
            print(f"  [bad_impact] {n_bad_tot} ok=False point(s) "
                  f"(|s|<={bad_impact['bad_s_absmax']:.2f}); "
                  f"env impact bound={bad_impact_val:.2e} "
                  f"(tol {bad_impact_tol:.0e}) -> {tag}", flush=True)
    else:
        bad_flag = False
        bad_impact_val = 0.0

    _info = dict(n_wo_subs=wo.n_wo_subs, beta=wo.beta,
                 xi0_WO=wo.xi0_WO, R_cut=float(R_cut),
                 x_GO=tuple(img_GO.x), x_full=tuple(img_full.x),
                 n_bad=n_bad_tot, bad_impact=bad_impact_val,
                 bad_flag=bad_flag, bad_impact_tol=float(bad_impact_tol))
    if bad_impact is not None:
        _info["bad_impact_detail"] = bad_impact
    return SaddleFwResult(
        s_grid=s_grid, I_GO=I_g, I_full=I_f, ok_GO=ok_g, ok_full=ok_f,
        phi_GO=img_GO.phi, phi_full=img_full.phi,
        mu_GO=img_GO.mu, mu_full=img_full.mu, log_coeff=float(c),
        w_WO=w_WO, F_sad_full=F_sad_full, F_GO_sad=F_GO_sad,
        delta_I=delta_I,
        info=_info,
    )


def compute_saddle_fw_clean(wo, w_WO, **overrides):
    """Production CLEAN saddle F(w): ``compute_saddle_fw_wo`` with the
    validated numerical-fringe-removal recipe pre-set,

        tail_model=True              (analytic 1/|s| far-field tail),
        macro_common_template=True   (shared GO macro template -> the
                                      macro contribution cancels in the
                                      |F_full|/|F_GO| ratio and the
                                      physical sub fringe is un-buried),
        analytic_Fq=True             (inherited default: F_q = -i sqrt(mu)
                                      exactly -- the closed-form pure-quadratic
                                      GO template -- instead of the dense Filon
                                      of the patch-bounded I_quad. This has no
                                      patch-edge sqrt-cusp, so the high-delay
                                      fringe and its macro_cusp_apod apodisation
                                      below are NO LONGER NEEDED; the kwarg is
                                      kept only for the legacy numerical path
                                      analytic_Fq=False),
        macro_cusp_apod=0.7          (only used if analytic_Fq=False: source-
                                      level apodisation of the sqrt patch-cusp),
        tail_c0=True                 (C0 Filon/tail joint-ring removal),
        tail_theory=True             (parameter-FREE far-field tail: the
                                      coefficients a,b = sqrt(mu) M_enc per
                                      branch are computed from the in-window
                                      (enclosed) subhalo monopole, NOT fitted;
                                      a <~ few x 1e-4 correction to the envelope
                                      -- far smaller than the Filon interior --
                                      that is nonetheless included. Validated to
                                      match the fit to ~1e-4).

    Any kwarg may be overridden via ``**overrides``.  This recipe removes the numerical saddle
    fringe while preserving GLoW ``Fw_FFT_C`` envelope agreement
    (<= ~1%), validated on BOTH the Psi_Ext (quadratic) and Psi_GO
    (numerical) macro backgrounds.  Returns a ``SaddleFwResult``.
    """
    kw = dict(tail_model=True, macro_common_template=True,
              tail_c0=True, macro_cusp_apod=0.7, filon_interp_n=2000,
              tail_theory=True)
    kw.update(overrides)
    return compute_saddle_fw_wo(wo, w_WO, **kw)

