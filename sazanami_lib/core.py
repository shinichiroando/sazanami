"""Corrected-recipe per-image F(w): WO-frame, difference-based, with
analytic GO / log subtraction (direction_gamma.tex, "The corrected
forward path").

Implements the minimum path (the mandatory first sanity gate: must
reproduce the legacy ``WaveOpticsMicroLens`` minimum, ~0.5% flat) and
the analytic single-log transform used by the saddle path.

All tracing is done with the validated Direction-γ adaptive tracer in
the WO frame (``wo_frame.build_wo_frame``), where ``w_WO ~ O(1)`` and
the sub-induced ``s = tau - phi`` structure is ``O(1)`` — the regime
in which the oscillatory transform is numerically tractable.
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

# Tracer-accuracy knobs (arc step = r_big/ds_div, level-set tol =
# ptol_fac·max(1,s), corrector iters). The minimum default converges
# the analytically-exact pure-quadratic case toward R_g→0 (the
# seed-common-ring root cause). Validated (seed 1, ext minimum,
# contours must stay closed):
#   div200 : closed=1.00  R_g≈−2.2e-2  ring eps_rms 3.4e-4 (old)
#   div2000: closed=1.00  R_g≈−1.9e-3  ring eps_rms 4.4e-5  ← default
#   div4000: closed=0.00  (exceeds step cap → DEGENERATE, do NOT use)
# div2000 gives an 8× smaller ring (~0.004% of envelope) while
# contours still close. Saddle keeps its prior accuracy (separate
# validation track).
MIN_ACC = dict(ds_div=2000.0, ptol_fac=1.0e-9, proj_iter=800)
SAD_ACC = dict(ds_div=400.0, ptol_fac=1.0e-7, proj_iter=200)




class _ShiftedPsi:
    """Wraps a GLoW lens so the Fermat potential is offset by a constant.

    ``contour_tracer.fermat_value`` computes
    ``0.5|x-y|^2 - Psi.psi(x)``; adding ``phi_shift`` to ``psi`` makes
    that equal to ``phi(x) - phi_shift``. With ``phi_shift = phi_image``
    the tracer works in the O(1) image-offset variable ``s = tau - phi``
    instead of |phi| ~ 1e6 (WO frame), where the absolute level-set
    tolerance 1e-10 would otherwise be below float64 precision.
    ``dpsi_vec`` / ``ddpsi_vec`` pass through unchanged, so ∇φ and the
    contour geometry are identical.
    """

    __slots__ = ("_psi", "_shift")

    def __init__(self, psi_obj, phi_shift: float):
        self._psi = psi_obj
        self._shift = float(phi_shift)

    def psi(self, x1, x2):
        return self._psi.psi(x1, x2) + self._shift

    def dpsi_vec(self, x1, x2):
        return self._psi.dpsi_vec(x1, x2)

    def ddpsi_vec(self, x1, x2):
        return self._psi.ddpsi_vec(x1, x2)


# ---------------------------------------------------------------------------
# Image refinement in the WO frame
# ---------------------------------------------------------------------------


@dataclass
class WOImage:
    x: np.ndarray
    phi: float
    mu: float
    detA: float
    A: np.ndarray
    type_: str


def _classify(A: np.ndarray) -> str:
    detA = float(np.linalg.det(A))
    trA = float(np.trace(A))
    if detA < 0.0:
        return "saddle"
    return "minimum" if trA > 0.0 else "maximum"


def refine_wo_image(Psi, y_code: float, x_seed, kind: str,
                     *, box_half: float = 50.0,
                     max_iter: int = 80) -> WOImage:
    """Scale-aware Newton refinement of the WO-frame image of ``kind``.

    In the WO frame φ and ∇φ are O(1/beta²) ~ 1e7, so a fixed absolute
    gradient tolerance is meaningless — convergence is judged against
    the natural gradient scale ``|y_code|`` (the source-distance term
    that dominates ∇φ). Newton uses the analytic Hessian
    (``contour_tracer.fermat_hessian``). The rescaled macro min/max sit
    at ``|x_W| ~ 1/beta`` (enormous); ``box_half`` rejects drift onto
    them.
    """
    x0 = np.asarray(x_seed, dtype=float).copy()
    scale = max(1.0, abs(float(y_code)))
    seeds = [x0]
    for r in (1e-2, 1e-1, 1.0, 5.0):
        for k in range(6):
            th = 2.0 * np.pi * k / 6.0
            seeds.append(x0 + r * np.array([np.cos(th), np.sin(th)]))

    for x_start in seeds:
        x = np.asarray(x_start, dtype=float).copy()
        ok = False
        for _ in range(max_iter):
            g = fermat_grad(Psi, y_code, x)
            if not np.all(np.isfinite(g)):
                break
            if np.linalg.norm(g) < 1e-11 * scale:
                ok = True
                break
            H = fermat_hessian(Psi, y_code, x)
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            # damped Newton for robustness against the stiff WO Hessian
            x = x - step
            if not np.all(np.isfinite(x)):
                break
            if np.linalg.norm(x - x0) > box_half:
                break
        if not ok:
            continue
        if np.linalg.norm(x - x0) > box_half:
            continue
        A = fermat_hessian(Psi, y_code, x)
        if _classify(A) != kind:
            continue
        detA = float(np.linalg.det(A))
        return WOImage(
            x=x,
            phi=float(fermat_value(Psi, y_code, x)),
            mu=1.0 / abs(detA) if detA != 0.0 else float("inf"),
            detA=detA, A=A, type_=kind,
        )

    raise RuntimeError(
        f"refine_wo_image: Newton failed to find a {kind!r} within "
        f"box_half={box_half} of {x0} (scale={scale:.3e})")


# ---------------------------------------------------------------------------
# Analytic transforms
# ---------------------------------------------------------------------------


def analytic_step_ft(mu: float, phi: float, w: np.ndarray) -> np.ndarray:
    """(w/2πi) ∫ 2π√μ H(τ-φ) e^{iwτ} dτ  =  √μ e^{iwφ}  (minimum GO term)."""
    return np.sqrt(mu) * np.exp(1j * w * phi)


def analytic_log_ft(coeff: float, S: float, w: np.ndarray) -> np.ndarray:
    """∫_{-S}^{S} coeff·log|s| e^{iws} ds, in closed form.

    log|s| is even, so the transform is real:
        ∫_{-S}^{S} log|s| e^{iws} ds = (2/w)[ sin(wS) log S - Si(wS) ].
    Returns the array shaped like ``w`` (handles w→0 by the limit
    2 S (log S - 1)).
    """
    w = np.asarray(w, dtype=float)
    out = np.empty_like(w, dtype=float)
    small = np.abs(w) < 1e-12
    ws = w[~small] * S
    si, _ = sici(ws)
    out[~small] = (2.0 / w[~small]) * (np.sin(ws) * np.log(S) - si)
    out[small] = 2.0 * S * (np.log(S) - 1.0)
    return coeff * out


def _const_tail_ft(R_outer: float, s_hi: float, w: np.ndarray) -> np.ndarray:
    """Abel-regularised ∫_{s_hi}^∞ R_outer·e^{iws} ds = −R_outer e^{iw s_hi}/(iw).

    The minimum residual R(s)=I−2π√μ does NOT decay within the patch
    (sub-induced ~log growth). Filon over [0,s_hi] hard-truncates it,
    leaving a seed-common boundary ring of constant amplitude ~R(s_hi).
    Modelling the tail as the (numerically measured) outer value and
    adding its analytic transform removes that ring without windowing
    bias or any theoretical-macro template.
    """
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    out[nz] = -R_outer * np.exp(1j * w[nz] * s_hi) / (1j * w[nz])
    return out


def _logtail_ft(a0: float, c: float, s_hi: float,
                w: np.ndarray) -> np.ndarray:
    """Abel-regularised ∫_{s_hi}^∞ (a0 + c·log s) e^{iws} ds for w>0.

    With WO subs the minimum residual R(s)=I−2π√μ does NOT decay; it
    grows as ``a0 + c·log s`` (never turns over within s≲1000). A bare
    constant tail (``_const_tail_ft``, c≡0) under-fits the log slope of
    strong-sub seeds, leaving a residual high-f boundary ring. Closed
    form via the cosine/sine integrals (``scipy.special.sici``) — no
    complex exp1 needed since w_WO>0 throughout:

        J ≡ ∫_{s_hi}^∞ e^{iws}/s ds = -Ci(x) + i(π/2 - Si(x)),  x=w·s_hi
        ∫_{s_hi}^∞ log s·e^{iws} ds = -[log(s_hi)·e^{iw s_hi} + J]/(iw)

    so the full tail is
        -(a0 + c·log s_hi)·e^{iw s_hi}/(iw) - c·J/(iw).
    For c=0 this is identically ``_const_tail_ft(a0, s_hi, w)`` (the
    constant-tail model is the c→0 special case — kept consistent).
    """
    w = np.asarray(w, dtype=float)
    out = np.zeros_like(w, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    wn = w[nz]
    x = wn * s_hi
    si, ci = sici(x)
    J = -ci + 1j * (0.5 * np.pi - si)        # ∫_{s_hi}^∞ e^{iws}/s ds
    iw = 1j * wn
    eph = np.exp(1j * wn * s_hi)
    out[nz] = -(a0 + c * np.log(s_hi)) * eph / iw - c * J / iw
    return out


_PARG: dict = {}


def _pool_init(kind, Psi, y, img, sc, sr, opts, msc, R_cut,
               min_acc=None, sad_acc=None):
    _PARG.clear()
    _PARG.update(kind=kind, Psi=Psi, y=y, img=img, sc=sc, sr=sr,
                 opts=opts, msc=msc, R_cut=R_cut)
    # Propagate the accuracy settings into the worker. MIN_ACC/SAD_ACC are
    # module globals that a SPAWNED worker resets to defaults on fresh import;
    # without this the worker would silently coarsen the trace (e.g.
    # tail_model tightens SAD_ACC ds_div = R_cut/0.01, ptol_fac, proj_iter).
    # Snapshots are taken in _parallel_trace AFTER any tail_model override, so
    # the worker matches the main process exactly.
    if min_acc is not None:
        MIN_ACC.clear()
        MIN_ACC.update(min_acc)
    if sad_acc is not None:
        SAD_ACC.clear()
        SAD_ACC.update(sad_acc)


def _pool_one(arg):
    i, s = arg
    g = _PARG
    if g["kind"] == "min":
        from sazanami_lib.minimum import _min_trace_single
        val, ok = _min_trace_single(
            g["Psi"], g["y"], g["img"], s, g["sc"], g["sr"],
            g["opts"], g["msc"])
    else:
        from sazanami_lib.saddle import _sad_trace_single
        val, ok = _sad_trace_single(
            g["Psi"], g["y"], g["img"], float(s),
            g["sc"], g["sr"], g["R_cut"], g["opts"])
    return (i, float(val), bool(ok))


def _parallel_trace(kind, Psi, y_code, img, s_grid, sub_centers, sub_rs,
                    opts, *, n_workers, R_cut=0.0, max_steps_cap=80_000,
                    verbose=False, tag=""):
    import multiprocessing as _mp
    from concurrent.futures import ProcessPoolExecutor

    n = s_grid.size
    I = np.full(n, np.nan)
    flag = np.zeros(n, dtype=bool)
    ctx = _mp.get_context("spawn")
    with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx,
            initializer=_pool_init,
            initargs=(kind, Psi, y_code, img, sub_centers, sub_rs,
                      opts, max_steps_cap, R_cut,
                      dict(MIN_ACC), dict(SAD_ACC))) as ex:
        done = 0
        for i, val, ok in ex.map(
                _pool_one, list(enumerate(s_grid.tolist()))):
            I[i] = val
            flag[i] = ok
            done += 1
            if verbose and (done % 10 == 0 or done == n):
                print(f"  [{tag}] {done}/{n} done", flush=True)
    return I, flag
