"""GATE: feed an ANALYTIC pure-quadratic saddle I(tau) through GLoW's
OWN frequency transform (Fw_FFT_C) via a single-saddle p_crits shim,
and check it reproduces the exact GO saddle answer |F| -> sqrt(mu)
(flat) and the bespoke dense quad_macro_ft.

Why this is the decisive first step:
the minimum was validated by feeding OUR I into GLoW's own Fw_FFT_C.
The saddle analogue needs a single-saddle p_crits because GLoW's
saddle regularisation (`It_sing_common`/`Fw_sing_common` in
fourier_lib.c) is anchored to a GLOBAL minimum at p_crits[0]
(tmin = ps[0].t).  Construction used here:

  p_crits = [ {type:'min',  t:0,    mag:0.0    },     # ref anchor
              {type:'saddle',t:tau_c, mag:mu_sad} ]    # the image

With mag(ps0)=0 and stage 1 (lens.asymp_*=None) GLoW's regularisation
reduces EXACTLY to the isolated-saddle template:
  I_sing(tau) = 2*pi * Sfull_reg(tau, a, B),  a=2 sqrt(mu)/(pi*tau_c),
                                              B=tau_c
  F_sing(w)   = Sfull_reg_FT(w, a, B)
and S_reg = 0.5*A*B*log|(tau+B)/(tau-B)|  ~  -2 sqrt(mu) log|tau-tau_c|
(verified analytically: A*B = 2 sqrt(mu)/pi, so 2*pi*S_reg ->
-2 sqrt(mu) log|tau-tau_c|, matching saddle_quad_form's
I ~ -2 sqrt(mu) ln|tau| leading divergence -- same normalisation,
NO extra 2*pi).

The gate: I = saddle_quad_form (the exact patch-bounded quad saddle).
Through this shim GLoW must return |F| ~ sqrt(mu) (flat, the GO
saddle) and agree with the bespoke dense quad_macro_ft.

Run::
  python -u \\
      saddle_global_contour/validate/run_wo_saddle_glowFT_gate.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

warnings.filterwarnings("ignore")

import ctypes

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _disable_gsl_error_handler() -> None:
    """GLoW's C special functions (Bessel/gamma/Struve in the saddle
    Sfull/R0 templates) routinely hit harmless GSL under/overflow over
    the wide w*B range.  GSL's DEFAULT handler aborts on these and the
    result is poisoned to NaN.  GLoW production code runs with the
    handler off; we must do the same for the single-saddle shim."""
    for name in ("libgsl.dylib", "libgsl.so", "libgsl.25.dylib"):
        try:
            ctypes.CDLL(name).gsl_set_error_handler_off()
            return
        except OSError:
            continue


_disable_gsl_error_handler()


class _LensShim:
    """Minimal stand-in for It.lens.  Fw_FFT_C only reads
    asymp_amplitude / asymp_index (both None -> stage 1, no R0 tail)
    and p_phys for display."""
    asymp_amplitude = None
    asymp_index = None
    p_phys = {"name": "single-saddle shim"}


class _ItShim:
    """Minimal stand-in for a GLoW It object accepted by Fw_FFT_C.

    Required attributes: lens, p_crits, t_grid, It_grid, I0, y, name.
    """

    def __init__(self, t_grid, It_grid, p_crits, I0, y):
        self.lens = _LensShim()
        self.p_crits = p_crits
        self.t_grid = np.ascontiguousarray(t_grid, dtype=float)
        self.It_grid = np.ascontiguousarray(It_grid, dtype=float)
        self.I0 = float(I0)
        self.tmin = float(p_crits[0]["t"])
        self.y = float(y)
        self.name = "single-saddle shim"

    def __str__(self):
        return self.name


def saddle_through_glow_fft(s_grid, I_of_s, mu_sad, *, wmin, wmax,
                            tau0=1e-6, reg_stage=1,
                            window_transition=0.2, n_tau=200_000):
    """Feed a per-image saddle I(s) (s = tau - phi_sad, two-sided,
    increasing) through GLoW's Fw_FFT_C with the single-saddle shim.

    The raw two-sided geomspace s-grid is RESAMPLED onto a clean,
    monotone single geomspace tau-grid before the FFT (GLoW's
    multigrid FFT batching assumes a well-behaved log/uniform grid;
    the raw concat of two reversed geomspace halves breaks it).

    Returns (w, F, t_grid, It_reg_grid, eval_It_sing).  F is the raw
    GLoW F(w) for the isolated saddle (no e^{i w phi} applied).
    """
    from glow.freq_domain_c import Fw_FFT_C

    # GLoW's wrapper import can reinstall a GSL handler; disable again.
    _disable_gsl_error_handler()

    s_grid = np.asarray(s_grid, float)
    I_of_s = np.asarray(I_of_s, float)
    order = np.argsort(s_grid)
    s_grid = s_grid[order]
    I_of_s = I_of_s[order]

    # saddle (s = 0) sits at tau_c on the >=0 tau axis
    tau_c = -s_grid[0] + tau0
    tau_raw = s_grid - s_grid[0] + tau0
    tau_max = tau_raw[-1]

    tau = np.geomspace(tau0, tau_max, n_tau)
    It_grid = np.interp(tau, tau_raw, I_of_s,
                        left=I_of_s[0], right=I_of_s[-1])

    p_crits = [
        {"type": "min",    "x1": 0.0, "x2": 0.0, "t": 0.0,   "mag": 0.0},
        {"type": "saddle", "x1": 0.0, "x2": 0.0, "t": tau_c,
         "mag": float(mu_sad)},
    ]
    It = _ItShim(tau, It_grid, p_crits, I0=It_grid[0], y=0.0)

    p_prec = {
        "wmin": wmin, "wmax": wmax,
        "FFT method": "multigrid",
        "reg_stage": reg_stage,
        "window_transition": window_transition,
        "parallel": False,
        "eval_mode": "exact",
    }
    Fw = Fw_FFT_C(It, p_prec)
    w, F, _ = Fw.compute()
    w = np.asarray(w, float)
    F = np.asarray(F)
    return w, F, Fw.t_grid, Fw.It_reg_grid, Fw.eval_It_sing


def main() -> None:
    from sazanami_lib.solver_rigorous import (
        saddle_quad_form, quad_macro_ft)

    t0 = time.time()

    # representative saddle Hessian (|eigenvalues|): one stretched axis
    lam_pos, lam_neg = 1.0, 0.30
    mu_sad = 1.0 / (lam_pos * lam_neg)            # = 1/|detA|
    sq_mu = np.sqrt(mu_sad)
    R_patch = 30.0                                # patch radius (WO units)

    # dense two-sided s grid (no exact 0; log singularity at s -> 0)
    s_lo, s_hi = 1e-3, 0.5 * R_patch * R_patch * max(lam_pos, lam_neg)
    N = 8000
    s_abs = np.geomspace(s_lo, s_hi, N)
    s_grid = np.concatenate([-s_abs[::-1], s_abs])
    I_quad = saddle_quad_form(s_grid, lam_pos, lam_neg, R_patch)

    print(f"lam=({lam_pos},{lam_neg}) mu={mu_sad:.4f} sqrt(mu)="
          f"{sq_mu:.4f} R_patch={R_patch} s_hi={s_hi:.3g} "
          f"npts={s_grid.size}", flush=True)
    print(f"I_quad: min={I_quad.min():.4f} max={I_quad.max():.4f} "
          f"(leading ~ -2 sqrt(mu) ln|s|, -2 sqrt(mu)="
          f"{-2*sq_mu:.3f})", flush=True)

    # WO band: w = f/f0, f in [1e-4,0.1], f0=0.01 -> w in [1e-2,10]
    wmin, wmax = 1e-2, 1.0e1

    w, F_glow, t_grid, It_reg, eval_sing = saddle_through_glow_fft(
        s_grid, I_quad, mu_sad, wmin=wmin, wmax=wmax)
    absF_glow = np.abs(F_glow)
    print(f"GLoW Fw_FFT_C returned: Nw={w.size} "
          f"w=[{w.min():.3e},{w.max():.3e}] "
          f"|F| med={np.median(absF_glow):.4f} "
          f"(expect ~ sqrt(mu)={sq_mu:.4f})  "
          f"({time.time()-t0:.0f}s)", flush=True)

    # bespoke dense reference: (w/2 pi i) FT of the same quad saddle
    F_bespoke = quad_macro_ft(lam_pos, lam_neg, R_patch, w)
    absF_bespoke = np.abs(F_bespoke)

    # compatibility diagnostic: I_reg = I - GLoW I_sing across saddle
    I_sing_on_grid = eval_sing(t_grid)
    I_reg_full = It_reg                       # already I - I_sing (GLoW)
    isad = int(np.argmin(np.abs(t_grid - (-s_grid[0] + 1e-6))))
    near = slice(max(0, isad - 6), min(t_grid.size, isad + 6))
    print(f"I_reg near saddle (idx {isad}): "
          f"{np.array2string(I_reg_full[near], precision=3)}", flush=True)
    print(f"  |I_reg| max={np.nanmax(np.abs(I_reg_full)):.3e} "
          f"(bounded => GLoW saddle -2 sqrt(mu) log subtraction "
          f"matches our I)", flush=True)

    m = (w > 0)
    rel = np.abs(absF_glow[m] - absF_bespoke[m]) / (absF_bespoke[m] + 1e-30)
    flat = np.abs(absF_glow[m] - sq_mu) / sq_mu
    print(f"\n=== GATE RESULT (analytic pure-quad saddle) ===",
          flush=True)
    print(f"  |F_glow| vs bespoke quad_macro_ft : "
          f"med={np.median(rel):.2e} max={np.max(rel):.2e}", flush=True)
    print(f"  |F_glow| vs flat sqrt(mu)         : "
          f"med={np.median(flat):.2e} max={np.max(flat):.2e}", flush=True)
    print(f"  -> a NON-trivial F(w) curve came out of GLoW's FFT: "
          f"{'YES' if np.isfinite(absF_glow).all() and absF_glow.max()>0 else 'NO'}",
          flush=True)

    np.savez(os.path.join(_HERE, "run_wo_saddle_glowFT_gate.npz"),
             w=w, F_glow=F_glow, F_bespoke=F_bespoke,
             s_grid=s_grid, I_quad=I_quad, t_grid=t_grid,
             It_reg=It_reg, I_sing=I_sing_on_grid,
             lam_pos=lam_pos, lam_neg=lam_neg, mu_sad=mu_sad)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    a = ax[0]
    a.semilogx(t_grid, eval_sing(t_grid), "C1", lw=1.0,
               label="GLoW I_sing (2 pi Sfull)")
    a.semilogx(t_grid, np.interp(t_grid, s_grid - s_grid[0] + 1e-6,
                                 I_quad), "C0--", lw=1.0,
               label="our I (saddle_quad_form)")
    a.set_title("time domain: our I vs GLoW saddle template")
    a.set_xlabel("tau"); a.legend(); a.grid(alpha=0.3, which="both")
    a = ax[1]
    a.semilogx(t_grid, It_reg, "C2", lw=1.0)
    a.set_title("I_reg = I - I_sing (must be smooth/bounded)")
    a.set_xlabel("tau"); a.grid(alpha=0.3, which="both")
    a = ax[2]
    a.semilogx(w, absF_glow, "C0", lw=1.5,
               label="|F| GLoW Fw_FFT_C (single-saddle shim)")
    a.semilogx(w, absF_bespoke, "C1--", lw=1.2,
               label="|F| bespoke quad_macro_ft")
    a.axhline(sq_mu, color="green", ls=":", lw=1.0,
              label=f"sqrt(mu)={sq_mu:.3f}")
    a.set_title("|F(w)| isolated quad saddle")
    a.set_xlabel("w"); a.legend(); a.grid(alpha=0.3, which="both")
    fig.suptitle("GATE: analytic pure-quad saddle through GLoW's own "
                 "Fw_FFT_C (single-saddle shim)")
    fig.tight_layout()
    out = os.path.join(_HERE, "run_wo_saddle_glowFT_gate.png")
    fig.savefig(out, dpi=140)
    print(f"saved {out}  (wall {(time.time()-t0)/60:.2f} min)",
          flush=True)


if __name__ == "__main__":
    main()
