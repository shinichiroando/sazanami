"""Lens-agnostic area-method arbiter for the **tNFW** minimum I(tau)
(seed-2, Psi_GO + WO subs, sub_profile='tnfw' -> native GLoW
Psi_offcenter_tNFW).

The true I(tau) = d/dtau Area{phi_offset <= tau} is computed WITHOUT
any contour tracing: phi_offset = 1/2|x-y|^2 - phi_img - psi(x) is
evaluated on a dense 2-D grid using GLoW's OWN ``Psi_full_WO.psi``
(which now contains the native n=1 tNFW lens), and
I(s) = dA/ds is estimated by cell counting at two grid resolutions
(convergence).  This is the independent ground truth: it depends
only on phi evaluations, not on contour topology / tracer / GLoW's
forceMin regularisation.

Three-way comparison at S_TARGETS:
  * area (truth, lens-agnostic, two resolutions for convergence)
  * ours  : our GSL adaptive trace of the tNFW lens
            (solver_rigorous._min_trace_single, native type-5)
  * GLoW  : GLoW's own forceMin single contour on the SAME native
            tNFW lens (now possible -- Psi_offcenter_tNFW exists in
            GLoW since the Option-C build)
Whichever of {ours, GLoW} -> the converged area value is the true I.

Run::
  python -u \\
      saddle_global_contour/validate/run_wo_minimum_area_arbiter_tnfw.py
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

import numpy as np

SEED = 2
F0_HZ = 0.01
S_TARGETS = np.array([2.0, 5.0, 10.0, 20.0, 40.0])


def _cumarea(Psi, y, phi_img, x0, L, N, thr):
    """A(thr_k) = cell_area * #{phi_offset <= thr_k} using GLoW's
    OWN potential on a dense N x N grid (one histogram per row
    chunk).  Lens-agnostic: only phi evaluations, no tracing."""
    xs = np.linspace(x0[0] - L, x0[0] + L, N)
    ys = np.linspace(x0[1] - L, x0[1] + L, N)
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0])
    edges = np.concatenate([[-np.inf], thr, [np.inf]])
    tot = np.zeros(thr.size + 1, dtype=np.int64)
    chunk = max(1, 2_000_000 // N)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        X1, X2 = np.meshgrid(xs, ys[i0:i1])
        psi = np.asarray(Psi.psi(X1, X2), dtype=float)
        phi = (0.5 * ((X1 - y) ** 2 + X2 ** 2) - phi_img
               - psi).ravel()
        h, _ = np.histogram(phi, bins=edges)
        tot += h.astype(np.int64)
    cum = np.cumsum(tot)[: thr.size]
    return cell * cum.astype(float)


def main() -> None:
    import sazanami
    from sazanami import _It_SingleContour_C_forceMin
    from sazanami_lib.wo_frame import build_wo_frame
    from sazanami_lib import solver_rigorous as SR
    from sazanami_lib.contour_tracer import TracerOptions
    from scipy.signal import savgol_filter

    t0 = time.time()
    macro = sazanami.MacroLens(
        M200_per_Msun=1.0e12, z_L=0.5, c200=10.0 / (1.0 + 0.5),
        z_S=1.5, y_src=0.1, heavy_sub_mass_frac=1.0e-3, rng_seed=SEED,
        include_bcg=True, bcg_model="SIS", bcg_sigma_v_kms=250.0,
        include_subs=True, use_einstein_go=True,
        sub_profile="tnfw",
    )
    micro = sazanami.MicroLens(
        macro=macro, image_index="minimum",
        light_sub_mass_frac=1.0e-8, use_einstein_go=True,
    )
    wo = build_wo_frame(macro, micro, f0_Hz=F0_HZ,
                        image_type="minimum")
    Psi = wo.Psi_full_WO
    y = float(wo.y_W)

    img = SR.refine_wo_image(Psi, y, (0.0, 0.0), "minimum")
    x0 = (float(img.x[0]), float(img.x[1]))
    lam = np.linalg.eigvalsh(img.A)
    lam_min = float(np.min(np.abs(lam)))
    phi_img = (0.5 * ((x0[0] - y) ** 2 + x0[1] ** 2)
               - float(np.asarray(
                   Psi.psi(np.array([x0[0]]),
                           np.array([x0[1]])), dtype=float)[0]))
    s_max = float(S_TARGETS.max())
    L = 1.6 * np.sqrt(2.0 * 1.5 * s_max / max(lam_min, 1e-6))
    print(f"seed{SEED} tNFW Psi_GO: y={y:.4e} "
          f"lam_min={lam_min:.4e} L={L:.1f} phi_img={phi_img:.4e} "
          f"({time.time()-t0:.0f}s)", flush=True)

    thr = np.linspace(0.3, max(70.0, 1.6 * s_max), 2400)
    ds = thr[1] - thr[0]
    res = {}
    for N in (6000, 10000):
        A = _cumarea(Psi, y, phi_img, x0, L, N, thr)
        Ider = savgol_filter(A, window_length=121, polyorder=3,
                             deriv=1, delta=ds)
        Iarea = np.interp(S_TARGETS, thr, Ider)
        res[N] = Iarea
        print(f"  area N={N}: I="
              f"{np.array2string(Iarea, precision=5)} "
              f"({time.time()-t0:.0f}s)", flush=True)

    opts = TracerOptions(ds_max=5e-2, R_outer=1e9, max_steps=250_000,
                         safety=0.2, curv_factor=0.15)
    I_ours = []
    for s in S_TARGETS:
        v, ok = SR._min_trace_single(
            Psi, y, img, float(s),
            wo.sub_centers_WO, wo.sub_rs_WO, opts, 250_000)
        I_ours.append(v if ok else np.nan)
    I_ours = np.array(I_ours)

    It = _It_SingleContour_C_forceMin(
        Psi, y=y,
        p_prec={"tmin": 1e-4, "tmax": float(s_max * 2),
                "Nt": 60000, "sampling": "log"})
    tg, Ig, _ = It.compute_grid()
    tg = np.asarray(tg, float)
    Ig = np.asarray(Ig, float)
    o = np.argsort(tg)
    I_glow = np.interp(S_TARGETS, tg[o], Ig[o])

    Ihi = res[10000]
    Ilo = res[6000]
    np.savez(
        os.path.join(_HERE, "run_wo_minimum_area_arbiter_tnfw.npz"),
        s=S_TARGETS, I_area_hi=Ihi, I_area_lo=Ilo,
        I_ours=I_ours, I_glow=I_glow)

    print("\n=== tNFW ARBITER (Psi_GO + WO subs, seed 2) ===",
          flush=True)
    print(f"{'s':>6} {'area_N10k':>11} {'area_N6k':>11} "
          f"{'ours_GSL':>11} {'GLoW_fM':>11} "
          f"{'ours/area-1':>12} {'GLoW/area-1':>12}", flush=True)
    for i, s in enumerate(S_TARGETS):
        a = Ihi[i]
        ro = I_ours[i] / a - 1.0 if a else np.nan
        rg = I_glow[i] / a - 1.0 if a else np.nan
        print(f"{s:>6.1f} {Ihi[i]:>11.4f} {Ilo[i]:>11.4f} "
              f"{I_ours[i]:>11.4f} {I_glow[i]:>11.4f} "
              f"{ro:>12.2e} {rg:>12.2e}", flush=True)
    conv = np.abs(Ihi - Ilo) / (np.abs(Ihi) + 1e-30)
    print(f"\narea convergence |N10k-N6k|/area: "
          f"med={np.median(conv):.2e} max={np.max(conv):.2e}",
          flush=True)
    print("(verdict: whichever of ours_GSL / GLoW_fM has rel->0 vs "
          "the converged area value is the TRUE tNFW I)", flush=True)
    print(f"wall {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
