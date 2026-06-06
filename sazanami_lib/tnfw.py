"""Local multiplicative truncated-NFW ("tNFW") lensing reference.

rho(r) = rho_s / [ (r/rs) (1+r/rs)^2 ]  *  [ rt^2 / (rt^2 + r^2) ]^n

GENERAL integer n >= 1.  Physically-motivated smooth truncation
(Baltz-Marshall-Oguri 2009 family; we call it tNFW, not BMO).
FINITE total mass => the projected lensing potential has a CLEAN
analytic far field

    psi(R) -> M_t * ln R + const ,    alpha(R) -> M_t / R     (R>>rt)

with M_t the (analytic) total 2-D mass.  This single-log far
field -- which the 2-NFW-difference's ln^2-ln^2 cancellation
could NOT provide -- is exactly what the saddle open-arc
analytic add-back needs.

Normalisation is LOCKED to the project NFW convention
(psi0 = 4 kappa_s xs^2, the wo_trace_core / glow Psi_offcenterNFW
form): tNFW with rt->inf reduces to that NFW EXACTLY (the
truncation enters only through the dimensionless projected ratio
q(R) = Sigma_tNFW(R) / Sigma_NFW(R), q->1 untruncated).

Workhorse = accurate numerical LOS projection (general n,
lens-agnostic, the reliable reference).  n=1 has a closed-form
total-mass cross-check.  GLoW is NOT used / not required.

Self-test::
  python -u \\
      sazanami_lib/tnfw.py
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-15
_ESMALL = 1e-2


# ---- analytic NFW pieces (exact port of wo_trace_core) ----------
def _F_NFW(u):
    u = np.asarray(u, float)
    out = np.empty_like(u)
    hi = u > 1.0 + _EPS
    lo = u < 1.0 - _EPS
    mid = ~(hi | lo)
    s = np.sqrt(np.clip((u[hi] - 1.0) * (u[hi] + 1.0), 0, None))
    out[hi] = np.arctan(s) / np.where(s == 0, 1.0, s)
    s = np.sqrt(np.clip((1.0 - u[lo]) * (1.0 + u[lo]), 0, None))
    out[lo] = (np.arctanh(np.clip(s, 0, 1 - 1e-15))
               / np.where(s == 0, 1.0, s))
    out[mid] = 1.0 + 2.0 * np.abs(u[mid] - 1.0)
    return out


def nfw_psi_alpha(psi0, xs, r):
    """Analytic NFW lensing potential psi(r) & deflection
    alpha=dpsi/dr (u>1e-2 main branch -- the working radial
    range stays above the series regime)."""
    r = np.asarray(r, float)
    u = np.clip(r / xs, _ESMALL * 1.0001, None)
    lg = np.log(0.5 * u + _EPS)
    F = _F_NFW(u)
    psi = psi0 / 2.0 * (lg * lg + (u * u - 1.0) * F * F)
    dpsi_dr = psi0 / xs * (lg + F) / u
    return psi, dpsi_dr


def _kappa_nfw_analytic(psi0, xs, R):
    """Axisymmetric NFW convergence kappa = 0.5(psi'' + psi'/R)
    from the analytic alpha (finite-difference on a dense log
    grid is exact to ~1e-9 here; used only as the normalisation
    anchor, ratio-multiplied below)."""
    _, a = nfw_psi_alpha(psi0, xs, R)
    da = np.gradient(a, R)
    return 0.5 * (da + a / np.maximum(R, 1e-30))


# ---- tNFW 3-D density + projection ------------------------------
def rho_nfw_shape(r, rs):
    u = np.maximum(np.asarray(r, float) / rs, 1e-12)
    return 1.0 / (u * (1.0 + u) ** 2)            # rho_s = 1


def trunc_factor(r, rt, n):
    """Multiplicative truncation [rt^2/(rt^2+r^2)]^n.  The special
    case n=inf is the ABRUPT (sharp) 3-D truncation Theta(rt-r)
    (NOT the fixed-rt n->inf limit, which collapses to ~rt/sqrt(n)
    -- the abrupt cut is a distinct, sharper prescription)."""
    r = np.asarray(r, float)
    if np.isinf(n):
        return (r <= rt).astype(float)
    return (rt * rt / (rt * rt + r * r)) ** n


def _sigma_ratio(R, rs, rt, n, nz=4000, zfac=120.0):
    """q(R) = Sigma_tNFW(R) / Sigma_NFW(R) by LOS quadrature
    (rho_s cancels). q->1 as rt->inf (untruncated)."""
    R = np.asarray(R, float)
    # Sigma_NFW^inf (denominator) ALWAYS needs a large LOS extent
    # (the untruncated NFW projection converges slowly).
    z0 = np.linspace(0.0, zfac * max(rt, rs), nz)
    rr0 = np.sqrt(R[:, None] ** 2 + z0[None, :] ** 2)
    s0 = np.trapz(rho_nfw_shape(rr0, rs), z0, axis=1)
    if np.isinf(n):
        # abrupt: all truncated mass within |z|<=sqrt(rt^2-R^2)<=rt
        # -> integrate a DEDICATED well-resolved chord grid [0,rt]
        # (separate from z0 so the denominator stays accurate).
        zc = np.linspace(0.0, 1.0000001 * rt, nz)
        rrc = np.sqrt(R[:, None] ** 2 + zc[None, :] ** 2)
        sT = np.trapz(rho_nfw_shape(rrc, rs)
                      * (rrc <= rt), zc, axis=1)
    else:
        sT = np.trapz(rho_nfw_shape(rr0, rs)
                      * trunc_factor(rr0, rt, n), z0, axis=1)
    return sT / np.maximum(s0, 1e-300)


def Mt_dimensionless(rt, rs, n, nu=200000):
    """Total 3-D mass of tNFW in units 4 pi rho_s rs^3:
    I_n(tau) = int_0^inf u/(1+u)^2 [tau^2/(tau^2+u^2)]^n du,
    tau=rt/rs.  All mass projects -> this is the far-field log
    coefficient scale (converged quadrature; n=1 closed form
    cross-checked in __main__)."""
    tau = rt / rs
    if np.isinf(n):                       # abrupt: closed form
        return Mt_closed_sharp(rt, rs)
    u = np.geomspace(1e-6, 1e6, nu)
    integ = u / (1.0 + u) ** 2 * (tau * tau / (tau * tau + u * u)) ** n
    return float(np.trapz(integ, u))


def Mt_closed_sharp(rt, rs):
    """Closed-form dimensionless total mass of the ABRUPT (n=inf)
    3-D-truncated NFW = the EXACT NFW 3-D mass within r_t (all of
    it projects):  int_0^tau u/(1+u)^2 du = ln(1+tau) - tau/(1+tau),
    tau=r_t/r_s.  This is exactly SASHIMI's m0; it is the exact
    far-field log coefficient AND alpha=M/R, psi=const+M ln r hold
    EXACTLY for R>=r_t (not just asymptotically) -- the ideal
    saddle add-back case."""
    tau = rt / rs
    return float(np.log1p(tau) - tau / (1.0 + tau))


def Mt_closed_n1(rt, rs):
    """Closed-form I_1(tau) (Baltz-Marshall-Oguri 2009, n=1):
    tau^2/(tau^2+1)^2 [ (tau^2-1) ln tau + tau*pi - (tau^2+1) ]."""
    tau = rt / rs
    t2 = tau * tau
    return (t2 / (t2 + 1.0) ** 2
            * ((t2 - 1.0) * np.log(tau) + tau * np.pi - (t2 + 1.0)))


def ct_abrupt_to_n1(c_abrupt):
    """Convert an ABRUPT (n=inf) truncation ratio c_t = r_t/r_s --
    the way SASHIMI derives it (volume-integrating rho up to r_t with
    a SHARP 3-D cut, i.e. m_sub = 4 pi rho_s rs^3 * I_inf(c_t),
    I_inf(c) = ln(1+c) - c/(1+c) = Mt_closed_sharp) -- into the
    n=1 multiplicative-tNFW ratio c_t^(1) that carries the SAME total
    bound mass m_sub, i.e. solve

        I_1(c_t^(1)) = I_inf(c_abrupt)

    with I_1 = Mt_closed_n1.  Both masses are in 4 pi rho_s rs^3
    units (depend only on c_t = r_t/r_s -- r_s cancels), so this is
    purely a ratio remap; pass it the SASHIMI r_t/r_s BEFORE building
    the n=1 tNFW lens so the physical m_sub is preserved (the
    multiplicative n=1 cut at the SAME nominal r_t would otherwise
    enclose a different mass than SASHIMI assigned)."""
    c0 = float(c_abrupt)
    if not np.isfinite(c0) or c0 <= 0.0:
        return c0
    target = Mt_closed_sharp(c0, 1.0)            # I_inf(c_abrupt)
    from scipy.optimize import brentq
    f = lambda c: Mt_closed_n1(c, 1.0) - target  # noqa: E731
    lo, hi = 1.0e-6, 1.0e6
    if f(lo) >= 0.0:                             # target below range
        return lo
    while f(hi) < 0.0 and hi < 1.0e13:           # I_1 ~ ln c -> inf
        hi *= 10.0
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))


def rt_match_abrupt_to_n1(rt_abrupt, rs):
    """Physical-units wrapper of :func:`ct_abrupt_to_n1`: SASHIMI
    abrupt r_t -> mass-matched n=1 tNFW r_t (same r_s, same total
    bound mass m_sub)."""
    rs = float(rs)
    return float(ct_abrupt_to_n1(float(rt_abrupt) / rs) * rs)


def tnfw_psi_alpha(psi0, rs, rt, n, r, r_grid=None):
    """tNFW lensing potential psi(r) and deflection alpha=dpsi/dr,
    normalisation LOCKED to the project NFW(psi0,rs):

      kappa_tNFW(R) = kappa_NFW_analytic(R) * q(R),  q=Sigma_T/Sigma_0
      m(R) = 2 int_0^R kappa R'dR' ,  psi = int_0^R m/R' dR' ,
      alpha = m/R .

    Beyond r_match (~ a few rt, where q has settled and the mass
    is essentially all enclosed) the tail is REPLACED by the
    analytic point-mass log  psi = psi(r_match) + M_t ln(r/r_match),
    alpha = M_t / r  (C1-continuous), so the far field is the
    clean analytic single log for ANY n -- the saddle enabler.
    Returns (psi, alpha, M_t) at the requested r (scalar/array)."""
    r = np.atleast_1d(np.asarray(r, float))
    if r_grid is None:
        r_grid = np.geomspace(max(1e-3 * rs, 1e-6),
                              80.0 * rt, 2400)
    G = r_grid
    kapN = _kappa_nfw_analytic(psi0, rs, G)
    q = _sigma_ratio(G, rs, rt, n)
    kap = kapN * q
    gm = 2.0 * kap * G
    m = np.concatenate([[0.0], np.cumsum(
        0.5 * (gm[1:] + gm[:-1]) * np.diff(G))])
    gp = m / np.maximum(G, 1e-30)
    psiG = np.concatenate([[0.0], np.cumsum(
        0.5 * (gp[1:] + gp[:-1]) * np.diff(G))])
    aG = m / np.maximum(G, 1e-30)

    # analytic far-field: M_t = converged enclosed mass (the
    # locked numeric m(R) plateau == analytic total 2-D mass).
    i_far = G > (1.5 * rt if np.isinf(n) else 8.0 * rt)
    Mt = (float(np.median(m[i_far])) if i_far.any()
          else float(m[-1]))
    # abrupt cut: EXACT point mass for r>=r_t (zero-error tail);
    # smooth-n: asymptotic, match a few r_t out.
    r_match = G[np.argmin(np.abs(
        G - (1.0 * rt if np.isinf(n) else 6.0 * rt)))]
    psi_match = float(np.interp(r_match, G, psiG))

    out_psi = np.empty_like(r)
    out_alp = np.empty_like(r)
    inb = r <= r_match
    out_psi[inb] = np.interp(r[inb], G, psiG)
    out_alp[inb] = np.interp(r[inb], G, aG)
    rr = r[~inb]
    out_psi[~inb] = psi_match + Mt * np.log(rr / r_match)
    out_alp[~inb] = Mt / rr
    p = out_psi if out_psi.size > 1 else float(out_psi[0])
    a = out_alp if out_alp.size > 1 else float(out_alp[0])
    return p, a, Mt


# ---- self-tests -------------------------------------------------
def _selftest():
    print("tNFW self-test (GLoW-free; numeric projection ref)",
          flush=True)
    rs, psi0 = 3.5, 0.14

    # (1) rt -> inf reduces to analytic NFW (q -> 1)
    r = np.geomspace(0.05, 30.0, 60)
    _, aN = nfw_psi_alpha(psi0, rs, r)
    _, aT, _ = tnfw_psi_alpha(psi0, rs, 1e6, 1, r)
    da = np.nanmedian(np.abs(aT - aN) / (np.abs(aN) + 1e-30))
    print(f" (1) rt->inf vs NFW: med|dalpha|/alpha = {da:.2e} "
          f"(expect <~1e-3)", flush=True)

    # (2) analytic total mass: closed-form n=1 vs quadrature
    rel1 = []
    for tau in (3.0, 12.0, 25.0):
        rt = tau * rs
        q = Mt_dimensionless(rt, rs, 1)
        c = Mt_closed_n1(rt, rs)
        rel1.append(abs(q / c - 1))
        print(f" (2) n=1 tau={tau:5.1f}: I_quad={q:.6f} "
              f"I_closed={c:.6f}  rel={abs(q/c-1):.2e}  | "
              f"n=2 I_quad={Mt_dimensionless(rt,rs,2):.6f}",
              flush=True)

    # (3) far-field: alpha(r)*r -> Mt const ; dpsi/dlnr -> Mt
    rt = 12.0 * rs
    for n in (1, 2, 3):
        rf = np.geomspace(20.0 * rt, 400.0 * rt, 30)
        pf, af, Mt = tnfw_psi_alpha(psi0, rs, rt, n, rf)
        ra = af * rf
        slope = np.gradient(pf, np.log(rf))
        print(f" (3) n={n}: Mt={Mt:.4e}  alpha*r "
              f"[{ra.min():.4e},{ra.max():.4e}] (flat=Mt)  "
              f"dpsi/dlnr [{slope.min():.4e},{slope.max():.4e}]",
              flush=True)

    # (3b) ABRUPT n=inf: closed-form mass + EXACT point mass r>=rt
    rt = 12.0 * rs
    rfin = np.geomspace(0.05, 8.0 * rt, 50)
    pS, aS, MtS = tnfw_psi_alpha(psi0, rs, rt, np.inf, rfin)
    # conversion psi0<->dimensionless from n=1 must match sharp
    _, _, Mt1 = tnfw_psi_alpha(psi0, rs, rt, 1, rfin)
    K1 = Mt1 / Mt_dimensionless(rt, rs, 1)
    KS = MtS / Mt_closed_sharp(rt, rs)
    out = rfin >= rt
    ar = aS[out] * rfin[out]
    print(f" (3b) n=inf (abrupt): Mt={MtS:.5e}  "
          f"g(c_t)_closed={Mt_closed_sharp(rt,rs):.6f}  "
          f"K_sharp/K_n1-1={abs(KS/K1-1):.2e} (units consistent) "
          f"| alpha*r over r>=rt [{ar.min():.5e},{ar.max():.5e}] "
          f"(EXACT Mt, not just asymptotic)", flush=True)
    sharp_ok = (abs(KS / K1 - 1) < 5e-3
                and np.ptp(ar) / max(abs(MtS), 1e-30) < 1e-6)

    # (4) vanishing-mass sanity: psi0 -> 0 => psi -> 0
    p0, _, M0 = tnfw_psi_alpha(0.0, rs, 12.0 * rs, 2,
                               np.array([1.0, 5.0, 50.0]))
    print(f" (4) psi0=0 => max|psi|={np.max(np.abs(p0)):.2e} "
          f"Mt={M0:.2e} (expect ~0)", flush=True)

    ok = (da < 1e-3 and max(rel1) < 5e-3
          and np.max(np.abs(p0)) < 1e-12 and sharp_ok)
    print("SELF-TEST", "PASS" if ok else "FAIL", flush=True)
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
