"""ctypes wrapper for the C WO-frame trace core (wo_trace_core.so).

Exposes two drop-in fast paths that mirror, bit-for-bit in logic,
``solver_rigorous._min_trace_single`` and ``_trace_saddle_one_s``:

* ``min_trace_single_c``  -> (I, closed)
* ``saddle_one_s_c``      -> (I, ok)

``lens_to_comps`` flattens a GLoW ``CombinedLens`` of
``Psi_offcenterNFW`` / ``Psi_offcenterSIS`` (exactly what
``wo_frame.build_wo_frame`` produces) into the flat ``wo_comp_t``
array the C core consumes. If the shared library is missing,
``C_AVAILABLE`` is False and callers fall back to pure Python.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "wo_trace_core.so")

C_AVAILABLE = False
_lib = None


class _WoComp(ctypes.Structure):
    # p[6] to match wo_trace_core.c wo_comp_t (type 3 sharp-trunc
    # NFW uses p[0..4]=[psi0,xs,xc1,xc2,r_t]); types 0/1/2 use
    # p[0..3] and leave p[4..5]=0.
    _fields_ = [("type", ctypes.c_int), ("p", ctypes.c_double * 6)]


def _load():
    global _lib, C_AVAILABLE
    if _lib is not None:
        return
    if not os.path.exists(_SO):
        C_AVAILABLE = False
        return
    lib = ctypes.CDLL(_SO)
    d = ctypes.c_double
    i = ctypes.c_int
    pd = ctypes.POINTER(ctypes.c_double)
    pc = ctypes.POINTER(_WoComp)
    pi = ctypes.POINTER(ctypes.c_int)

    lib.wo_min_one_s.restype = d
    lib.wo_min_one_s.argtypes = [
        pc, i, d, d, d, d, d, d, d, d, d, pd, pd, i,
        d, d, d, d, d, d, i, d, d, d, i, pi]

    lib.wo_saddle_one_s.restype = d
    lib.wo_saddle_one_s.argtypes = [
        pc, i, d, d, d, d, d, d, d, d, d, d, d, pd, pd, i,
        d, d, d, d, d, d, d, d, i, pi]

    lib.wo_set_radtab.restype = None
    lib.wo_set_radtab.argtypes = [pd, ctypes.c_long]

    _lib = lib
    C_AVAILABLE = True


# the type-4 radial table buffer must stay alive (the C side holds
# a borrowed pointer for the duration of the trace calls)
_RADTAB_KEEPALIVE = None


def set_radtab(arr):
    """Install the global type-4 radial-table buffer (float64,
    C-contiguous).  Keeps a module reference alive so the C
    borrowed pointer stays valid.  Pass None to clear."""
    global _RADTAB_KEEPALIVE
    if arr is None:
        _RADTAB_KEEPALIVE = None
        _lib.wo_set_radtab(ctypes.POINTER(ctypes.c_double)(),
                           ctypes.c_long(0))
        return
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    _RADTAB_KEEPALIVE = a
    _lib.wo_set_radtab(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_long(a.size))


_load()


def lens_to_comps(Psi):
    """Flatten a GLoW CombinedLens into a (_WoComp array, n) pair.

    Recognised leaves: Psi_offcenterNFW (type 0, p=[psi0,xs,xc1,xc2]),
    Psi_offcenterSIS (type 1, p=[psi0,xc1,xc2,0]). Recurses
    CombinedLens. Raises on any other component.
    """
    out = []

    def rec(L):
        cls = type(L).__name__
        if cls == "CombinedLens":
            for s in L.p_phys["lenses"]:
                rec(s)
            return
        p = L.p_phys
        if cls == "Psi_offcenterNFW":
            out.append((0, (float(p["psi0"]), float(p["xs"]),
                             float(p["xc1"]), float(p["xc2"]))))
        elif cls == "Psi_offcenterSIS":
            out.append((1, (float(p["psi0"]), float(p["xc1"]),
                             float(p["xc2"]), 0.0)))
        elif cls == "Psi_Ext":
            out.append((2, (float(p["kappa"]), float(p["gamma1"]),
                             float(p["gamma2"]), 0.0)))
        elif cls == "Psi_offcenter_tNFW":
            # native n=1 tNFW (== GLoW Psi_offcenter_tNFW), type 5,
            # p=[psi0,xs,rt,xc1,xc2]; same closed form as the GLoW
            # lens so this is a true SAME-lens GSL trace.
            out.append((5, (float(p["psi0"]), float(p["xs"]),
                             float(p["rt"]), float(p["xc1"]),
                             float(p["xc2"]))))
        else:
            raise NotImplementedError(
                f"wo_trace_c: unsupported component {cls!r}")

    rec(Psi)
    n = len(out)
    arr = (_WoComp * n)()
    for k, (t, pp) in enumerate(out):
        arr[k].type = t
        for j in range(len(pp)):
            arr[k].p[j] = pp[j]
    return arr, n


def bmo_to_sharp(comps_n, atol=1e-6):
    """Convert a GLoW BMO comps array (each truncated sub = a
    positive small-scale NFW + a negative large-scale NFW sharing
    a centre) into the SASHIMI-consistent SHARP-truncation form:
    one type-3 NFW per sub, p=[psi0_pos, xs_pos, xc1, xc2, r_t]
    with r_t = xs_neg (the negative BMO component's scale = the
    abrupt truncation radius). Non-NFW comps (type-2 shear =
    Psi_Ext) pass through unchanged. Returns (arr, n).

    Verified upstream (run_wo_saddle_sub2comp): exactly 2 NFW per
    sub, opposite-sign psi0, shared centre, |psi0|_neg>|psi0|_pos,
    xs_neg>xs_pos.
    """
    arr0, n0 = comps_n
    nfw_idx = [k for k in range(n0) if arr0[k].type == 0]
    other = [k for k in range(n0) if arr0[k].type != 0]
    used = set()
    out = []                       # list of (type, [p0..p4])
    for a in nfw_idx:
        if a in used:
            continue
        ca = (arr0[a].p[2], arr0[a].p[3])
        b = None
        for c in nfw_idx:
            if c == a or c in used:
                continue
            if (abs(arr0[c].p[2] - ca[0]) < atol
                    and abs(arr0[c].p[3] - ca[1]) < atol):
                b = c
                break
        if b is None:
            raise ValueError(
                "bmo_to_sharp: unpaired NFW comp (expected +/- "
                "BMO pairs); centre=%r" % (ca,))
        used.add(a)
        used.add(b)
        pa, pb = arr0[a], arr0[b]
        pos, neg = ((pa, pb) if pa.p[0] > 0 else (pb, pa))
        out.append((3, [float(pos.p[0]), float(pos.p[1]),
                        float(pos.p[2]), float(pos.p[3]),
                        float(neg.p[1])]))     # r_t = xs_neg
    for k in other:
        out.append((arr0[k].type,
                    [float(arr0[k].p[j]) for j in range(5)]))
    n = len(out)
    arr = (_WoComp * n)()
    for k, (t, pp) in enumerate(out):
        arr[k].type = t
        for j in range(len(pp)):
            arr[k].p[j] = pp[j]
    return arr, n


_EPS_SOFT = 1e-15


def _F_kappa(u):
    """NFW convergence shape F(u) (sazanami _kappa_nfw /
    Wright-Brainerd 2000), vectorised."""
    u = np.asarray(u, float)
    out = np.empty_like(u)
    lo = u < 1.0 - 1e-9
    hi = u > 1.0 + 1e-9
    mid = ~(lo | hi)
    ul = u[lo]
    out[lo] = (1.0 / (ul * ul - 1.0)
               * (1.0 - 2.0 / np.sqrt(1.0 - ul * ul)
                  * np.arctanh(np.sqrt((1.0 - ul) / (1.0 + ul)))))
    uh = u[hi]
    out[hi] = (1.0 / (uh * uh - 1.0)
               * (1.0 - 2.0 / np.sqrt(uh * uh - 1.0)
                  * np.arctan(np.sqrt((uh - 1.0) / (1.0 + uh)))))
    out[mid] = 1.0 / 3.0
    return out


def _F_NFW(u):
    u = np.asarray(u, float)
    out = np.empty_like(u)
    hi = u > 1.0 + _EPS_SOFT
    lo = u < 1.0 - _EPS_SOFT
    mid = ~(hi | lo)
    s = np.sqrt(np.clip((u[hi] - 1.0) * (u[hi] + 1.0), 0, None))
    out[hi] = np.arctan(s) / np.where(s == 0, 1.0, s)
    s = np.sqrt(np.clip((1.0 - u[lo]) * (1.0 + u[lo]), 0, None))
    out[lo] = (np.arctanh(np.clip(s, 0, 1 - 1e-15))
               / np.where(s == 0, 1.0, s))
    out[mid] = 1.0 + 2.0 * np.abs(u[mid] - 1.0)
    return out


def _nfw_psi_alpha(psi0, xs, r):
    """Analytic NFW lensing potential psi(r) and deflection
    alpha(r)=dpsi/dr -- EXACT port of wo_trace_core
    eval_offcenter_nfw (u>1e-2 main branch; the table grid stays
    above the series regime).  Returns (psi, alpha)."""
    r = np.asarray(r, float)
    u = np.clip(r / xs, 1e-2 * 1.0001, None)
    lg = np.log(0.5 * u + _EPS_SOFT)
    F = _F_NFW(u)
    psi = psi0 / 2.0 * (lg * lg + (u * u - 1.0) * F * F)
    dpsi_dr = psi0 / xs * (lg + F) / u
    return psi, dpsi_dr


def _kappa_to_psi(R, kappa):
    """m(R)=2 int_0^R kappa R'dR' ; psi(R)=int_0^R m/R' dR'."""
    gm = 2.0 * kappa * R
    m = np.concatenate([[0.0], np.cumsum(
        0.5 * (gm[1:] + gm[:-1]) * np.diff(R))])
    gp = m / np.maximum(R, 1e-12)
    psi = np.concatenate([[0.0], np.cumsum(
        0.5 * (gp[1:] + gp[:-1]) * np.diff(R))])
    return m, psi


def _pair_nfw(comps_n, atol=1e-6):
    """Pair the BMO +/- NFW comps by shared centre (as
    bmo_to_sharp). Returns list of dicts {psi0p,rsp,psi0n,rt,
    xc1,xc2} and the list of passthrough (type,p) for non-NFW."""
    arr0, n0 = comps_n
    nfw_idx = [k for k in range(n0) if arr0[k].type == 0]
    other = [(arr0[k].type, [float(arr0[k].p[j]) for j in range(6)])
             for k in range(n0) if arr0[k].type != 0]
    used = set()
    subs = []
    for a in nfw_idx:
        if a in used:
            continue
        ca = (arr0[a].p[2], arr0[a].p[3])
        b = None
        for c in nfw_idx:
            if c == a or c in used:
                continue
            if (abs(arr0[c].p[2] - ca[0]) < atol
                    and abs(arr0[c].p[3] - ca[1]) < atol):
                b = c
                break
        if b is None:
            raise ValueError(
                "build_prescription_comps: unpaired NFW comp; "
                "centre=%r" % (ca,))
        used.add(a)
        used.add(b)
        pa, pb = arr0[a], arr0[b]
        pos, neg = ((pa, pb) if pa.p[0] > 0 else (pb, pa))
        subs.append(dict(
            psi0p=float(pos.p[0]), rsp=float(pos.p[1]),
            psi0n=float(neg.p[0]), rt=float(neg.p[1]),
            xc1=float(pos.p[2]), xc2=float(pos.p[3])))
    return subs, other


def build_prescription_comps(comps_n, kind, npts=1024,
                             atol=1e-6, massmatch=True):
    """Build a (_WoComp array, n, radtab) triple for a truncation
    PRESCRIPTION, every truncated sub represented as a type-4
    tabulated axisymmetric lens (psi,alpha radial table) so all
    prescriptions run through the IDENTICAL validated GSL tracer.

    kind:
      'nfw'      untruncated NFW, table = EXACT analytic psi_N
                 (validation gate: type-4 == type-0).  NOT
                 mass-matched.
      '2nfwdiff' the project/compensator method, EXACT analytic
                 psi_N(psi0p,rsp)+psi_N(psi0n,rt) (the published
                 2-NFW difference, using the actual comp psi0n).
      'bmo1','bmo2'  Baltz-Marshall-Oguri 2009 MULTIPLICATIVE
                 rho_NFW*[rt^2/(rt^2+r^2)]^n, n=1/2 (literature).
      'sharp3d'  physical 3D sharp truncation rho_NFW*Theta(rt-r)
                 THEN projected (finite LOS chord) -> exact point
                 mass for R>rt.

    Mass-matching: every truncated kind is rescaled per sub so its
    asymptotic 2D enclosed mass equals that of 'sharp3d' (= the
    true M_3D(<rt)); 'nfw' is left raw (validation only).
    Normalisation is locked to the analytic NFW (untruncated ratio
    q=Sigma_T/Sigma_0 -> 1 reproduces psi_N exactly).

    Non-NFW comps (type-2 shear = Psi_Ext) pass through unchanged.
    The returned radtab MUST be installed via set_radtab(radtab)
    before tracing and kept alive for the trace duration.
    """
    subs, other = _pair_nfw(comps_n, atol)
    radtab = []          # flat [psi(npts) alpha(npts)] per sub
    out = []             # (type, p[6])

    for s in subs:
        psi0p, rsp = s["psi0p"], s["rsp"]
        psi0n, rt = s["psi0n"], s["rt"]
        rmin = 1e-3 * rsp
        rmax = 60.0 * rt
        logr0 = np.log10(rmin)
        dlogr = (np.log10(rmax) - logr0) / (npts - 1)
        R = 10.0 ** (logr0 + dlogr * np.arange(npts))

        if kind == "nfw":
            psi, alp = _nfw_psi_alpha(psi0p, rsp, R)
        elif kind == "2nfwdiff":
            p1, a1 = _nfw_psi_alpha(psi0p, rsp, R)
            p2, a2 = _nfw_psi_alpha(psi0n, rt, R)
            psi, alp = p1 + p2, a1 + a2
        else:
            # analytic NFW convergence kappa_N(R) (axisym):
            #   kappa_N = 0.5*(dalpha/dR + alpha/R)
            _, aN = _nfw_psi_alpha(psi0p, rsp, R)
            daN = np.gradient(aN, R)
            kapN = 0.5 * (daN + aN / R)
            # LOS-projection ratio q = Sigma_T / Sigma_0 (rho_NFW
            # shape; amplitude cancels) -> locks normalisation to
            # the analytic NFW (q->1 untruncated => kappa=kappa_N).
            z = np.linspace(0.0, 80.0 * rt, 3000)
            rr = np.sqrt(R[:, None] ** 2 + z[None, :] ** 2)
            x = np.maximum(rr / rsp, 1e-9)
            rho = 1.0 / (x * (1.0 + x) ** 2)
            sig0 = np.trapz(rho, z, axis=1)
            if kind in ("bmo1", "bmo2"):
                nn = 1 if kind == "bmo1" else 2
                T = (rt * rt / (rt * rt + rr * rr)) ** nn
                sigT = np.trapz(rho * T, z, axis=1)
            elif kind == "sharp3d":
                sigT = np.where(
                    R < rt,
                    np.trapz(np.where(rr <= rt, rho, 0.0),
                             z, axis=1), 0.0)
            else:
                raise ValueError("unknown kind %r" % (kind,))
            q = sigT / np.maximum(sig0, 1e-300)
            kap = kapN * q
            m, psi = _kappa_to_psi(R, kap)
            alp = m / np.maximum(R, 1e-12)

        if kind not in ("nfw",) and massmatch:
            # mass-match to sharp3d's asymptotic enclosed mass
            ianch = int(np.argmin(np.abs(R - 2.0 * rt)))
            # sharp3d reference mass for THIS sub
            _, aN = _nfw_psi_alpha(psi0p, rsp, R)
            daN = np.gradient(aN, R)
            kapN = 0.5 * (daN + aN / R)
            z = np.linspace(0.0, 80.0 * rt, 3000)
            rr = np.sqrt(R[:, None] ** 2 + z[None, :] ** 2)
            xx = np.maximum(rr / rsp, 1e-9)
            rho = 1.0 / (xx * (1.0 + xx) ** 2)
            sig0 = np.trapz(rho, z, axis=1)
            sigS = np.where(
                R < rt, np.trapz(np.where(rr <= rt, rho, 0.0),
                                 z, axis=1), 0.0)
            mS, _ = _kappa_to_psi(R, kapN * sigS
                                  / np.maximum(sig0, 1e-300))
            M_target = mS[ianch]
            m_here = (R * np.gradient(psi, R))[ianch]
            sc = M_target / m_here if abs(m_here) > 1e-300 else 1.0
            psi = psi * sc
            alp = alp * sc

        off = len(radtab)       # element offset in flat buffer
        radtab.extend(psi.tolist())
        radtab.extend(alp.tolist())
        out.append((4, [s["xc1"], s["xc2"], float(off),
                        float(npts), float(logr0), float(dlogr)]))

    for (t, pp) in other:
        out.append((t, pp[:6]))

    n = len(out)
    arr = (_WoComp * n)()
    for k, (t, pp) in enumerate(out):
        arr[k].type = t
        for j in range(len(pp)):
            arr[k].p[j] = pp[j]
    return arr, n, np.ascontiguousarray(radtab, dtype=np.float64)


def build_tnfw_comps(comps_n, n=1, npts=1024, atol=1e-6):
    """Build a (_WoComp array, n_comp, radtab) triple where every
    BMO +/- NFW sub PAIR is replaced by ONE physically-motivated
    multiplicative truncated-NFW ("tNFW", Baltz-Marshall-Oguri
    family) profile rho_NFW*[rt^2/(rt^2+r^2)]^n, evaluated through
    the gate-validated type-4 tabulated component.

    Per sub: core (psi0p, rsp) and truncation rt = the negative
    BMO comp's scale (= the SASHIMI truncation radius), as
    bmo_to_sharp pairs them.  tNFW is SELF-CONSISTENT (finite
    mass, its own well-defined total mass) -> NO mass-matching:
    the SASHIMI (psi0p, rsp, rt) IS the physical model.  The
    per-sub psi(r)/alpha(r) table is filled by
    sazanami_lib.tnfw.tnfw_psi_alpha, which bakes in the
    CLEAN analytic far field psi->M_t ln r (the saddle add-back
    enabler) for ANY integer n; type-4's own point-mass-log tail
    beyond the table is consistent with it.

    Non-NFW comps (type-2 shear = Psi_Ext) pass through unchanged.
    The returned radtab MUST be installed via set_radtab(radtab)
    before tracing and kept alive for the trace duration.  General
    n; n=1 has a closed-form total-mass cross-check in tnfw.py.
    """
    from sazanami_lib import tnfw as _tnfw

    subs, other = _pair_nfw(comps_n, atol)
    radtab = []
    out = []
    for s in subs:
        psi0p, rsp, rt = s["psi0p"], s["rsp"], s["rt"]
        rmin = 1e-3 * rsp
        rmax = 60.0 * rt
        logr0 = float(np.log10(rmin))
        dlogr = (float(np.log10(rmax)) - logr0) / (npts - 1)
        R = 10.0 ** (logr0 + dlogr * np.arange(npts))
        nn = n if np.isinf(n) else int(n)   # n=inf = abrupt cut
        psi, alp, _Mt = _tnfw.tnfw_psi_alpha(
            psi0p, rsp, rt, nn, R)
        off = len(radtab)
        radtab.extend(np.asarray(psi, float).tolist())
        radtab.extend(np.asarray(alp, float).tolist())
        out.append((4, [s["xc1"], s["xc2"], float(off),
                        float(npts), logr0, dlogr]))
    for (t, pp) in other:
        out.append((t, pp[:6]))

    n_comp = len(out)
    arr = (_WoComp * n_comp)()
    for k, (t, pp) in enumerate(out):
        arr[k].type = t
        for j in range(len(pp)):
            arr[k].p[j] = pp[j]
    return arr, n_comp, np.ascontiguousarray(radtab,
                                             dtype=np.float64)


def _sub_buffers(sub_centers, sub_rs):
    if sub_centers is None or len(sub_centers) == 0:
        return None, None
    sc = np.ascontiguousarray(np.asarray(sub_centers, float)).reshape(-1)
    sr = np.ascontiguousarray(np.asarray(sub_rs, float)).reshape(-1)
    nsub = sr.size
    return (sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nsub), (sc, sr)


def min_trace_single_c(comps_n, y, phi_shift, s, x_img, x_avoid,
                       lam_min, lam_max, sub_centers, sub_rs, opts,
                       max_steps_cap, ds_div=200.0, ptol_fac=1e-7,
                       proj_iter=300):
    """C fast path mirroring _min_trace_single. Returns (I, closed).

    ``ds_div``/``ptol_fac``/``proj_iter`` are the tracer-accuracy knobs
    (arc-step = r_big/ds_div, level-set tol = ptol_fac·max(1,s),
    corrector iters). Larger ds_div + smaller ptol_fac drive the
    pure-quadratic R_g → 0 (kills the seed-common ring at the root).
    """
    arr, n = comps_n
    bufs, _keep = _sub_buffers(sub_centers, sub_rs)
    if bufs is None:
        scp = srp = None
        nsub = 0
    else:
        scp, srp, nsub = bufs
    closed = ctypes.c_int(0)
    I = _lib.wo_min_one_s(
        arr, n, float(y), float(phi_shift), float(s),
        float(x_img[0]), float(x_img[1]),
        float(x_avoid[0]), float(x_avoid[1]),
        float(lam_min), float(lam_max),
        scp, srp, nsub,
        float(opts.ds_max), float(opts.safety), float(opts.sub_factor),
        float(opts.curv_factor), float(opts.sub_proximity),
        float(opts.R_outer), int(max_steps_cap),
        float(opts.close_tol_factor),
        float(ds_div), float(ptol_fac), int(proj_iter),
        ctypes.byref(closed))
    return float(I), bool(closed.value)


def saddle_one_s_c(comps_n, y, phi_shift, s, x_sad,
                   lam_pos, lam_neg, e_pos, e_neg,
                   sub_centers, sub_rs, R_cut, opts,
                   ds_div=400.0, ptol_fac=1e-7, proj_iter=200):
    """C fast path mirroring _trace_saddle_one_s. Returns (I, ok).

    ``ds_div``/``ptol_fac``/``proj_iter``: arc-step = R_cut/ds_div,
    level-set tol = ptol_fac·max(1,|s|), corrector iters.
    """
    arr, n = comps_n
    bufs, _keep = _sub_buffers(sub_centers, sub_rs)
    if bufs is None:
        scp = srp = None
        nsub = 0
    else:
        scp, srp, nsub = bufs
    ok = ctypes.c_int(0)
    I = _lib.wo_saddle_one_s(
        arr, n, float(y), float(phi_shift), float(s),
        float(x_sad[0]), float(x_sad[1]),
        float(lam_pos), float(lam_neg),
        float(e_pos[0]), float(e_pos[1]),
        float(e_neg[0]), float(e_neg[1]),
        scp, srp, nsub,
        float(R_cut), float(opts.ds_max), float(opts.safety),
        float(opts.sub_factor), float(opts.sub_proximity),
        float(opts.close_tol_factor),
        float(ds_div), float(ptol_fac), int(proj_iter),
        ctypes.byref(ok))
    return float(I), bool(ok.value)


__all__ = ["C_AVAILABLE", "lens_to_comps", "bmo_to_sharp",
           "min_trace_single_c", "saddle_one_s_c"]
