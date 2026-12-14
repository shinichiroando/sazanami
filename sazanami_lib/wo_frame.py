"""WO-frame full-Psi builder for the corrected saddle F(w) recipe.

This is a standalone port of
``sazanami.WaveOpticsMicroLens._build_lens_psigo`` (a.k.a. Method B,
``macro_method='psi_go'``). It keeps the *full* macro background
(host NFW + BCG SIS + heavy subs + light GO subs = Psi_GO) instead of
the external-shear linearisation, rescaled and rotated around a chosen
macro image into the wave-optics (WO) frame.

Two CombinedLens objects are produced in the SAME WO frame:

* ``Psi_GO_WO``   — Psi_GO only (baseline, no WO subs).
* ``Psi_full_WO`` — Psi_GO + the WO subhalos.

Per the §1.5 baseline correction, the WO modulation is
``I(Psi_GO+Psi_WO) - I(Psi_GO)``; the heavy-only lens is *not* the
baseline. Both lenses expose GLoW's ``psi`` / ``dpsi_vec`` /
``ddpsi_vec`` scalar interface, so the validated Direction-γ adaptive
tracer (``contour_tracer.py``) consumes them unchanged.

The rescaling rules (matching the legacy method exactly):
  NFW : psi0 -> psi0 / beta^2,  xs -> xs / beta
  SIS : psi0 -> psi0 / beta
  centre -> (xc - u_image) / beta, then rotated by -theta so the macro
  gradient at the image points along +x1 in the WO frame.
``beta = xi0_WO / xi0_macro``. Source in the WO frame is on the +x1
axis at ``y_W = -|grad psi_GO(u_image)| / beta``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glow.lenses import (
    Psi_offcenterNFW,
    Psi_offcenter_tNFW,
    Psi_offcenterSIS,
    CombinedLens,
)


def _kappa_nfw(u: float) -> float:
    if u < 1.0:
        return 1.0 / (u * u - 1.0) * (
            1.0 - 2.0 / np.sqrt(1.0 - u * u)
            * np.arctanh(np.sqrt((1.0 - u) / (1.0 + u))))
    elif u > 1.0:
        return 1.0 / (u * u - 1.0) * (
            1.0 - 2.0 / np.sqrt(u * u - 1.0)
            * np.arctan(np.sqrt((u - 1.0) / (1.0 + u))))
    else:
        return 1.0 / 3.0


def _walk_macro_to_wo(psi_GO, u_image, beta, rot):
    """Recurse the macro CombinedLens, emitting WO-rescaled components."""
    out = []

    def _recurse(L):
        cls = type(L).__name__
        if cls == "CombinedLens":
            for sub_lens in L.p_phys["lenses"]:
                _recurse(sub_lens)
            return
        p = L.p_phys
        if cls in ("Psi_NFW", "Psi_offcenterNFW"):
            if cls == "Psi_NFW":
                xc = ((0.0 - u_image[0]) / beta, (0.0 - u_image[1]) / beta)
            else:
                xc = ((float(p["xc1"]) - u_image[0]) / beta,
                      (float(p["xc2"]) - u_image[1]) / beta)
            xc_r = rot(*xc)
            out.append(Psi_offcenterNFW(
                p_phys={
                    "psi0": float(p["psi0"]) / beta ** 2,
                    "xs": float(p["xs"]) / beta,
                    "xc1": xc_r[0], "xc2": xc_r[1],
                },
                p_prec={"eps_soft": 1.0e-15},
            ))
        elif cls == "Psi_offcenter_tNFW":
            # native n=1 tNFW heavy sub: same WO rescaling as NFW
            # (psi0/beta^2, all length scales /beta).  c_t = rt/xs
            # is beta-invariant so the truncation shape is preserved.
            xc = ((float(p["xc1"]) - u_image[0]) / beta,
                  (float(p["xc2"]) - u_image[1]) / beta)
            xc_r = rot(*xc)
            out.append(Psi_offcenter_tNFW(
                p_phys={
                    "psi0": float(p["psi0"]) / beta ** 2,
                    "xs": float(p["xs"]) / beta,
                    "rt": float(p["rt"]) / beta,
                    "xc1": xc_r[0], "xc2": xc_r[1],
                },
                p_prec={"eps_soft": 1.0e-15},
            ))
        elif cls in ("Psi_SIS", "Psi_offcenterSIS"):
            if cls == "Psi_SIS":
                xc = ((0.0 - u_image[0]) / beta, (0.0 - u_image[1]) / beta)
            else:
                xc = ((float(p["xc1"]) - u_image[0]) / beta,
                      (float(p["xc2"]) - u_image[1]) / beta)
            xc_r = rot(*xc)
            out.append(Psi_offcenterSIS(
                p_phys={
                    "psi0": float(p["psi0"]) / beta,
                    "xc1": xc_r[0], "xc2": xc_r[1],
                },
            ))
        else:
            raise NotImplementedError(
                f"_walk_macro_to_wo: unsupported macro component {cls!r}"
            )

    _recurse(psi_GO)
    return out


def _wo_sub_lenses(subs_WO, macro, xi0_WO, rot, truncated_nfw):
    """Build the WO-frame off-center NFW lenses for the WO subhalos."""
    lenses = []
    rs_sub = np.asarray(subs_WO["rs_sub"], dtype=float)
    if rs_sub.size == 0:
        return lenses, np.zeros((0, 2)), np.zeros(0)
    rhos = np.asarray(subs_WO["rhos_sub"], dtype=float)
    rt_sub = np.asarray(subs_WO["rt_sub"], dtype=float)
    x1_sub = np.asarray(subs_WO["x1_offset_sub"], dtype=float) * macro.xi0 / xi0_WO
    x2_sub = np.asarray(subs_WO["x2_offset_sub"], dtype=float) * macro.xi0 / xi0_WO
    kappa_s = rhos * rs_sub / macro.Sigma_cr
    xs_sub = rs_sub / xi0_WO
    xt_sub = rt_sub / xi0_WO
    x1_rot = np.empty_like(x1_sub)
    x2_rot = np.empty_like(x2_sub)
    for i in range(rs_sub.size):
        x1_rot[i], x2_rot[i] = rot(float(x1_sub[i]), float(x2_sub[i]))

    for i in range(rs_sub.size):
        lenses.append(Psi_offcenterNFW(
            p_phys={
                "psi0": 4.0 * float(kappa_s[i]) * float(xs_sub[i]) ** 2,
                "xs": float(xs_sub[i]),
                "xc1": float(x1_rot[i]), "xc2": float(x2_rot[i]),
            },
            p_prec={"eps_soft": 1.0e-15},
        ))
        if truncated_nfw:
            alpha = _kappa_nfw(float(rt_sub[i] / rs_sub[i])) / _kappa_nfw(1.0)
            lenses.append(Psi_offcenterNFW(
                p_phys={
                    "psi0": -4.0 * float(kappa_s[i]) * alpha
                    * float(xt_sub[i]) ** 2,
                    "xs": float(xt_sub[i]),
                    "xc1": float(x1_rot[i]), "xc2": float(x2_rot[i]),
                },
                p_prec={"eps_soft": 1.0e-15},
            ))
    sub_centers = np.stack([x1_rot, x2_rot], axis=1)
    sub_rs = xs_sub
    return lenses, sub_centers, sub_rs


def _wo_sub_Mt(subs_WO, macro, xi0_WO):
    """Per-sub dimensionless far-field monopole ``M_t = psi0 * Mt_closed_n1``
    (n=1 tNFW total 2-D mass; ``psi0 = 4 kappa_s xs^2``) in WO units. The
    saddle far-field tail coefficient is set by the subset of these enclosed
    within the tracing window (the massive subs at large Fermat delay are
    band-irrelevant); see ``compute_saddle_fw_wo(tail_theory=True)``."""
    from sazanami_lib.tnfw import Mt_closed_n1
    rs = np.asarray(subs_WO["rs_sub"], dtype=float)
    if rs.size == 0:
        return np.zeros(0)
    rhos = np.asarray(subs_WO["rhos_sub"], dtype=float)
    rt = np.asarray(subs_WO["rt_sub"], dtype=float)
    kappa_s = rhos * rs / macro.Sigma_cr
    xs = rs / xi0_WO
    return 4.0 * kappa_s * xs ** 2 * Mt_closed_n1(rt, rs)


@dataclass
class WOFrame:
    Psi_GO_WO: object        # CombinedLens: macro background only (baseline)
    Psi_full_WO: object      # CombinedLens: macro background + WO subs
    xi0_WO: float
    beta: float
    theta: float
    y_W: float               # source on +x1 axis (GLoW scalar convention)
    image_type: str
    img_macro: dict          # chosen macro image of Psi_GO (macro frame)
    sub_centers_WO: np.ndarray
    sub_rs_WO: np.ndarray
    n_wo_subs: int
    grad_mag_macro: float
    sub_Mt_WO: object = None    # per-sub dimensionless far-field monopole M_t


def build_wo_frame(macro, micro, *, f0_Hz: float,
                   image_type: str = "saddle",
                   truncated_nfw: bool = True) -> WOFrame:
    """Construct the WO-frame baseline and full lenses for one realisation.

    Mirrors ``sazanami.WaveOpticsMicroLens`` __init__ (the
    ``macro_method='psi_go'`` path) up to the lens construction, but
    stops short of the legacy GLoW It/Fw build.
    """
    from sazanami import _sh, _resolve_image

    keys = micro.subs.keys() & macro.subs.keys()
    subs_all = {k: np.concatenate([macro.subs[k], micro.subs[k]])
                for k in keys}
    mask_GO = subs_all["is_GO_sub"]
    mask_WO = subs_all["is_WO_sub"]
    if not getattr(macro, "is_GO_host", True):
        raise ValueError("Host lens not in GO regime; unsupported.")
    subs_GO = {k: subs_all[k][mask_GO] for k in keys}
    subs_WO = {k: subs_all[k][mask_WO] for k in keys}

    Psi_GO = macro.build_lens(subs=subs_GO, truncated_nfw=truncated_nfw)
    images = macro.find_stationary_points(Psi=Psi_GO)
    if len(images) != len(macro.images):
        raise ValueError("GO lens image count mismatch vs macro model.")
    img = _resolve_image(images, image_type)

    f0 = f0_Hz * _sh.Hz
    t0 = 1.0 / (2.0 * np.pi * f0)
    M_Lz = t0 * _sh.c ** 3 / (4.0 * _sh.G)
    xi0_WO = float(np.sqrt(4.0 * _sh.G * M_Lz * macro.d_eff / _sh.c ** 2))

    u_image = (float(img["x1_code"]), float(img["x2_code"]))
    beta = xi0_WO / macro.xi0
    grad = Psi_GO.dpsi_vec(u_image[0], u_image[1])
    gx, gy = float(grad[0]), float(grad[1])
    grad_mag = float(np.hypot(gx, gy))
    theta = float(np.arctan2(gy, gx))
    cos_t, sin_t = np.cos(-theta), np.sin(-theta)

    def rot(x1, x2):
        return (cos_t * x1 - sin_t * x2, sin_t * x1 + cos_t * x2)

    macro_lenses = _walk_macro_to_wo(Psi_GO, u_image, beta, rot)
    sub_lenses, sub_centers, sub_rs = _wo_sub_lenses(
        subs_WO, macro, xi0_WO, rot, truncated_nfw)

    Psi_GO_WO = CombinedLens(p_phys={"lenses": list(macro_lenses)})
    Psi_full_WO = CombinedLens(
        p_phys={"lenses": list(macro_lenses) + list(sub_lenses)})
    y_W = -grad_mag / beta

    return WOFrame(
        Psi_GO_WO=Psi_GO_WO,
        Psi_full_WO=Psi_full_WO,
        xi0_WO=xi0_WO,
        beta=beta,
        theta=theta,
        y_W=y_W,
        image_type=image_type,
        img_macro=img,
        sub_centers_WO=sub_centers,
        sub_rs_WO=sub_rs,
        n_wo_subs=int(sub_centers.shape[0]),
        grad_mag_macro=grad_mag,
        sub_Mt_WO=_wo_sub_Mt(subs_WO, macro, xi0_WO),
    )


def build_wo_frame_ext(macro, micro, *, f0_Hz: float,
                       image_type: str = "minimum",
                       truncated_nfw: bool = True,
                       wave=None) -> WOFrame:
    """Controlled-comparison variant: Psi_Ext background (Method A).

    Constructs the WO-frame lenses through the legacy
    ``sazanami.WaveOpticsMicroLens(macro_method='ext')`` so the
    macro background is the *external-shear linearisation at the image*
    — bit-identical to what the legacy GLoW path integrates. The only
    remaining difference vs legacy is then the F(w) computation method
    (the corrected contour-trace recipe vs GLoW It/Fw), isolating it
    from the background choice.

    Returns a ``WOFrame`` with ``Psi_GO_WO`` = Psi_Ext only and
    ``Psi_full_WO`` = Psi_Ext + WO subs, both in the image-centered WO
    frame with ``y_W = 0``.
    """
    import sazanami

    if wave is None:
        wave = sazanami.WaveOpticsMicroLens(
            macro=macro, micro=micro, f0_Hz=f0_Hz,
            truncated_nfw=truncated_nfw, backend="glow",
            macro_method="ext",
        )
    xi0_WO = float(wave.xi0_WO)
    beta = xi0_WO / macro.xi0

    Psi_full_WO = wave.Psi_WO  # Psi_Ext + WO subs (Method A)
    empty = {k: np.asarray(wave.subs_WO[k])[:0]
             for k in wave.subs_WO.keys()}
    Psi_GO_WO = wave.build_lens(
        subs=empty, img=wave.img, xi0=xi0_WO,
        ext=True, truncated_nfw=truncated_nfw)  # Psi_Ext only

    x1 = np.asarray(wave.subs_WO["x1_offset_sub"], float) * macro.xi0 / xi0_WO
    x2 = np.asarray(wave.subs_WO["x2_offset_sub"], float) * macro.xi0 / xi0_WO
    sub_centers = np.stack([x1, x2], axis=1) if x1.size else np.zeros((0, 2))
    sub_rs = np.asarray(wave.subs_WO["rs_sub"], float) / xi0_WO

    return WOFrame(
        Psi_GO_WO=Psi_GO_WO,
        Psi_full_WO=Psi_full_WO,
        xi0_WO=xi0_WO,
        beta=beta,
        theta=0.0,
        y_W=float(wave.y_WO),
        image_type=image_type,
        img_macro=wave.img,
        sub_centers_WO=sub_centers,
        sub_rs_WO=sub_rs,
        n_wo_subs=int(sub_centers.shape[0]),
        grad_mag_macro=0.0,
        sub_Mt_WO=_wo_sub_Mt(wave.subs_WO, macro, xi0_WO),
    )


__all__ = ["WOFrame", "build_wo_frame", "build_wo_frame_ext"]
