import os
import numpy as np
from tqdm import tqdm
from scipy import optimize

from astropy.cosmology import Planck18 as _cosmo
import astropy.units as _u

import glow
from glow.lenses import (
    Psi_NFW, Psi_offcenterNFW, Psi_SIS, Psi_offcenterSIS,
    CombinedLens, Psi_Ext, Psi_offcenter_tNFW,
)
from glow.time_domain_c import It_SingleContour_C
from glow.freq_domain_c import Fw_FFT_C
from glow import wrapper as _glow_wrapper


class _It_SingleContour_C_forceMin(It_SingleContour_C):
    """SingleContour variant that forces find_all_images to return ONLY the
    local minimum near (0,0). Used by macro_method='psi_go', where the
    rescaled WO frame contains macro saddle/cusp critical points at
    |x_W| ~ 1/beta (far away) that the standard finder would refuse to
    handle in a single-contour computation.

    Only used by macro_method='psi_go' (a non-default option; the
    default is macro_method='ext'). Its forceMin
    I(tau) is overridden by the GSL true-I injection for the minimum
    (area-method-validated). The default 'ext' background uses the
    ordinary SingleContour (no forced-single-minimum needed).
    """

    def find_all_images(self):
        n_points, x1_min, x2_min, tmin, mag = _glow_wrapper.pyCheck_min(
            self.y, self.lens_to_c
        )
        return [{
            'type': 'min', 't': tmin, 'x1': x1_min, 'x2': x2_min, 'mag': mag,
        }]


class _ItSkipDenseGridMixin:
    """Build only the tau-grid scaffolding; SKIP GLoW's expensive dense
    contour integration of I(tau).

    Rationale: for a MINIMUM image the GLoW dense I(tau) is
    *immediately discarded* -- ``_inject_gsl_minimum_It`` overwrites
    ``It.It_grid`` with our GSL true-I trace, and ``Fw_FFT_C`` consumes only
    ``(t_grid, It_grid, p_crits)``. GLoW's ``compute_all()`` (which calls
    ``self.compute(t_grid)``, an O(Nt x N_sub) contour integration) was thus
    pure waste, and at large sub counts (e.g. 1e-10 floor -> ~5000 WO subs)
    it dominated the minimum runtime (~tens of minutes/seed). ``p_crits``,
    ``tmin`` and ``I0`` are set in ``It_SingleContour_C.__init__`` BEFORE
    ``compute_all`` (so regularisation is unaffected); here we just produce
    the same ``t_grid`` GLoW would and a zero placeholder ``It_grid`` that the
    GSL inject fills in before ``build_Fw``.
    """

    def compute_grid(self):
        Nt = self.p_prec['Nt']
        tmin = self.p_prec['tmin']
        tmax = self.p_prec['tmax']
        sampling = self.p_prec['sampling']
        if sampling == 'log':
            t_grid = np.logspace(np.log10(tmin), np.log10(tmax), Nt)
        elif sampling == 'linear':
            t_grid = np.linspace(tmin, tmax, Nt)
        else:
            # Exotic sampling (e.g. 'oversampling'): defer to GLoW. The
            # production minimum uses 'linear' (It_H) and 'log' (It_L) only.
            return super().compute_grid()
        It_grid = np.zeros_like(t_grid)          # placeholder; GSL inject fills
        interp_It = lambda t: np.zeros_like(np.asarray(t, dtype=float))
        return t_grid, It_grid, interp_It


class _It_SingleContour_C_skipgrid(_ItSkipDenseGridMixin, It_SingleContour_C):
    """Single-contour (ext background) with GLoW's dense I(tau) skipped."""
    pass


class _It_SingleContour_C_forceMin_skipgrid(_ItSkipDenseGridMixin,
                                            _It_SingleContour_C_forceMin):
    """forceMin (psi_go background) with GLoW's dense I(tau) skipped."""
    pass


import sashimi_c
_sh = sashimi_c.subhalo_properties()


# --------------------------------------------------------------------
# Sub-halo profile selection (back-compatible).
#
#   sub_profile = "2nfwdiff" (DEFAULT, legacy, byte-identical):
#       + Psi_offcenterNFW(psi0=4 kappa_s xs^2, xs)
#       + (if truncated_nfw)  - Psi_offcenterNFW compensator at xt,
#         psi0 = -4 kappa_s alpha xt^2, alpha = kappa_NFW(rt/rs)/kappa_NFW(1)
#       (the un-referenced 2-NFW-difference truncated-NFW emulation)
#
#   sub_profile = "tnfw":
#       a SINGLE native GLoW Psi_offcenter_tNFW (n=1 Baltz-Marshall-Oguri
#       multiplicative truncation == lenstronomy TNFW), psi0=4 kappa_s xs^2,
#       xs, rt.  Self-consistent (the SASHIMI (psi0,rs,rt) IS the model) ->
#       NO mass-match, NO compensator.  GLoW computes It/Fw natively from
#       this lens (no cross-lens override).  Verified: rt->inf == NFW to
#       machine precision; closed form == numeric arbiter.
#
# Only the GLoW lens fed to It/Fw is switched.
SUB_PROFILES = ("2nfwdiff", "tnfw")


def _sub_lens_components(kappa_s, xs, xt, rt_over_rs, xc1, xc2,
                         truncated_nfw, sub_profile, _kappa_nfw):
    """Return the list of GLoW lens objects for ONE sub-halo.

    For ``sub_profile='2nfwdiff'`` (default) this reproduces the legacy
    construction EXACTLY (same psi0/xs/xc/p_prec, same compensator
    gating) so existing results are byte-identical.  For
    ``sub_profile='tnfw'`` a single native ``Psi_offcenter_tNFW`` is
    emitted (self-consistent, no compensator, no mass-match).
    """
    if sub_profile not in SUB_PROFILES:
        raise ValueError(
            "sub_profile must be one of %r, got %r"
            % (SUB_PROFILES, sub_profile))
    psi0 = 4. * kappa_s * xs ** 2
    if sub_profile == "tnfw":
        # SASHIMI derives r_t from m_sub assuming an ABRUPT (n=inf)
        # 3-D cut.  The native lens here is the n=1 multiplicative
        # tNFW, so remap c_t = r_t/r_s (= rt_over_rs) to the n=1
        # ratio with the SAME total bound mass m_sub BEFORE building
        # the lens; xs is the host-code-unit scale so the corrected
        # truncation in host units is rt = c_t^(1) * xs.
        from sazanami_lib import tnfw as _tnfw
        ct1 = _tnfw.ct_abrupt_to_n1(rt_over_rs)
        rt_tnfw = ct1 * xs
        return [Psi_offcenter_tNFW(
            p_phys={'psi0': psi0, 'xs': xs, 'rt': rt_tnfw,
                    'xc1': xc1, 'xc2': xc2},
            p_prec={'eps_soft': 1.e-15},
        )]
    out = [Psi_offcenterNFW(
        p_phys={'psi0': psi0, 'xs': xs, 'xc1': xc1, 'xc2': xc2},
        p_prec={'eps_soft': 1.e-15},
    )]
    # truncated_nfw is always on: every sub-halo is the truncated
    # model.  For sub_profile='2nfwdiff' the -NFW compensator is
    # unconditional.
    # The `truncated_nfw` parameter is kept in the public signatures
    # as a deprecated no-op (callers unbroken) but no longer branches.
    alpha = _kappa_nfw(rt_over_rs) / _kappa_nfw(1.)
    out.append(Psi_offcenterNFW(
        p_phys={'psi0': -4. * kappa_s * alpha * xt ** 2,
                'xs': xt, 'xc1': xc1, 'xc2': xc2},
        p_prec={'eps_soft': 1.e-15},
    ))
    return out


class MacroLens:
    
    def __init__(self, M200_per_Msun, c200, z_L, z_S, y_src,
                 x10_arcsec=0.0, x20_arcsec=0.0, rng_seed=42,
                 include_bcg=True, bcg_model='sis', bcg_sigma_v_kms=250.0,
                 include_subs=True, heavy_sub_mass_frac=1.e-3, truncated_nfw=True,
                 f_Hz_min=1.e-4, f_Hz_max=1.e-1, w_th_GO=1.e2,
                 use_einstein_go=True, sub_profile="tnfw"):
        
        self.M200_per_Msun        = M200_per_Msun
        self.c200                 = c200
        self.z_L                  = z_L
        self.z_S                  = z_S
        self.y_src                = y_src
        self.x10_arcsec           = x10_arcsec
        self.x20_arcsec           = x20_arcsec
        self.rng_seed             = rng_seed
        self.include_bcg          = include_bcg
        self.bcg_model            = bcg_model
        self.bcg_sigma_v_kms      = bcg_sigma_v_kms
        
        self.M200        = self.M200_per_Msun*_sh.Msun
        self.arcsec      = np.pi/180./3600.
        self.rng         = np.random.default_rng(rng_seed)
        
        self.D_L         = _cosmo.angular_diameter_distance(z_L).to_value(_u.Mpc)*_sh.Mpc
        self.D_S         = _cosmo.angular_diameter_distance(z_S).to_value(_u.Mpc)*_sh.Mpc
        self.D_LS        = _cosmo.angular_diameter_distance_z1z2(z_L,z_S).to_value(_u.Mpc)*_sh.Mpc
        self.d_eff       = self.D_L*self.D_LS/((1.+z_L)*self.D_S)
        
        self.R200        = np.cbrt(3.*self.M200/(4.*np.pi*200.*_sh.rhocrit(z_L)))
        self.R_s         = self.R200/self.c200
        self.rho_s       = self.M200/(4.*np.pi*self.R_s**3*(np.log1p(self.c200)-self.c200/(1.+self.c200)))
        
        self.theta_s     = self.R_s/self.D_L
        self.Sigma_cr    = _sh.c**2/(4.*np.pi*_sh.G*(1.+z_L)*self.d_eff)
        self.kappa_s     = self.rho_s*self.R_s/self.Sigma_cr
        self.xi0         = self.R_s
        self.r_E_SIS     = (bcg_sigma_v_kms*_sh.km/_sh.s)**2/(_sh.G*self.Sigma_cr)
        self.y_src_rs    = y_src*self.r_E_SIS/self.R_s
        self.y_code      = self.y_src_rs*self.R_s/self.xi0

        _sh.Hz           = 1./_sh.s
        self.f_min       = f_Hz_min*_sh.Hz
        self.f_max       = f_Hz_max*_sh.Hz
        self.w_th_GO      = w_th_GO
        self.use_einstein_go = use_einstein_go
        if sub_profile not in SUB_PROFILES:
            raise ValueError("sub_profile must be one of %r, got %r"
                             % (SUB_PROFILES, sub_profile))
        self.sub_profile = sub_profile
        self.w_host      = 2.*np.pi*self.f_min*self.R_s**2/(_sh.c*self.d_eff)
        self.is_GO_host  = (self.w_host>=self.w_th_GO)
        self.is_WO_host  = ~self.is_GO_host

        self.sh_obs = sashimi_c.subhalo_observables(M0_per_Msun=M200_per_Msun,redshift=z_L,M0_at_redshift=True)
        
        if include_subs:
            self.subs  = self.draw_heavy_subhalos(heavy_sub_mass_frac=heavy_sub_mass_frac)
            self.Psi   = self.build_lens(subs=self.subs,truncated_nfw=truncated_nfw)
        else:
            self.Psi   = self.build_lens(subs=None)
        self.images    = self.find_stationary_points(Psi=self.Psi)

    
    def draw_heavy_subhalos(self, heavy_sub_mass_frac=1.e-3):
        
        self.heavy_sub_mass_frac = heavy_sub_mass_frac
        
        mth = heavy_sub_mass_frac*self.M200
        _, _, _, _, m0, rs0, rhos0, ct0 = self.sh_obs.subhalo_catalog_MC(mth=mth,rng=self.rng)

        idx_sorted       = np.argsort(m0)[::-1]
        self.m_sub       = m0[idx_sorted]*_sh.Msun
        self.rs_sub      = rs0[idx_sorted]*_sh.kpc
        self.rhos_sub    = rhos0[idx_sorted]*_sh.Msun/_sh.pc**3
        self.rt_sub      = ct0[idx_sorted]*self.rs_sub
        self.Mvir        = _sh.Mvir_from_M200_fit(self.M200,self.z_L)
        delta_c_vir      = _sh.Delc((_sh.OmegaM*(1.+self.z_L)**3)/_sh.g(self.z_L)-1.)
        self.Rvir        = np.cbrt(3.*self.Mvir/(4.*np.pi*delta_c_vir*_sh.rhocrit(self.z_L)))
        
        R_grid           = np.linspace(0.,self.Rvir,4096,endpoint=True)
        n_grid           = R_grid**2/(R_grid**2+self.R_s**2)**1.5
        F_grid           = np.zeros_like(R_grid)
        dR               = np.diff(R_grid)
        F_grid[1:]       = np.cumsum(0.5*(n_grid[1:]+n_grid[:-1])*dR)
        F_grid          /= F_grid[-1]
        
        u                = self.rng.random(len(m0))
        r3d              = np.interp(u,F_grid,R_grid)
        cos_theta        = 1.-2.*self.rng.random(len(m0))
        sin_theta        = np.sqrt(1.-cos_theta**2)
        phi              = 2.*np.pi*self.rng.random(len(m0))
        x_phys           = r3d*sin_theta*np.cos(phi)
        y_phys           = r3d*sin_theta*np.sin(phi)
        self.x1_sub      = x_phys/self.xi0
        self.x2_sub      = y_phys/self.xi0

        self.w_sub     = 2.*np.pi*self.f_min*self.rs_sub**2/(_sh.c*self.d_eff)
        self.w_E_sub   = 4.*np.pi*_sh.G*self.m_sub*self.f_min/_sh.c**3
        if self.use_einstein_go:
            self.is_GO_sub = (self.w_sub >= self.w_th_GO) | (self.w_E_sub >= self.w_th_GO)
        else:
            self.is_GO_sub = (self.w_sub >= self.w_th_GO)
        self.is_WO_sub = ~self.is_GO_sub
        
        return {
            'm_sub'          : self.m_sub,
            'rs_sub'         : self.rs_sub,
            'rhos_sub'       : self.rhos_sub,
            'rt_sub'         : self.rt_sub,
            'x1_sub'         : self.x1_sub,
            'x2_sub'         : self.x2_sub,
            'x1_offset_sub'  : self.x1_sub,
            'x2_offset_sub'  : self.x2_sub,
            'is_GO_sub'      : self.is_GO_sub,
            'is_WO_sub'      : self.is_WO_sub,
        }


    def build_lens(self, subs=None, truncated_nfw=True, sub_profile=None):

        if sub_profile is None:
            sub_profile = getattr(self, "sub_profile", "2nfwdiff")

        host = Psi_NFW(
            p_phys = {'psi0': 4.*self.kappa_s, 'xs': 1.},
            p_prec = {'eps_soft': 1.e-15},
        )
        lenses = [host]
        
        if self.include_bcg:
            
            if self.bcg_model.lower() == 'sis':
                sigma_v = self.bcg_sigma_v_kms*_sh.km/_sh.s
                psi0    = sigma_v**2/(_sh.G*self.Sigma_cr*self.xi0)
                lenses.append(Psi_SIS(  
                    p_phys = {'psi0': psi0},
                ))
            else:
                raise ValueError("Unsupported BCG model.")
            
        if subs is not None:
            
            rs_sub       = subs['rs_sub']
            rhos_sub     = subs['rhos_sub']
            rt_sub       = subs['rt_sub']
            x1_sub       = subs['x1_sub']
            x2_sub       = subs['x2_sub']
            kappa_s_sub  = rhos_sub*rs_sub/self.Sigma_cr
            xs_sub       = rs_sub/self.xi0
            xt_sub       = rt_sub/self.xi0 
            
            def _kappa_nfw(u):
                if u < 1.0:
                    return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(1.0-u*u)*np.arctanh(np.sqrt((1.0-u)/(1.0+u))))
                elif u > 1.0:
                    return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(u*u-1.0)*np.arctan(np.sqrt((u-1.0)/(1.0+u))))
                else:
                    return 1.0/3.0
            
            for i in np.arange(len(rs_sub)):

                lenses.extend(_sub_lens_components(
                    kappa_s_sub[i], xs_sub[i], xt_sub[i],
                    rt_sub[i] / rs_sub[i], x1_sub[i], x2_sub[i],
                    truncated_nfw, sub_profile, _kappa_nfw))

        Psi = CombinedLens(p_phys={'lenses': lenses})
        
        return Psi
    
    
    def find_stationary_points(self, Psi, grid_size=15, xmax=3.0, n_rings=10, n_ang=48,
                               merge_tol=1.e-4, grad_tol=1.e-6, method="hybr",
                               max_solutions=None):
        """Find stationary points of the Fermat potential

            Phi(x) = 0.5*|x - y|^2 - Psi(x)

        in the lens plane (x in host code units).

        Stationary points satisfy grad Phi = 0:

            g(x) = (x - y) - grad Psi(x) = 0.

        Parameters
        ----------
        Psi : lens potential object
            Must provide Psi.psi(x1,x2), Psi.dpsi_vec(x1,x2)->(d1,d2),
            and Psi.ddpsi_vec(x1,x2)->(d11,d12,d22).
        grid_size : int
            Number of grid points per axis for initial seeds.
        xmax : float
            Extent of search region in code units (seeds cover [-xmax,xmax]).
        n_rings, n_ang : int
            Ring seeds (n_rings radii, n_ang angles).
        merge_tol : float
            Merge solutions closer than this (Euclidean distance in code units).
        grad_tol : float
            Accept solutions with |g| <= grad_tol.
        method : str
            scipy.optimize.root method (default 'hybr').
        max_solutions : int or None
            Optional early stop after collecting this many successful roots.

        Returns
        -------
        stationary_points : list of dict
            Each dict contains:
              - x1_code, x2_code : float
              - detA             : float   det(I - Hess(Psi))
              - fermat           : float   Phi(x)
              - grad             : float   |g(x)|
              - jacobian         : 2x2 list (A = I - Hess(Psi))
              - type             : str  'minimum' | 'saddle' | 'maximum'
        """

        y_vec = np.array([self.y_code, 0.0])

        def phi(x):
            x1,x2 = x[0],x[1]
            y1,y2 = y_vec[0],y_vec[1]
            return 0.5*((x1-y1)**2+(x2-y2)**2)-Psi.psi(x1,x2)

        def g(x):
            x1,x2 = x[0],x[1]
            y1,y2 = y_vec[0],y_vec[1]
            d1,d2 = Psi.dpsi_vec(x1,x2)
            return np.array([x1-y1-d1,x2-y2-d2])

        def J(x):
            x1,x2 = x[0],x[1]
            d11,d12,d22 = Psi.ddpsi_vec(x1,x2)
            # A = dy/dx = I - Hess(Psi)
            return np.array([[1.-d11,-d12],[-d12,1.-d22]])

        def make_seeds():
            seeds = []
            axis = np.linspace(-xmax,xmax,grid_size)
            for x1 in axis:
                for x2 in axis:
                    seeds.append((x1,x2))

            radii = np.linspace(0.05,xmax,n_rings)
            angles = np.linspace(0.,2.*np.pi,n_ang,endpoint=False)
            for r in radii:
                for th in angles:
                    seeds.append((r*np.cos(th),r*np.sin(th)))

            # always include center and source
            seeds.append((0.0,0.0))
            seeds.append((y_vec[0],y_vec[1]))

            # exact-unique
            seeds = list(dict.fromkeys(seeds))
            return np.asarray(seeds)

        def solve_from_seed(x0):
            fun = lambda xx: g(xx)
            jac = lambda xx: J(xx)
            sol = optimize.root(fun,x0=x0,jac=jac,method=method)
            return sol

        def merge_solutions(xs):
            merged = []
            for x in xs:
                found = False
                for k in range(len(merged)):
                    if np.linalg.norm(x-merged[k])<merge_tol:
                        merged[k] = 0.5*(merged[k]+x)
                        found = True
                        break
                if not found:
                    merged.append(x)
            return merged

        seeds = make_seeds()

        xs_raw = []
        n_try  = 0
        for x0 in seeds:
            n_try += 1
            sol = solve_from_seed(x0)
            if not sol.success:
                continue
            x_star = sol.x
            if not np.all(np.isfinite(x_star)):
                continue
            if np.linalg.norm(g(x_star))>grad_tol:
                continue
            xs_raw.append(x_star)
            if max_solutions is not None and len(xs_raw)>=max_solutions:
                break

        xs = merge_solutions(xs_raw)

        stationary_points = []
        for x in xs:
            A = J(x)
            detA = float(np.linalg.det(A))
            trA  = float(np.trace(A))
            ferm = float(phi(x))
            gradn = float(np.linalg.norm(g(x)))
            if detA < 0:
                point_type = 'saddle'
            elif trA > 0:
                point_type = 'minimum'
            else:
                point_type = 'maximum'
            stationary_points.append(
                {
                    'x1_code': float(x[0]),
                    'x2_code': float(x[1]),
                    'detA': detA,
                    'fermat': ferm,
                    'grad': gradn,
                    'jacobian': A.tolist(),
                    'type': point_type,
                }
            )

        # sort by arrival time
        stationary_points.sort(key=lambda d: d['fermat'])

        return stationary_points




def _resolve_image(images, image_ref):
    """Return an image dict by index (int) or by type string ('minimum','saddle','maximum').

    When image_ref is a string, returns the first image whose 'type' matches.
    """
    if isinstance(image_ref, int):
        return images[image_ref]
    for img in images:
        if img.get('type') == image_ref:
            return img
    raise ValueError(
        f"No image of type '{image_ref}' found. "
        f"Available types: {[img.get('type') for img in images]}"
    )




class MicroLens:

    def __init__(self, macro: MacroLens, image_index='minimum', light_sub_mass_frac=1.e-10,
                 epsilon_mu=1.e-2, NF=5.0, NE=5.0, g_norm="fro", use_einstein_go=True,
                 R_sample_factor=2.0):
        """Light subhalo draw + GO/WO classification.

        Parameters
        ----------
        R_sample_factor : float, default 2.0
            Subhalos are drawn uniformly inside a disc of radius
            ``R_sample_factor * R_near`` around the image, where ``R_near``
            is the physical magnification/perturbation radius (Eq. 12/18,
            ``max[NF*R_F, R_PM, R_core]``). The expected count is scaled by
            ``R_sample_factor**2`` so the subhalo *surface density* is held
            fixed -- a larger factor just samples a wider disc at the same
            density. The default 2.0 reflects a convergence/R_near
            audit showing [R_near, ~2 R_near] carries fringe power
            comparable to the inner R_near (the eps_mu=1% GO-magnification
            threshold under-counts the WO fringe by ~30%), and R_max =
            2 R_near recovers most of it without over-counting the
            mass-sheet (image-position-shift) term. Set 1.0 to recover the
            legacy inner-only draw (e.g. the annulus-convergence diagnostic
            which assumes factor=1 is the inner shell).
        """
        self.macro          = macro
        self.image_index    = image_index
        self.use_einstein_go = use_einstein_go
        self.R_sample_factor = R_sample_factor

        self.rng  = self.macro.rng

        self.subs = self.draw_light_subhalos_near_image(
            image_index=image_index, light_sub_mass_frac=light_sub_mass_frac,
            epsilon_mu=epsilon_mu, NF=NF, NE=NE, g_norm=g_norm,
            use_einstein_go=use_einstein_go, R_sample_factor=R_sample_factor,
        )

        # Promotion bookkeeping (all-False: no sub is promoted in the
        # production WO/GO classification).
        n_sub = len(self.m_sub)
        self.is_promoted_sub = np.zeros(n_sub, dtype=bool)
        self.delta_x_predicted = np.zeros(n_sub, dtype=float)
        self.subs['is_promoted_sub'] = self.is_promoted_sub
        self.subs['delta_x_predicted'] = self.delta_x_predicted

        
    def draw_light_subhalos_near_image(self, image_index='minimum', light_sub_mass_frac=1.e-10,
                                       epsilon_mu=1.e-2, NF=5.0, NE=5.0, g_norm="fro",
                                       use_einstein_go=True, R_sample_factor=2.0):
        """Draw light subhalos near a *single* macro image/stationary point.

        This implements the discussion that the fractional magnification perturbation

            delta ln mu ~= - Tr(A0^{-1} delta A)

        implies an image-dependent amplification of the perturbation scale via ||A0^{-1}||.

        We therefore use an image-dependent perturbation radius

            R_PM(i; img) = sqrt( g_img * m_i / (pi * epsilon_mu * Sigma_cr) )

        where g_img is a scalar derived from the macro Jacobian A0 at that image.

        Parameters
        ----------
        image_index : int or str
            Index into self.images (output of MacroLens.find_stationary_points),
            or a type string: 'minimum', 'saddle', or 'maximum'.
        images_or_stationary : dict or (x1,x2) or None
            If provided, overrides image_index and uses this single stationary-point
            (either a dict with 'x1_code','x2_code' and optionally 'jacobian',
            or a coordinate pair).
        epsilon_mu, NF, NE, w_threshold : float
            Control the near-image selection radius and the GO/WO split.
        g_norm : {'fro','trace'}
            How to map A0^{-1} (2x2) to a scalar g_img.
            'fro'   -> Frobenius norm ||A0^{-1}||_F (default, robust bound).
            'trace' -> |Tr(A0^{-1})| (useful if deltaA ~ delta kappa * I).
        g_clip : float
            Safety cap for g_img near criticality.
        rng_seed : int or None
            Optional RNG seed (defaults to macro seed if None).

        Returns
        -------
        dict with keys:
          - 'subhalos': list of sampled subhalo dicts (each includes is_GO/is_WO)
          - 'image': dict with image/stationary metadata (x_code, A0, g_img)
          - 'R_near_m': array of R_near for each *catalog* entry after mass cut
          - 'R_near_code': same in code units
        """


        m0      = self.macro.sh_obs.m0
        rs0     = self.macro.sh_obs.rs0
        rhos0   = self.macro.sh_obs.rhos0
        rt0     = self.macro.sh_obs.ct0*rs0
        weight  = self.macro.sh_obs.weight

        M_host  = self.macro.M200
        m_hi    = self.macro.heavy_sub_mass_frac*M_host
        m_lo    = light_sub_mass_frac*M_host

        mass_filter  = (m0>=m_lo)*(m0<m_hi)
        m0           = m0[mass_filter]
        rs0          = rs0[mass_filter]
        rhos0        = rhos0[mass_filter]
        rt0          = rt0[mass_filter]
        weight       = weight[mass_filter]

        # --- Fresnel radius (use low end of band) ---
        R_F = np.sqrt(_sh.c*self.macro.d_eff/(2.*np.pi*self.macro.f_min))

        # --- Perturbation (magnification) radius with macro amplification ---
        # Old version (macro-agnostic):  sqrt(m/(pi eps Sigma_cr))
        # New version: include g_img ~ ||A0^{-1}||.

        img     = _resolve_image(self.macro.images, image_index)
        A0      = np.array(img['jacobian'])
        A0_inv  = np.linalg.inv(A0)
        if g_norm=='fro':
            g_img = np.linalg.norm(A0_inv,ord='fro')
        elif g_norm=='trace':
            g_img = abs(np.trace(A0_inv))
        else:
            raise ValueError("g_norm must be 'fro' or 'trace'")
        R_PM    = np.sqrt(g_img*m0/(np.pi*epsilon_mu*self.macro.Sigma_cr))

        # --- Core / truncation safety ---
        R_core_eff = np.minimum(NE*rs0,rt0)

        # --- near-image selection radius ---
        # R_near = physical magnification/perturbation radius (Eq. 12/18).
        # Subhalos are actually sampled out to R_sample = R_sample_factor *
        # R_near; the expected count below scales as R_sample**2 so the
        # subhalo surface density is independent of R_sample_factor.
        R_near   = np.maximum.reduce([NF*R_F*np.ones_like(m0),R_PM,R_core_eff])
        R_sample = R_sample_factor * R_near

        # --- sample positions uniformly in a disc around the chosen image ---
        # Use an in-call RNG for reproducibility.
        # Expected number of draws from each catalog entry using its weight.
        # Here we keep it simple: sample N ~ Poisson(sum weight) and pick entries by weight.

        x_img_code  = np.array([img['x1_code'], img['x2_code']])
        x_img_phys  = x_img_code*self.macro.xi0
        R_img       = np.linalg.norm(x_img_phys)
        
        Rvir      = self.macro.Rvir
        R_s       = self.macro.R_s
        # Local-cylinder expectation using n_sh(r) = (r^2 + r_s_host^2)^(-3/2)
        # Normalization over the virial *volume*: \int dV n_sh(r) 
        #L_img     = 2.*np.sqrt(Rvir**2-R_img**2)
        #V_cyl     = np.pi*R_near**2*L_img
        #n_local   = 1./(R_img**2+R_s**2)
        #print(np.sum(weight))
        zmax      = np.sqrt(Rvir**2-R_img**2)
        a2        = R_img**2+R_s**2
        I_z       = 2.*zmax/(a2*np.sqrt(zmax**2+a2)) # int dz (z^2+a^2)^{-3/2} from -zmax to zmax
        num_cyl   = np.pi*R_sample**2*I_z
        norm_vol  = 4.*np.pi*(np.log((Rvir+np.sqrt(Rvir**2+R_s**2))/R_s) \
                    -Rvir/np.sqrt(Rvir**2+R_s**2))
        weight    = weight*num_cyl/norm_vol
        #print(num_cyl/norm_vol)
        #print((R_img**2+R_s**2)**(-3./2.)/norm_vol,2.*zmax)
        #print(np.sum(weight))
        
        mu_tot        = np.sum(weight)
        N_light_subs  = self.rng.poisson(mu_tot)
        probs         = weight/np.sum(weight)
        idx           = self.rng.choice(len(m0),size=N_light_subs,p=probs)
        order         = np.argsort(m0[idx])[::-1]
        idx_sorted    = idx[order]
        
        self.m_sub     = m0[idx_sorted]
        self.rs_sub    = rs0[idx_sorted]
        self.rhos_sub  = rhos0[idx_sorted]
        self.rt_sub    = rt0[idx_sorted]
        # Per-sub R_near (physical and macro-code units).
        self.R_near_phys = R_near[idx_sorted]
        self.R_near_code = self.R_near_phys / self.macro.xi0

        u         = self.rng.random(N_light_subs)
        r_floor   = 1.e-6*self.rs_sub
        r_offset  = np.sqrt(u)*R_sample[idx_sorted]
        r_offset  = np.maximum(r_offset,r_floor)
        phi       = 2.*np.pi*self.rng.random(N_light_subs)

        self.x1_offset_sub  = r_offset*np.cos(phi)/self.macro.xi0
        self.x2_offset_sub  = r_offset*np.sin(phi)/self.macro.xi0
        self.x1_sub         = x_img_code[0]+self.x1_offset_sub
        self.x2_sub         = x_img_code[1]+self.x2_offset_sub
        
        self.w_sub     = 2.*np.pi*self.macro.f_min*self.rs_sub**2/(_sh.c*self.macro.d_eff)
        self.w_E_sub   = 4.*np.pi*_sh.G*self.m_sub*self.macro.f_min/_sh.c**3
        if use_einstein_go:
            self.is_GO_sub = (self.w_sub >= self.macro.w_th_GO) | (self.w_E_sub >= self.macro.w_th_GO)
        else:
            self.is_GO_sub = (self.w_sub >= self.macro.w_th_GO)
        self.is_WO_sub = ~self.is_GO_sub

        return {
            'm_sub'          : self.m_sub,
            'rs_sub'         : self.rs_sub,
            'rhos_sub'       : self.rhos_sub,
            'rt_sub'         : self.rt_sub,
            'x1_sub'         : self.x1_sub,
            'x2_sub'         : self.x2_sub,
            'x1_offset_sub'  : self.x1_offset_sub,
            'x2_offset_sub'  : self.x2_offset_sub,
            'R_near_code'    : self.R_near_code,
            'is_GO_sub'      : self.is_GO_sub,
            'is_WO_sub'      : self.is_WO_sub,
        }




class WaveOpticsMicroLens:
    
    def __init__(self, macro: MacroLens, micro: MicroLens, f0_Hz=3.0e-3,
                 truncated_nfw=True,
                 backend: str = "glow",
                 m_sub_min: float | None = None,
                 m_sub_max: float | None = None,
                 macro_method: str = "ext",
                 glow_interp_n: int | None = 800,
                 n_workers: int = 1):
        # ACTIVE production F(w) path = backend='glow'
        #   + macro_method='ext' (DEFAULT: the macro linearised at the
        #   image into Psi_Ext -- a pure-quadratic background. For the
        #   minimum ours==GLoW trivially (6.8e-8); for the saddle the open
        #   arc has no distant macro structure to run into, so every branch
        #   escapes cleanly.)
        #   + _inject_gsl_minimum_It (GSL true-I for the minimum) + Fw_FFT_C.
        # macro_method='psi_go' (OPTION, NOT the default): keeps the full
        #   realistic macro Psi_GO rescaled/rotated around the image
        #   (Method B). WARNING -- for the SADDLE this background carries
        #   the distant cluster centre (host NFW + BCG SIS, ~hundreds of
        #   xi0 away); the large-R_cut open +s (lam_pos) arc runs INTO it
        #   and the whole lam_pos branch then fails to escape (ok=False, a
        #   contour-topology breakdown, not a tracer bug). The ext
        #   linearisation has no such distant structure and is clean. The
        #   psi_go vs ext envelope differ by <~1% (GLoW-cross-checked); use
        #   psi_go only for deliberate realistic-macro studies.
        if backend != "glow":
            raise ValueError(f"backend must be 'glow', got {backend!r}")
        if macro_method not in ("ext", "psi_go"):
            raise ValueError(
                f"macro_method must be 'ext' or 'psi_go', got {macro_method!r}. "
                f"'ext' (DEFAULT) linearises the macro at the image via "
                f"Psi_Ext (pure-quadratic; clean for both minimum and "
                f"saddle); 'psi_go' (OPTION) keeps the full realistic macro "
                f"Psi_GO -- WARNING: it makes the saddle +s/lam_pos branch "
                f"fail to escape at large R_cut (the open arc reaches the "
                f"distant cluster centre). See compute_wo_realization."
            )
        self.backend = backend
        self.macro_method = macro_method
        self.glow_interp_n = glow_interp_n
        self.n_workers = int(n_workers)
        self.m_sub_min = m_sub_min
        self.m_sub_max = m_sub_max
        self.macro = macro
        self.micro = micro
        
        keys = micro.subs.keys() & macro.subs.keys()
        self.subs_all = {
            k: np.concatenate([macro.subs[k],micro.subs[k]]) for k in keys
        }
        mask_GO = self.subs_all['is_GO_sub']
        mask_WO = self.subs_all['is_WO_sub']
        
        if self.macro.is_GO_host:
            self.subs_GO = {k: self.subs_all[k][mask_GO] for k in keys}
            self.subs_WO = {k: self.subs_all[k][mask_WO] for k in keys}
        else:
            raise ValueError("Host lens is not in GO regime; WO treatment not implemented.")
        
        self.Psi_GO = self.macro.build_lens(subs=self.subs_GO, truncated_nfw=truncated_nfw)
        self.images = self.macro.find_stationary_points(Psi=self.Psi_GO)
        
        if len(self.images)!=len(self.macro.images):
            raise ValueError("Number of images in GO lens model does not match macro model.")
        
        self.f0      = f0_Hz*_sh.Hz
        self.t0      = 1./(2.*np.pi*self.f0)
        M_Lz         = self.t0*_sh.c**3/(4.*_sh.G)
        self.xi0_WO  = np.sqrt(4.*_sh.G*M_Lz*self.macro.d_eff/_sh.c**2)
        
        #self.xi0_WO = np.max(self.subs_WO['rs_sub'])/1000
        
        self.m_sub_WO     = self.subs_WO['m_sub']
        self.rs_sub_WO    = self.subs_WO['rs_sub']
        self.rhos_sub_WO  = self.subs_WO['rhos_sub']
        self.rt_sub_WO    = self.subs_WO['rt_sub']
        self.x1_sub_WO    = self.subs_WO['x1_offset_sub']*self.macro.xi0/self.xi0_WO
        self.x2_sub_WO    = self.subs_WO['x2_offset_sub']*self.macro.xi0/self.xi0_WO
        
        self.img    = _resolve_image(self.images, micro.image_index)
        self.f_min  = self.macro.f_min
        self.f_max  = self.macro.f_max

        if self.macro_method == "ext":
            # Method A (default): macro -> Psi_Ext linearization at image,
            # WO subs placed in image-centered WO frame, source at y=0.
            self.Psi_WO = self.build_lens(
                subs=self.subs_WO, img=self.img, xi0=self.xi0_WO,
                truncated_nfw=truncated_nfw,
                m_sub_min=self.m_sub_min, m_sub_max=self.m_sub_max,
            )
            self.y_WO = 0.0
            self.theta_WO = 0.0
        else:
            # Method B: keep full Psi_GO, rescale/rotate around the image.
            self.Psi_WO, self.y_WO, self.theta_WO = self._build_lens_psigo(
                subs=self.subs_WO, img=self.img, xi0=self.xi0_WO,
                truncated_nfw=truncated_nfw,
                m_sub_min=self.m_sub_min, m_sub_max=self.m_sub_max,
            )
        # The GLoW It/Fw engine is built and used ONLY for the MINIMUM
        # (min_method='glow': our GSL true-I(tau) is injected into GLoW's
        # It_SingleContour grid, then Fw_FFT_C). The SADDLE/MAXIMUM I(tau)
        # cannot be built by GLoW (multi-image topology) and is never used
        # here -- their F(w) is computed entirely by our own contour trace
        # (compute_saddle_fw_clean). A saddle/maximum wave is constructed
        # only for its WO-frame geometry (via build_wo_frame_ext), so the
        # GLoW It/Fw build is skipped for it (no GLoW It engine is needed).
        if self.img.get("type", "minimum") == "minimum":
            It_H_obj, It_L_obj = self.build_It(Psi=self.Psi_WO, y=self.y_WO)
            # Replace GLoW's forced-single-contour I(tau) with the
            # validated GSL adaptive-error-controlled trace before the
            # (snapshotting) Fw_FFT_C. Validated to machine precision vs
            # GLoW for Psi_Ext (10-seed) and as the true I vs the converged
            # contour-free area method for the realistic Psi_GO+subs (GLoW
            # forceMin itself ~0.6% low). TWO bands (H high-w / L low-w).
            self._inject_gsl_minimum_It(It_H_obj, It_L_obj)
            Fw_H_obj, Fw_L_obj = self.build_Fw(It_H_obj=It_H_obj,
                                               It_L_obj=It_L_obj)
            # Read the inject-overwritten I(tau) grids by attribute (do NOT
            # call compute_grid() -- it re-runs from scratch and discards
            # the injected true-I).
            self.t_H, self.It_H = (np.asarray(It_H_obj.t_grid),
                                   np.asarray(It_H_obj.It_grid))
            self.t_L, self.It_L = (np.asarray(It_L_obj.t_grid),
                                   np.asarray(It_L_obj.It_grid))
            self.w_H, self.Fw_H, _ = Fw_H_obj.compute()
            self.w_L, self.Fw_L, _ = Fw_L_obj.compute()
            self.w_L = self.w_L[1:-1]
            self.Fw_L = self.Fw_L[1:-1]
            # DEPRECATED back-compat aliases: the low-w band was
            # historically named 'M'; keep .Fw_M/.w_M/.It_M/.t_M pointing
            # at the low band so old readers do not break.
            self.t_M, self.It_M = self.t_L, self.It_L
            self.w_M, self.Fw_M = self.w_L, self.Fw_L


    def build_lens(self, subs, img, xi0, ext=True, truncated_nfw=True, 
                   m_sub_min=None, m_sub_max=None):
        
        # Construct psi_in to pass to GLoW.
        # GLoW integrates exp[i w ( 0.5|u-y|^2 - psi_in(u) )].  We want
        #   exp[i w ( 0.5 u^T A u - psi_WO(u) )]  with y=0.
        # Therefore choose
        #   psi_in(u) = 0.5 u^T (I - A) u + psi_WO(u).
        # Here A is the macro+GO Jacobian at the image: A = I - Hess(psi_macro+GO).

        lenses = []
        
        if ext:
            A_img        = img["jacobian"]
            Hessian      = np.eye(2)-A_img
            kappa_ext    = (Hessian[0,0]+Hessian[1,1])/2.
            gamma1_ext   = (Hessian[0,0]-Hessian[1,1])/2.
            gamma2_ext   = Hessian[0,1]
        
            lenses.append(Psi_Ext(
                p_phys = {
                    'kappa'  : kappa_ext,
                    'gamma1' : gamma1_ext,
                    'gamma2' : gamma2_ext,
                }
            ))
        
        if (m_sub_min is not None) or (m_sub_max is not None):
            m = subs['m_sub']
            keep = np.ones_like(m,dtype=bool)
            if m_sub_min is not None:
                keep &= (m>=m_sub_min)
            if m_sub_max is not None:
                keep &= (m<=m_sub_max)
            subs = {k: subs[k][keep] for k in subs.keys()}
            
        rs_sub       = subs['rs_sub']
        rhos_sub     = subs['rhos_sub']
        rt_sub       = subs['rt_sub']
        x1_sub       = subs['x1_offset_sub']*self.macro.xi0/xi0
        x2_sub       = subs['x2_offset_sub']*self.macro.xi0/xi0
        kappa_s_sub  = rhos_sub*rs_sub/self.macro.Sigma_cr
        xs_sub       = rs_sub/xi0
        xt_sub       = rt_sub/xi0 
        
        def _kappa_nfw(u):
            if u < 1.0:
                return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(1.0-u*u)*np.arctanh(np.sqrt((1.0-u)/(1.0+u))))
            elif u > 1.0:
                return 1.0/(u*u-1.0)*(1.0-2.0/np.sqrt(u*u-1.0)*np.arctan(np.sqrt((u-1.0)/(1.0+u))))
            else:
                return 1.0/3.0
            
        for i in np.arange(len(rs_sub)):

            lenses.extend(_sub_lens_components(
                kappa_s_sub[i], xs_sub[i], xt_sub[i],
                rt_sub[i] / rs_sub[i], x1_sub[i], x2_sub[i],
                truncated_nfw, self.macro.sub_profile, _kappa_nfw))

        Psi = CombinedLens(p_phys={'lenses': lenses})

        return Psi


    def _build_lens_psigo(self, subs, img, xi0, truncated_nfw=True,
                          m_sub_min=None, m_sub_max=None):
        """Method B: build the WO-frame lens from the full macro Psi_GO.

        Unlike ``build_lens`` (Method A, which linearises the macro through
        Psi_Ext), this keeps every macro component (host NFW + BCG + heavy
        subhalos) and rescales it around the chosen image:

          x = u_image + beta * x_W,        beta = xi0_WO / xi0_macro

        The rescaling rules are:
          NFW : psi0 -> psi0 / beta^2,  xs -> xs / beta
          SIS : psi0 -> psi0 / beta
          (off)center -> (xc - u_image) / beta, then rotated by -theta so the
          gradient at the image points along +x1 in the WO frame.

        Returns (Psi_WO, y_W, theta), where the WO-frame source is at
        y_W = -|grad psi_macro(u_image)| / beta on the +x1 axis (set as a
        scalar; GLoW assumes y along +x1).
        """
        macro   = self.macro
        u_image = (img["x1_code"], img["x2_code"])
        beta    = xi0 / macro.xi0

        # Full macro Psi_GO including GO subs (built once in __init__).
        # WO subs are added later in this method in the image-centered WO frame.
        psi_GO = self.Psi_GO
        grad   = psi_GO.dpsi_vec(u_image[0], u_image[1])
        gx, gy = float(grad[0]), float(grad[1])
        grad_mag = float(np.hypot(gx, gy))
        theta    = float(np.arctan2(gy, gx))
        cos_t, sin_t = np.cos(-theta), np.sin(-theta)

        def _rot(x1, x2):
            return (cos_t*x1 - sin_t*x2, sin_t*x1 + cos_t*x2)

        # NFW kernel ratio used for truncated-NFW: alpha = kappa(rt/rs)/kappa(1)
        def _kappa_nfw(u):
            if u < 1.0:
                return 1./(u*u - 1.) * (
                    1. - 2./np.sqrt(1. - u*u)
                    * np.arctanh(np.sqrt((1. - u)/(1. + u))))
            elif u > 1.0:
                return 1./(u*u - 1.) * (
                    1. - 2./np.sqrt(u*u - 1.)
                    * np.arctan(np.sqrt((u - 1.)/(1. + u))))
            else:
                return 1./3.

        lenses = []

        def _walk_macro(L):
            cls = type(L).__name__
            if cls == "CombinedLens":
                for sub_lens in L.p_phys["lenses"]:
                    _walk_macro(sub_lens)
                return
            p = L.p_phys
            if cls == "Psi_NFW":
                xc = ((0.0 - u_image[0])/beta, (0.0 - u_image[1])/beta)
                xc_r = _rot(*xc)
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        "psi0": float(p["psi0"]) / beta**2,
                        "xs":   float(p["xs"])   / beta,
                        "xc1":  xc_r[0], "xc2": xc_r[1],
                    },
                    p_prec={"eps_soft": 1.e-15},
                ))
            elif cls == "Psi_offcenterNFW":
                xc = ((float(p["xc1"]) - u_image[0])/beta,
                      (float(p["xc2"]) - u_image[1])/beta)
                xc_r = _rot(*xc)
                lenses.append(Psi_offcenterNFW(
                    p_phys={
                        "psi0": float(p["psi0"]) / beta**2,
                        "xs":   float(p["xs"])   / beta,
                        "xc1":  xc_r[0], "xc2": xc_r[1],
                    },
                    p_prec={"eps_soft": 1.e-15},
                ))
            elif cls == "Psi_offcenter_tNFW":
                xc = ((float(p["xc1"]) - u_image[0])/beta,
                      (float(p["xc2"]) - u_image[1])/beta)
                xc_r = _rot(*xc)
                lenses.append(Psi_offcenter_tNFW(
                    p_phys={
                        "psi0": float(p["psi0"]) / beta**2,
                        "xs":   float(p["xs"])   / beta,
                        "rt":   float(p["rt"])   / beta,
                        "xc1":  xc_r[0], "xc2": xc_r[1],
                    },
                    p_prec={"eps_soft": 1.e-15},
                ))
            elif cls == "Psi_SIS":
                xc = ((0.0 - u_image[0])/beta, (0.0 - u_image[1])/beta)
                xc_r = _rot(*xc)
                lenses.append(Psi_offcenterSIS(
                    p_phys={
                        "psi0": float(p["psi0"]) / beta,
                        "xc1":  xc_r[0], "xc2": xc_r[1],
                    },
                ))
            elif cls == "Psi_offcenterSIS":
                xc = ((float(p["xc1"]) - u_image[0])/beta,
                      (float(p["xc2"]) - u_image[1])/beta)
                xc_r = _rot(*xc)
                lenses.append(Psi_offcenterSIS(
                    p_phys={
                        "psi0": float(p["psi0"]) / beta,
                        "xc1":  xc_r[0], "xc2": xc_r[1],
                    },
                ))
            else:
                raise NotImplementedError(
                    f"_build_lens_psigo: unsupported macro component {cls!r}. "
                    f"Add a rescaling rule for it."
                )

        _walk_macro(psi_GO)

        # WO subs: apply mass filter, then rescale to xi0_WO and rotate by -theta.
        if (m_sub_min is not None) or (m_sub_max is not None):
            m = subs['m_sub']
            keep = np.ones_like(m, dtype=bool)
            if m_sub_min is not None: keep &= (m >= m_sub_min)
            if m_sub_max is not None: keep &= (m <= m_sub_max)
            subs = {k: subs[k][keep] for k in subs.keys()}

        rs_sub  = subs['rs_sub']
        rhos    = subs['rhos_sub']
        rt_sub  = subs['rt_sub']
        # subs offsets stored in macro xi0 units -> convert to xi0_WO units.
        x1_sub  = subs['x1_offset_sub'] * macro.xi0 / xi0
        x2_sub  = subs['x2_offset_sub'] * macro.xi0 / xi0
        kappa_s = rhos * rs_sub / macro.Sigma_cr
        xs_sub  = rs_sub / xi0
        xt_sub  = rt_sub / xi0
        # Rotate sub positions by -theta to align with the WO frame.
        x1_rot = cos_t * x1_sub - sin_t * x2_sub
        x2_rot = sin_t * x1_sub + cos_t * x2_sub

        for i in range(len(rs_sub)):
            lenses.extend(_sub_lens_components(
                float(kappa_s[i]), float(xs_sub[i]), float(xt_sub[i]),
                float(rt_sub[i] / rs_sub[i]),
                float(x1_rot[i]), float(x2_rot[i]),
                truncated_nfw, self.macro.sub_profile, _kappa_nfw))

        Psi = CombinedLens(p_phys={"lenses": lenses})
        # Source position in WO frame: |grad psi_macro(u_image)| / beta on +x1.
        # GLoW takes y as a scalar (source on +x1 axis); negative values are
        # accepted along the same axis. Sign convention chosen so the macro
        # image sits at x_W = 0 with the rotated frame's +x1 toward the source.
        y_W = -grad_mag / beta
        return Psi, y_W, theta


    def build_It(self, Psi, y=0.0):
        """Build the two-band time-domain engines (H/L) for the given lens.

        Dispatch (MINIMUM-only):
               - 'minimum'        -> It_SingleContour_C
                   (macro_method='psi_go', a non-default OPTION, uses the
                    _It_SingleContour_C_forceMin variant below)
               - 'saddle'/'maximum' -> NOT built here. GLoW cannot build
                    their I(tau) (multi-image topology) and it is never
                    needed; their F(w) is computed by compute_saddle_fw_clean.
                    build_It raises NotImplementedError for them.

        (macro_method='ext' (DEFAULT) is the image-linearised pure-
        quadratic Psi_Ext background, clean for both images; 'psi_go'
        (OPTION) is the realistic full-macro path -- see the
        WaveOpticsMicroLens.__init__ warning about the saddle.)

        Returns (It_H_obj, It_L_obj) -- TWO bands; the old 3rd band
        (tmax=1e6, structurally NaN for the WO minimum) is abolished.
        """
        img_type = self.img.get("type", "minimum")

        # build_It is MINIMUM-only. The saddle/maximum
        # I(tau) cannot be built by GLoW (multi-image topology) and is never
        # needed here (their F(w) is computed by compute_saddle_fw_clean), so
        # no GLoW It engine is built for them.
        if img_type != "minimum":
            raise NotImplementedError(
                f"build_It is minimum-only; image_type={img_type!r} F(w) is "
                f"computed by compute_saddle_fw_clean, not a GLoW It engine."
            )
        # For macro_method='psi_go', the rescaled WO frame keeps the macro
        # saddle/cusp critical points at |x_W| ~ 1/beta. They are irrelevant
        # to the minimum's local contour but trip up the standard finder, so
        # force a single-image computation around the WO-frame minimum at (0,0).
        # Skip-grid variants: build only the tau-grid scaffolding and let the
        # GSL true-I inject fill It_grid (GLoW's own dense I(tau) would be
        # discarded by the inject anyway -- see _ItSkipDenseGridMixin).
        if getattr(self, 'macro_method', 'ext') == 'psi_go':
            It_cls = _It_SingleContour_C_forceMin_skipgrid
        else:
            It_cls = _It_SingleContour_C_skipgrid

        # TWO bands (the old 3rd band, tmax=1e6, was structurally
        # NaN for the WO minimum and is removed):
        #   It_H : high-w band  (tmax=1e2, linear)
        #   It_L : low-w  band  (tmax=1e4, log; == the old 'M' band)
        It_H_obj = It_cls(
            Psi, y=y,
            p_prec={
                "tmin":     1e-4,
                "tmax":     1e2,
                "Nt":       20000,
                "sampling": "linear",
            }
        )

        It_L_obj = It_cls(
            Psi, y=y,
            p_prec={
                "tmin":     1e-4,
                "tmax":     1e4,
                "Nt":       40000,
                "sampling": "log",
            }
        )

        return It_H_obj, It_L_obj


    def build_Fw(self, It_H_obj, It_L_obj):
        """Build and cache the Fw engines for given It objects.

        TWO bands, with the dimensionless-w range DERIVED from the
        physical LISA band and f0 (no longer hard-coded): since the
        WO frame uses w = f / f0 (xi0_WO chosen so the lens time
        scale = 1/(2 pi f0)), the requested f in [f_Hz_min, f_Hz_max]
        maps to w in [f_min/f0, f_max/f0].  Split at w_split:
          Fw_L : low-w  band  w in [f_min/f0, w_split]   (It_L)
          Fw_H : high-w band  w in [w_split,  f_max/f0]   (It_H)
        At the default f0=3 mHz with LISA [1e-4,0.1] Hz this is
        w in [0.033, 33.3] (the old hard-coded wmax=10 truncated the
        LISA high end at f~0.03 Hz -- now corrected).

        Uses Fw_FFT_C.  Returns (Fw_H, Fw_L).
        """
        w_lo = float(self.f_min) / float(self.f0)   # = f_Hz_min/f0_Hz
        w_hi = float(self.f_max) / float(self.f0)   # = f_Hz_max/f0_Hz
        w_split = 0.3
        w_split = min(max(w_split, w_lo * 1.001), w_hi * 0.999)

        def _robust_fft(It_obj, wmin, wmax):
            """Fw_FFT_C with a reg_stage=1 fallback. GLoW's C 'multigrid' FFT can
            return an ALL-NaN band with the default reg_stage=2 for certain (fully
            finite) I(tau) -- seen in seeds 127/131 of the 1e-10 2*R_near run,
            where one band's Fw_grid came out entirely non-finite while I(tau),
            p_crits and the regularised grid were all healthy. reg_stage=1 is
            robust and was validated to match reg_stage=2 to <=2e-8 (max rel) on
            good seeds, so this fallback never changes a seed that already works.
            """
            base = {"wmin": wmin, "wmax": wmax, "FFT method": "multigrid",
                    "window_transition": 1.5}
            fw = Fw_FFT_C(It_obj, {**base, "reg_stage": 2})
            if not np.all(np.isfinite(np.asarray(fw.Fw_grid))):
                fw = Fw_FFT_C(It_obj, {**base, "reg_stage": 1})
            return fw

        Fw_H = _robust_fft(It_H_obj, w_split, w_hi)
        Fw_L = _robust_fft(It_L_obj, w_lo, w_split)
        return Fw_H, Fw_L

    def _inject_gsl_minimum_It(self, *It_objs):
        """Replace each GLoW It object's I(tau) grid with the
        validated GSL adaptive-error-controlled trace, in place,
        for a MINIMUM image only.

        GLoW's ``_It_SingleContour_C_forceMin`` forces a single
        contour about a single forced minimum; for the realistic
        anharmonic Psi_GO macro + WO sub cloud it under-counts the
        sub-perturbed contour by ~0.5-0.9% (shown wrong vs a
        converged contour-free area method). Our GSL integrator
        (sazanami_lib, ported from GLoW's own
        single_contour ODE with embedded error control) is the true
        I (machine precision vs GLoW for Psi_Ext, ~1e-4 vs the area
        method for Psi_GO+subs). It objects are eager (t_grid/I0/
        p_crits populated at build_It); Fw_FFT_C snapshots It_grid at
        construction, so this MUST run between build_It and build_Fw.
        Minimum-only (the saddle/maximum never build a GLoW It engine).
        Per-point GLoW fallback on a failed trace point.
        """
        if self.backend != "glow":
            return
        if (self.img.get("type") or "minimum") != "minimum":
            return
        # tNFW (sub_profile='tnfw') IS supported by the GSL tracer:
        # wo_trace_c emits a native type-5 component whose closed form
        # is byte-for-byte the SAME as the GLoW Psi_offcenter_tNFW
        # lens, so this stays a valid SAME-lens override (the GSL
        # trace integrates the identical potential GLoW does) and
        # delivers the validated true I(tau) for tNFW too.
        from sazanami_lib import solver_rigorous as _SR
        from sazanami_lib.contour_tracer import (
            TracerOptions as _TO)
        img = _SR.refine_wo_image(self.Psi_WO, self.y_WO,
                                  (0.0, 0.0), "minimum")
        opts = _TO(ds_max=5e-2, R_outer=1e9, max_steps=250_000,
                   safety=0.2, curv_factor=0.15)
        n_interp = getattr(self, "glow_interp_n", 800)
        n_workers = max(1, int(getattr(self, "n_workers", 1)))
        from scipy.interpolate import PchipInterpolator as _Pchip

        # A minimum's I(tau) is one smooth function of tau, so we trace it on a
        # coarse geomspace subset (glow_interp_n points per band, UNION'd over
        # the bands -> a single parallel pass) and PCHIP onto each band's dense
        # t-grid. ~40x fewer contours, ~1e-8 in |F(w)| vs the full-grid trace
        # (validated, run_min_glowfast_verify). glow_interp_n=None traces every
        # grid point. The trace is parallelised across n_workers processes (the
        # tau points are independent; each is traced identically to the serial
        # path -> bit-identical values). Failed points are DROPPED (no GLoW
        # fallback -- the dense GLoW I(tau) is no longer computed).
        grids = [np.asarray(It.t_grid, dtype=float) for It in It_objs]
        samples = []
        for t in grids:
            if t.size == 0:
                continue
            if (n_interp is not None and t.size > int(n_interp)
                    and np.all(t > 0.0)):
                tt = np.geomspace(t.min(), t.max(), int(n_interp))
                samples.append(t[np.unique(np.clip(
                    np.searchsorted(t, tt), 0, t.size - 1))])
            else:
                samples.append(t)
        if not samples:
            return
        ts_eval = np.unique(np.concatenate(samples))

        if n_workers > 1 and ts_eval.size > 1:
            I_arr, ok_arr = _SR._parallel_trace(
                "min", self.Psi_WO, self.y_WO, img, ts_eval,
                None, None, opts, n_workers=n_workers,
                max_steps_cap=250_000)
            ok_arr = np.asarray(ok_arr, bool) & np.isfinite(I_arr)
        else:
            I_arr = np.full(ts_eval.size, np.nan, dtype=float)
            ok_arr = np.zeros(ts_eval.size, dtype=bool)
            for i, ti in enumerate(ts_eval):
                v, ok = _SR._min_trace_single(
                    self.Psi_WO, self.y_WO, img, float(ti),
                    None, None, opts, 250_000)
                if ok and np.isfinite(v):
                    I_arr[i] = v
                    ok_arr[i] = True

        if int(ok_arr.sum()) < 2:
            raise RuntimeError(
                "minimum GSL true-I trace failed at %d/%d points; "
                "cannot fill It_grid"
                % (int(ok_arr.size - ok_arr.sum()), int(ok_arr.size)))
        pchip = _Pchip(ts_eval[ok_arr], I_arr[ok_arr])
        for It, t in zip(It_objs, grids):
            if t.size:
                It.It_grid = pchip(t)


def _apply_mass_cut(micro, m_sub_min, m_sub_max):
    """Drop sub-halos outside ``[m_sub_min, m_sub_max]`` from ``micro.subs``
    (masses in the internal Msun-scaled units, same as ``light_sub_mass_frac *
    M200``). This restricts the integrand to the selected mass range for BOTH
    images (the minimum AND the saddle), since both build their WO frame from
    ``micro.subs``. Use for within-realization mass-range contribution studies
    -- e.g. take a 1e-10 catalog and raise it to a 1e-8 floor by
    ``m_sub_min = 1e-8 * macro.M200``. No-op if both bounds are None. The drawn
    catalog is deterministic in the macro rng_seed, so seed + cut is
    reproducible.

    NOTE: ``WaveOpticsMicroLens(m_sub_min=...)`` only filters the MINIMUM's
    Psi_WO; the saddle frame (``build_wo_frame_ext``) reads the unfiltered
    ``subs_WO``. Cutting ``micro.subs`` upfront here is what makes the cut
    apply consistently to both.
    """
    if m_sub_min is None and m_sub_max is None:
        return
    m = np.asarray(micro.subs["m_sub"], dtype=float)
    n = m.size
    keep = np.ones(n, dtype=bool)
    if m_sub_min is not None:
        keep &= (m >= float(m_sub_min))
    if m_sub_max is not None:
        keep &= (m <= float(m_sub_max))
    if keep.all():
        return
    micro.subs = {
        k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v)
        for k, v in micro.subs.items()
    }


def compute_wo_realization(macro: MacroLens, *,
                           images=("minimum", "saddle"),
                           macro_method: str = "ext",
                           f0_Hz: float = 3.0e-3,
                           light_sub_mass_frac: float = 1.0e-10,
                           R_sample_factor: float = 2.0,
                           use_einstein_go: bool = True,
                           m_sub_min: float | None = None,
                           m_sub_max: float | None = None,
                           truncated_nfw: bool = True,
                           min_method: str = "glow",
                           min_s_hi: float = 1000.0,
                           min_n_s: int = 400,
                           glow_interp_n: int | None = 800,
                           n_w: int = 200,
                           w_grid=None,
                           n_workers: int = 1,
                           saddle_overrides: dict | None = None,
                           min_overrides: dict | None = None,
                           verbose: bool = False) -> dict:
    """Per-image wave-optics amplification factor ``F(w)`` for ONE macro
    realization, for the requested image(s) -- the production driver.

    I(tau) is ALWAYS our own GSL trace.
      * ``minimum`` (``min_method='glow'``, DEFAULT): GSL true-I(tau)
        injected into GLoW's dense It grid -> ``Fw_FFT_C``. Now fast:
        ``_inject_gsl_minimum_It`` traces only ``glow_interp_n`` (~800)
        coarse points and PCHIP-interpolates onto the dense grid, since
        the minimum's I(tau) is smooth -- reproduces the full dense-grid
        trace to ~1e-8 in |F(w)| (run_min_glowfast_verify, 3 seeds) at
        ~40x fewer contours. ``glow_interp_n=None`` restores the exact
        full-grid trace. ``min_method='bespoke'`` instead uses the
        analytic Filon/log-tail transform (``compute_minimum_fw_wo``,
        ``min_s_hi``/``min_n_s``); it is faster still but ~1% off GLoW
        (a different transform, not the dense-grid FFT).
      * ``saddle``: GSL true-I(tau) + the bespoke CLEAN transform
        (``compute_saddle_fw_clean`` = common macro template + R_cut
        patch-cusp apodisation + C0 joint tail) -> numerical-fringe-free,
        GLoW-consistent (<=~1%).

    The light (low-mass) sub-halo cloud is drawn INDEPENDENTLY near each
    requested image (separate ``MicroLens`` per image). The macro
    background is the image-linearised pure-quadratic ``Psi_Ext`` by
    default (``macro_method='ext'``): it is clean for BOTH images -- the
    minimum reproduces GLoW trivially, and the saddle's open arcs escape
    at any R_cut. ``macro_method='psi_go'`` (OPTION) keeps the full
    realistic ``Psi_GO`` rescaled around the image; WARNING -- for the
    SADDLE the psi_go background carries the distant cluster centre and
    the large-R_cut +s (lam_pos) arc runs into it, so the whole lam_pos
    branch fails to escape (ok=False). The psi_go vs ext envelope differ
    by <~1% (GLoW-cross-checked); use psi_go only for deliberate
    realistic-macro studies.

    Parameters
    ----------
    images : str or iterable of {'minimum', 'saddle'}
        Which image(s) to compute -- one, the other, or BOTH in one call.
    min_method : {'glow','bespoke'}
        Minimum F(w) engine. 'glow' (default) = GSL true-I injected into
        the dense GLoW grid + Fw_FFT_C, accelerated via coarse-trace +
        PCHIP (``glow_interp_n``); 'bespoke' = analytic Filon transform.
    glow_interp_n : int or None, default 800
        For min_method='glow': trace only this many coarse I(tau) points
        and PCHIP-interpolate onto GLoW's dense grid (~1e-8 vs the full
        trace). None = trace every dense-grid point (exact, ~40x slower).
    min_s_hi, min_n_s : bespoke-minimum trace window / point count.
    n_w, w_grid : the shared band w-grid for the bespoke images
        (default ``geomspace(f_min/f0, f_max/f0, n_w)``; override w_grid).
    saddle_overrides, min_overrides : extra kwargs forwarded to
        ``compute_saddle_fw_clean`` / ``compute_minimum_fw_wo``.

    Returns
    -------
    dict mapping image_type -> result.
    The GLoW minimum (min_method='glow', DEFAULT) returns:
      {'kind','method'('glow'),'wave','w_H','Fw_H','w_L','Fw_L','w','Fw'}.
    Bespoke images (min_method='bespoke', and the saddle) return:
      {'kind', 'method'('bespoke'), 'res', 'w', 'F_full', 'F_GO',
       'envelope'(|F_full|/|F_GO|), 'n_wo_subs'}.
    """
    valid = {"minimum", "saddle"}
    if isinstance(images, str):
        images = (images,)
    images = tuple(images)
    bad = set(images) - valid
    if bad:
        raise ValueError(f"images must be a subset of {valid}, got {bad}")
    if macro_method not in ("psi_go", "ext"):
        raise ValueError("macro_method must be 'psi_go' or 'ext'")
    if min_method not in ("bespoke", "glow"):
        raise ValueError("min_method must be 'bespoke' or 'glow'")

    from sazanami_lib.wo_frame import (
        build_wo_frame, build_wo_frame_ext)
    from sazanami_lib.solver_rigorous import (
        compute_saddle_fw_clean, compute_minimum_fw_wo)

    f0 = f0_Hz * _sh.Hz
    w_lo = float(macro.f_min) / f0
    w_hi = float(macro.f_max) / f0
    if w_grid is not None:
        w_band = np.asarray(w_grid, dtype=float)
    else:
        w_band = np.geomspace(w_lo, w_hi, int(n_w))

    def _frame(image_type, micro):
        if macro_method == "psi_go":
            return build_wo_frame(macro, micro, f0_Hz=f0_Hz,
                                  image_type=image_type,
                                  truncated_nfw=truncated_nfw)
        return build_wo_frame_ext(macro, micro, f0_Hz=f0_Hz,
                                  image_type=image_type,
                                  truncated_nfw=truncated_nfw)

    out: dict = {}
    for img_type in images:
        micro = MicroLens(
            macro=macro, image_index=img_type,
            light_sub_mass_frac=light_sub_mass_frac,
            R_sample_factor=R_sample_factor,
            use_einstein_go=use_einstein_go)
        # Mass-range selection (applies to BOTH minimum and saddle).
        _apply_mass_cut(micro, m_sub_min, m_sub_max)

        if img_type == "minimum" and min_method == "glow":
            wave = WaveOpticsMicroLens(
                macro=macro, micro=micro, f0_Hz=f0_Hz,
                truncated_nfw=truncated_nfw, backend="glow",
                m_sub_min=m_sub_min, m_sub_max=m_sub_max,
                macro_method=macro_method, glow_interp_n=glow_interp_n,
                n_workers=n_workers)
            w = np.concatenate([np.asarray(wave.w_L), np.asarray(wave.w_H)])
            Fw = np.concatenate([np.asarray(wave.Fw_L),
                                 np.asarray(wave.Fw_H)])
            order = np.argsort(w)
            out["minimum"] = dict(
                kind="minimum", method="glow", wave=wave, micro=micro,
                w_H=wave.w_H, Fw_H=wave.Fw_H,
                w_L=wave.w_L, Fw_L=wave.Fw_L,
                w=w[order], Fw=Fw[order])
            continue

        wo = _frame(img_type, micro)
        if img_type == "minimum":  # bespoke (default)
            kw = dict(s_lo=1e-3, s_hi=float(min_s_hi), n_s=int(min_n_s),
                      n_workers=n_workers, tail_correct=True,
                      verbose=verbose)
            kw.update(min_overrides or {})
            res = compute_minimum_fw_wo(wo, w_band, **kw)
        else:  # saddle (bespoke CLEAN)
            kw = dict(n_workers=n_workers, verbose=verbose)
            kw.update(saddle_overrides or {})
            res = compute_saddle_fw_clean(wo, w_band, **kw)
        F_full = res.F_full if img_type == "minimum" else res.F_sad_full
        F_GO = res.F_GO if img_type == "minimum" else res.F_GO_sad
        out[img_type] = dict(
            kind=img_type, method="bespoke", res=res, w=w_band, micro=micro,
            F_full=F_full, F_GO=F_GO,
            envelope=np.abs(F_full) / np.abs(F_GO),
            n_wo_subs=int(wo.n_wo_subs))
    return out

