# Reproducibility recipe — adding the native **tNFW (n=1)** lens to GLoW

**Purpose.** Hand this file to a fresh agent (Claude or any AI) so
it can reproduce, byte-for-byte, the addition of a native
truncated-NFW (`tNFW`, n=1 Baltz–Marshall–Oguri 2009 ==
`lenstronomy` `TNFW`) lens to the vendored GLoW source and
reinstall it into your Python environment that has GLoW installed.

> **GLoW version.** This recipe is written and verified against **GLoW v0.1**
> (the `glow` distribution reports `Version: 0.1`; GPL-3.0; upstream
> <https://github.com/miguelzuma/glow_public>). The change is *purely additive*
> and assumes the v0.1 source layout (the five files in Section 3). A later
> GLoW release may relocate these files or change the lens dispatch, in which
> case the recipe must be adapted. It is provided as-is, with no guarantee
> against other GLoW versions; please do not file issues against this
> project for breakage caused by a different GLoW version.

**Invariants that make this safe & exactly reproducible**
- The change is **purely additive**. *No existing GLoW lens,
  function, enum value, or dispatch entry is modified.* Existing
  GLoW behaviour is byte-unchanged (regression-verified ~1e-14).
- **n=1 ONLY.** Only the n=1 multiplicative truncation has a full
  closed-form projected lens; do not attempt n=2 or n=∞.
- 5 files are touched, all under `GLoW_public/`:
  1. `lenses.py` (Python lens classes)
  2. `wrapper/glow_lib/include/lenses_lib.h` (C enum + struct + protos)
  3. `wrapper/glow_lib/source/lenses_lib.c` (C dispatch tables + impl)
  4. `wrapper/src/clenses.pxd` (Cython C declarations)
  5. `wrapper/src/clenses.pyx` (Cython converters + dispatch)
- Idempotency: before applying, grep each file for `tNFW`; if
  present, the edit was already done — skip it.
- `get_cusp_sing` (in `lenses_lib.c`) needs **NO** change (tNFW is
  smooth, no positional singularity). Consciously skip it.

---

## 1. Model and GLoW normalisation (so the agent can self-check)

3-D density (n=1 multiplicative truncation of NFW):

    rho(r) = rho_s / [ (r/rs) (1+r/rs)^2 ]  *  rt^2 / (rt^2 + r^2)

Let `x = r/xs`, `tau = rt/xs`. Classic NFW auxiliary function
(identical to GLoW `F_nfw_v` / C `F_NFW`):

    F(u) = arctanh(sqrt(1-u^2))/sqrt(1-u^2)   (u<1)
         = 1                                   (u=1)
         = arctan(sqrt(u^2-1))/sqrt(u^2-1)     (u>1)

Helpers:

    L(x,tau) = ln( x / (tau + sqrt(tau^2 + x^2)) )
    C(x)     = -arccosh(1/x)^2   (x<1) ;  arccos(1/x)^2  (x>=1)

The Baltz–Marshall–Oguri n=1 deflection / potential / convergence
integrals are the **verbatim `lenstronomy` `TNFW` `_g`, `_h`,
`_F`** functions `g(x,tau)`, `h(x,tau)`, `Fk(x,tau)` (their exact
algebra is in the code blocks below — do not re-derive, copy
exactly).

GLoW `psi0` normalisation (fixed by demanding the `rt->inf` limit
reproduce GLoW `Psi_NFW` exactly; equivalently `psi0 = 4 rho0
Rs^3`):

    psi(r)    = (psi0/2)      h(x,tau)
    psi'(r)   = (psi0/xs)     g(x,tau)/x
    kappa(r)  = (psi0/2 xs^2) Fk(x,tau)
    psi''(r)  = 2 kappa(r) - psi'(r)/r        (axisym Poisson)

For `r/xs <= eps_NFW` the bare-NFW Taylor series is used (the
truncation factor is `1 - O((r/rt)^2) ~ 1` that deep inside).
Far field (`x>>tau`): `psi' -> M_t/r`, `psi -> M_t ln r + const`,
`M_t = psi0 * g(inf,tau)`.

Self-check the agent must pass after the build (Section 5):
`rt->inf` ⇒ tNFW psi/psi'/psi'' == GLoW `Psi_NFW` to ~1e-13;
`Psi_tNFW` (Python) == the C path to ~1e-15; existing NFW
unchanged to ~6e-14.

---

## 2. Prerequisites

- A Python 3.11 environment (conda or venv) with the project
  dependencies and **GLoW v0.1** installed (`pip show glow` ->
  `Version: 0.1`). Activate it so `python` / `pip` resolve to that
  environment; the commands below assume the active interpreter
  (substitute an explicit interpreter path if you do not activate).
  With conda, prefer activating the env over `conda run` (which can
  select the wrong interpreter).
- The GLoW v0.1 source tree you installed from. All edits below are
  relative to its top directory, written here as `$GLOW_SRC`. The
  vendored copy shipped with this project is under `GLoW_public/`.
- **Build gotcha (only if your source path contains a space).**
  GLoW's `configure.py` invokes `make` in a way that breaks when the
  path has a space (e.g. a macOS iCloud "Mobile Documents" path):
  `make: *** /your/Mobile: No such file`. If so, build from a copy at
  a path with no spaces (Section 4). Paths without spaces are fine.

---

## 3. The five edits (apply verbatim, additive only)

### 3.1 `GLoW_public/lenses.py`

Insert the following two classes **immediately before** the line
`class Psi_Ext(PsiGeneral):` (i.e. right after the end of
`class Psi_offcenterNFW` / its `ddpsi_vec`). Verbatim:

```python
class Psi_tNFW(PsiAxisym):
    r"""Lens object for the multiplicative truncated NFW (tNFW) profile,
    n=1 of the Baltz-Marshall-Oguri (2009) family

    .. math::
        \rho(r) = \frac{\rho_s}{(r/r_s)(1+r/r_s)^2}\,
                  \frac{r_t^2}{r_t^2+r^2}\ .

    NEW lens, added without modifying any existing GLoW lens.  The
    closed-form projected lensing potential / deflection / convergence
    are the standard analytic n=1 tNFW expressions (== lenstronomy
    ``TNFW``), written here in the GLoW ``psi0`` normalisation
    (``psi0 = 4 rho0 Rs^3``) so that the ``rt -> inf`` limit reproduces
    :class:`Psi_NFW` to machine precision (verified independently:
    rt->inf vs NFW 6e-14; far field == eq.(4) M_t; ddpsi via the
    convergence route exact).

    Parameters
    ----------
    p_phys : dict
        Physical parameters, with keys:

        * ``psi0`` (*float*) -- Normalization of the lens (same
          convention as :class:`Psi_NFW`).
        * ``xs`` (*float*) -- Rescaled NFW radius.
        * ``rt`` (*float*) -- Truncation radius (same length units
          as ``xs``).

    p_prec : dict
        Precision parameters, with keys:

        * ``eps_soft`` (*float*) -- Softening factor.
        * ``eps_NFW`` (*float*) -- Switch on the (NFW) Taylor
          expansion when :math:`x/x_s < \epsilon_\text{NFW}` (the
          truncation factor is :math:`1-\mathcal{O}((r/r_t)^2)\simeq1`
          that deep inside, so the bare-NFW series is exact there).
    """
    def __init__(self, p_phys={}, p_prec={}):
        super().__init__(p_phys, p_prec)

        self.psi0 = self.p_phys['psi0']
        self.xs   = self.p_phys['xs']
        self.rt   = self.p_phys['rt']
        self.eps  = self.p_prec['eps_soft']

    def default_params(self):
        """Initialize the default parameters."""
        p_phys = {'name' : 'tNFW',
                  'psi0' : 1.0,
                  'xs'   : 0.1,
                  'rt'   : 1.0}
        p_prec = {'eps_soft' : 1e-15,
                  'eps_NFW'  : 1e-2}
        return p_phys, p_prec

    # ---- classic NFW auxiliary F(u) (== Psi_NFW.F_nfw_v) ---------
    def _Fnfw(self, u):
        return np.piecewise(u, \
            [ u<1-self.eps, u>1+self.eps, (u>1-self.eps)&(u<1+self.eps) ], \
            [ lambda u: np.arctanh(np.sqrt(1-u**2))/np.sqrt(1-u**2),
              lambda u: np.arctan(np.sqrt(u**2-1))/np.sqrt(u**2-1),
              lambda u: 1+2*np.abs(u-1) ])

    def _L(self, u, tau):
        return np.log(u/(tau + np.sqrt(tau*tau + u*u)))

    def _cosfn(self, u):
        return np.piecewise(u, [ u<1, u>=1 ], \
            [ lambda u: -np.arccosh(1./u)**2,
              lambda u:  np.arccos(1./np.maximum(u,1.))**2 ])

    def _g(self, u, tau):
        """Deflection integral g(u,tau) (BMO n=1)."""
        t2 = tau*tau
        F = self._Fnfw(u)
        return t2*(t2+1.)**-2*( (t2+1.+2.*(u*u-1.))*F + tau*np.pi \
            + (t2-1.)*np.log(tau) \
            + np.sqrt(t2+u*u)*(-np.pi + self._L(u,tau)*(t2-1.)/tau) )

    def _h(self, u, tau):
        """Potential integral h(u,tau) (BMO n=1)."""
        uu = u*u
        t2 = tau*tau
        Lx = self._L(u, tau)
        Fx = self._Fnfw(u)
        return (t2+1.)**-2*( \
            2.*t2*np.pi*(tau - (t2+uu)**0.5 + tau*np.log(tau+(t2+uu)**0.5)) \
            + 2.*(t2-1.)*tau*(t2+uu)**0.5*Lx \
            + t2*(t2-1.)*Lx**2 \
            + 4.*t2*(uu-1.)*Fx \
            + t2*(t2-1.)*self._cosfn(u) \
            + t2*((t2-1.)*np.log(tau) - t2 - 1.)*np.log(uu) \
            - t2*( (t2-1.)*np.log(tau)*np.log(4.*tau) \
                   + 2.*np.log(0.5*tau) \
                   - 2.*tau*(tau-np.pi)*np.log(tau*2.) ) )

    def _Fkappa(self, u, tau):
        """2-D convergence integral _F(u,tau) (BMO n=1)."""
        t2 = tau*tau
        F = self._Fnfw(u)
        a = t2*(t2+1.)**-2
        b = np.where(np.abs(u-1.) < 1e-9, (t2+1.)/3., \
                     (t2+1.)*(u*u-1.)**-1*(1.-F))
        c = 2.*F
        d = -np.pi*(t2+u*u)**-0.5
        e = (t2-1.)*(tau*(t2+u*u)**0.5)**-1*self._L(u, tau)
        return a*(b + c + d + e)

    # ---- NFW small-u Taylor (truncation ~ 1 that deep inside) ----
    def _psi_small_u(self, x):
        u = x/self.xs
        lg = np.log(0.5*u + self.eps)
        return -self.psi0/4.*( u**2*lg + u**4/8.*(1+3*lg) \
            + u**6/32.*(3+20/3.*lg) + u**8/128*(107./12+35/2.*lg) )

    def _dpsi_small_u(self, x):
        u = x/self.xs
        lg = np.log(0.5*u + self.eps)
        return -self.psi0/2./self.xs*( u*(0.5+lg) + u**3*(7./16+3./4*lg) \
            + u**5*(37./96+5./8*lg) + u**7*(533./1536+35./64*lg) )

    def _ddpsi_small_u(self, x):
        u = x/self.xs
        lg = np.log(0.5*u + self.eps)
        return -self.psi0/self.xs**2/2.*( 1.5 + lg + u**2*(33./16+9./4*lg) \
            + u**4*(245./96+25./8*lg) + u**6*(4571./1536+245./64*lg) )

    # ---- closed-form tNFW (u > eps_NFW) -------------------------
    def _psi_large_u(self, x):
        u = x/self.xs
        tau = self.rt/self.xs
        return 0.5*self.psi0*self._h(u, tau)

    def _dpsi_large_u(self, x):
        u = x/self.xs
        tau = self.rt/self.xs
        return self.psi0/self.xs*self._g(u, tau)/u

    def _ddpsi_large_u(self, x):
        u = x/self.xs
        tau = self.rt/self.xs
        kappa = self.psi0/(2.*self.xs*self.xs)*self._Fkappa(u, tau)
        dpsi  = self.psi0/self.xs*self._g(u, tau)/u
        return 2.*kappa - dpsi/np.maximum(x, self.eps)

    def psi_x(self, x):
        """Lensing potential (closed-form tNFW; NFW Taylor for
        :math:`x/x_s\\le\\epsilon_\\text{NFW}`)."""
        eps = self.p_prec['eps_NFW']
        return np.piecewise(x, [ x > self.xs*eps, x <= self.xs*eps ], \
                               [ self._psi_large_u, self._psi_small_u ])

    def dpsi_dx(self, x):
        """First derivative of the lensing potential."""
        eps = self.p_prec['eps_NFW']
        return np.piecewise(x, [ x > self.xs*eps, x <= self.xs*eps ], \
                               [ self._dpsi_large_u, self._dpsi_small_u ])

    def ddpsi_ddx(self, x):
        """Second derivative of the lensing potential."""
        eps = self.p_prec['eps_NFW']
        return np.piecewise(x, [ x > self.xs*eps, x <= self.xs*eps ], \
                               [ self._ddpsi_large_u, self._ddpsi_small_u ])


class Psi_offcenter_tNFW(PsiGeneral):
    """Lens object for the tNFW lens centered at (xc1, xc2).

    NEW lens, added without modifying any existing GLoW lens.  Thin
    off-center wrapper around :class:`Psi_tNFW` (mirrors
    :class:`Psi_offcenterNFW`).

    Parameters
    ----------
    p_phys : dict
        Physical parameters, with keys:

        * ``psi0`` (*float*) -- Normalization of the lens.
        * ``xs`` (*float*) -- Rescaled NFW radius.
        * ``rt`` (*float*) -- Truncation radius.
        * ``xc1`` (*float*) -- Location in the x1 axis.
        * ``xc2`` (*float*) -- Location in the x2 axis.

    p_prec : dict
        Precision parameters (``eps_soft``, ``eps_NFW``).
    """
    def __init__(self, p_phys={}, p_prec={}):
        super().__init__(p_phys, p_prec)

        self.xc1  = self.p_phys['xc1']
        self.xc2  = self.p_phys['xc2']

        p_phys = {key:val for key, val in p_phys.items() if (key != 'xc1') and (key != 'xc2')}
        self.sym_lens = Psi_tNFW(p_phys, p_prec)

    def default_params(self):
        """Initialize the default parameters."""
        p_phys = {'name' : 'off-center tNFW',
                  'psi0' : 1,
                  'xs'   : 0.1,
                  'rt'   : 1.0,
                  'xc1'  : 0,
                  'xc2'  : 0}
        p_prec = {'eps_soft' : 1e-15,
                  'eps_NFW'  : 1e-2}
        return p_phys, p_prec

    def psi(self, x1, x2):
        """Lensing potential.

        Evaluate the equivalent method of :class:`Psi_tNFW` at (x1-xc1, x2-xc2).
        """
        return self.sym_lens.psi(x1-self.xc1, x2-self.xc2)

    def dpsi_vec(self, x1, x2):
        """First derivatives of the lensing potential.

        Evaluate the equivalent method of :class:`Psi_tNFW` at (x1-xc1, x2-xc2).
        """
        return self.sym_lens.dpsi_vec(x1-self.xc1, x2-self.xc2)

    def ddpsi_vec(self, x1, x2):
        """Second derivatives of the lensing potential.

        Evaluate the equivalent method of :class:`Psi_tNFW` at (x1-xc1, x2-xc2).
        """
        return self.sym_lens.ddpsi_vec(x1-self.xc1, x2-self.xc2)
```

### 3.2 `wrapper/glow_lib/include/lenses_lib.h` — enum

Insert `i_tNFW, i_offcenter_tNFW,` on a new line **before**
`N_lenses};` (do NOT reorder existing enumerators — appending
before `N_lenses` keeps every existing integer value unchanged):

```c
enum indices_lenses {i_SIS, i_CIS, i_PointLens, i_Ball, i_NFW, i_tSIS,
                     i_offcenterSIS, i_offcenterCIS, i_offcenterPointLens,
                     i_offcenterBall, i_offcenterNFW,
                     i_CombinedLens, i_Grid1d, i_eSIS, i_Ext,
                     i_tNFW, i_offcenter_tNFW,
                     N_lenses};
```

### 3.3 `wrapper/glow_lib/include/lenses_lib.h` — struct + prototypes

Append these two `// ===` blocks **immediately after the
off-center NFW prototype block** (after
`int psi_2ndDerivs_offcenterNFW(...);` and its closing
`// =====` separator, before the next lens's section):

```c
// =================================================================
// NEW lens: multiplicative truncated NFW (tNFW), n=1 of the
// Baltz-Marshall-Oguri 2009 family.  Added without modifying any
// existing lens; closed-form psi/dpsi/ddpsi in the GLoW psi0
// convention (rt->inf reproduces NFW to machine precision).
typedef struct
{
    double psi0;
    double xs;
    double rt;
} pLens_tNFW;

pNamedLens* create_pLens_tNFW(double psi0, double xs, double rt);
void free_pLens_tNFW(pNamedLens* pNLens);
Lens init_lens_tNFW(void *pLens);
double psi_tNFW(double x1, double x2, void *pLens);
int psi_1stDerivs_tNFW(double *psi_derivs, double x1, double x2, void *pLens);
int psi_2ndDerivs_tNFW(double *psi_derivs, double x1, double x2, void *pLens);
// =================================================================


// =================================================================
typedef struct
{
    double xc1;
    double xc2;
    pLens_tNFW pNFW;
} pLens_offcenter_tNFW;

pNamedLens* create_pLens_offcenter_tNFW(double psi0, double xs, double rt, double xc1, double xc2);
void free_pLens_offcenter_tNFW(pNamedLens* pNLens);
Lens init_lens_offcenter_tNFW(void *pLens);
double psi_offcenter_tNFW(double x1, double x2, void *pLens);
int psi_1stDerivs_offcenter_tNFW(double *psi_derivs, double x1, double x2, void *pLens);
int psi_2ndDerivs_offcenter_tNFW(double *psi_derivs, double x1, double x2, void *pLens);
// =================================================================
```

### 3.4 `wrapper/glow_lib/source/lenses_lib.c` — three dispatch tables

Three small additive edits. **Do not "fix" the pre-existing
missing comma after `"off-center point lens"` in `names_lenses[]`
— it is an unrelated upstream quirk; the dispatch arrays are what
matter. Only ADD the two new entries before each closing `}`.**

(a) `names_lenses[]`: change the tail `"ext"};` to:
```c
                        "ext",
                        "tNFW",
                        "off-center tNFW"};
```
(b) `init_func_lenses[N_lenses]`: change the tail
`init_lens_Ext };` to:
```c
                                               init_lens_Ext,
                                               init_lens_tNFW,
                                               init_lens_offcenter_tNFW };
```
(c) `free_func_lenses[N_lenses]`: change the tail
`free_pLens_Ext };` to:
```c
                                                     free_pLens_Ext,
                                                     free_pLens_tNFW,
                                                     free_pLens_offcenter_tNFW };
```

### 3.5 `wrapper/glow_lib/source/lenses_lib.c` — implementation block

Append this block **immediately after `psi_2ndDerivs_offcenterNFW`
(its closing `}` and `// ===` separator) and before the next
lens's `pNamedLens* create_pLens_PointLens(...)`**. Verbatim
(`M_PI` from `gsl/gsl_math.h`, `ABS` from `common.h`, `F_NFW`
already defined for the existing NFW — all already available;
`EPS_SOFT`/`EPS_SMALL_X_NFW` are existing `#define`s):

```c
// =================================================================
// NEW lens: multiplicative truncated NFW (tNFW), n=1 of the
// Baltz-Marshall-Oguri 2009 family.  Closed-form psi/dpsi/ddpsi
// (== lenstronomy TNFW) in the GLoW psi0 convention:
//   psi   = (psi0/2)   h(u,tau)
//   dpsidr= (psi0/xs)  g(u,tau)/u
//   kappa = (psi0/2xs^2) Fk(u,tau)  ;  ddpsidr2 = 2kappa - dpsidr/r
// with u=r/xs, tau=rt/xs, F_NFW the classic NFW function.  For
// u<=EPS_SMALL_X_NFW the bare-NFW Taylor series is used (the
// truncation factor is 1-O((r/rt)^2)~1 that deep inside).  Added
// without modifying any existing lens.

static double tNFW_L(double u, double tau)
{
    return log(u/(tau + sqrt(tau*tau + u*u)));
}

static double tNFW_cosfn(double u)
{
    if(u < 1)
        return -acosh(1./u)*acosh(1./u);
    else
        return acos(1./u)*acos(1./u);
}

static double tNFW_g(double u, double tau)
{
    double t2 = tau*tau;
    double F = F_NFW(u);
    return t2/((t2+1.)*(t2+1.))*( (t2+1.+2.*(u*u-1.))*F + tau*M_PI
        + (t2-1.)*log(tau)
        + sqrt(t2+u*u)*(-M_PI + tNFW_L(u,tau)*(t2-1.)/tau) );
}

static double tNFW_h(double u, double tau)
{
    double uu = u*u;
    double t2 = tau*tau;
    double Lx = tNFW_L(u, tau);
    double F  = F_NFW(u);
    return 1./((t2+1.)*(t2+1.))*(
        2.*t2*M_PI*(tau - sqrt(t2+uu) + tau*log(tau+sqrt(t2+uu)))
        + 2.*(t2-1.)*tau*sqrt(t2+uu)*Lx
        + t2*(t2-1.)*Lx*Lx
        + 4.*t2*(uu-1.)*F
        + t2*(t2-1.)*tNFW_cosfn(u)
        + t2*((t2-1.)*log(tau) - t2 - 1.)*log(uu)
        - t2*( (t2-1.)*log(tau)*log(4.*tau)
               + 2.*log(0.5*tau)
               - 2.*tau*(tau-M_PI)*log(tau*2.) ) );
}

static double tNFW_Fkappa(double u, double tau)
{
    double t2 = tau*tau;
    double F = F_NFW(u);
    double a = t2/((t2+1.)*(t2+1.));
    double b, c, d, e;

    if(ABS(u-1.) < 1e-9)
        b = (t2+1.)/3.;
    else
        b = (t2+1.)/(u*u-1.)*(1.-F);

    c = 2.*F;
    d = -M_PI/sqrt(t2+u*u);
    e = (t2-1.)/(tau*sqrt(t2+u*u))*tNFW_L(u, tau);

    return a*(b + c + d + e);
}

pNamedLens* create_pLens_tNFW(double psi0, double xs, double rt)
{
    pNamedLens *pNLens = (pNamedLens*)malloc(sizeof(pNamedLens));
    pLens_tNFW *pLens = (pLens_tNFW*)malloc(sizeof(pLens_tNFW));

    pLens->psi0 = psi0;
    pLens->xs = xs;
    pLens->rt = rt;

    pNLens->lens_type = i_tNFW;
    pNLens->pLens = pLens;

    return pNLens;
}

void free_pLens_tNFW(pNamedLens* pNLens)
{
    free(pNLens->pLens);
    free(pNLens);
}

Lens init_lens_tNFW(void *pLens)
{
    Lens Psi;

    Psi.psi = psi_tNFW;
    Psi.psi_1stDerivs = psi_1stDerivs_tNFW;
    Psi.psi_2ndDerivs = psi_2ndDerivs_tNFW;
    Psi.pLens = pLens;

    return Psi;
}

double psi_tNFW(double x1, double x2, void *pLens)
{
    double x, u, tau, psi, lg;
    double u2, u4, u6, u8;
    pLens_tNFW *p = (pLens_tNFW *)pLens;

    x = sqrt(x1*x1 + x2*x2);
    u = x/p->xs;
    u2 = u*u;

    if(u > EPS_SMALL_X_NFW)
    {
        tau = p->rt/p->xs;
        psi = 0.5*p->psi0*tNFW_h(u, tau);
    }
    else
    {
        lg = log(0.5*u + EPS_SOFT);
        u4=u2*u2;  u6=u4*u2;  u8=u4*u4;
        psi = -p->psi0/4.*(u2*lg + u4/8.*(1+3*lg) + u6/32.*(3+20/3.*lg) + u8/128*(107./12+35/2.*lg));
    }

    return psi;
}

int psi_1stDerivs_tNFW(double *psi_derivs, double x1, double x2, void *pLens)
{
    double x, u, tau, psi, lg;
    double u2, u3, u4, u5, u6, u7, u8;
    double dpsi_dx, d1, d2;
    pLens_tNFW *p = (pLens_tNFW *)pLens;

    x = sqrt(x1*x1 + x2*x2);
    u = x/p->xs;
    u2 = u*u;

    if(u > EPS_SMALL_X_NFW)
    {
        tau = p->rt/p->xs;
        psi = 0.5*p->psi0*tNFW_h(u, tau);
        dpsi_dx = p->psi0/p->xs*tNFW_g(u, tau)/u;
    }
    else
    {
        lg = log(0.5*u + EPS_SOFT);
        u3=u*u2;  u4=u2*u2;  u5=u4*u; u6=u4*u2;  u7=u6*u; u8=u4*u4;
        psi = -p->psi0/4.*(u2*lg + u4/8.*(1+3*lg) + u6/32.*(3+20/3.*lg) + u8/128*(107./12+35/2.*lg));
        dpsi_dx = -0.5*p->psi0/p->xs*(u*(0.5+lg) + u3*(7./16+3./4*lg) + u5*(37./96+5./8*lg) + u7*(533./1536+35./64*lg));
    }

    d1 = dpsi_dx*x1/(x+EPS_SOFT);
    d2 = dpsi_dx*x2/(x+EPS_SOFT);

    psi_derivs[i_0] = psi;
    psi_derivs[i_dx1] = d1;
    psi_derivs[i_dx2] = d2;

    return 0;
}

int psi_2ndDerivs_tNFW(double *psi_derivs, double x1, double x2, void *pLens)
{
    double x, u, tau, psi, lg;
    double u2, u3, u4, u5, u6, u7, u8;
    double dpsi_dx, d1, d2, R1, R2;
    double ddpsi_dxdx, d11, d12, d22;
    pLens_tNFW *p = (pLens_tNFW *)pLens;

    x = sqrt(x1*x1 + x2*x2);
    u = x/p->xs;
    u2 = u*u;

    R1 = x1/(x+EPS_SOFT);
    R2 = x2/(x+EPS_SOFT);

    if(u > EPS_SMALL_X_NFW)
    {
        tau = p->rt/p->xs;
        psi = 0.5*p->psi0*tNFW_h(u, tau);
        dpsi_dx = p->psi0/p->xs*tNFW_g(u, tau)/u;
        ddpsi_dxdx = p->psi0/p->xs/p->xs*tNFW_Fkappa(u, tau) - dpsi_dx/(x+EPS_SOFT);
    }
    else
    {
        lg = log(0.5*u + EPS_SOFT);
        u3=u*u2;  u4=u2*u2;  u5=u4*u; u6=u4*u2;  u7=u6*u; u8=u4*u4;
        psi = -p->psi0/4.*(u2*lg + u4/8.*(1+3*lg) + u6/32.*(3+20/3.*lg) + u8/128*(107./12+35/2.*lg));
        dpsi_dx = -0.5*p->psi0/p->xs*(u*(0.5+lg) + u3*(7./16+3./4*lg) + u5*(37./96+5./8*lg) + u7*(533./1536+35./64*lg));
        ddpsi_dxdx = -0.5*p->psi0/p->xs/p->xs*(1.5 + lg + u2*(33./16+9./4*lg) + u4*(245./96+25./8*lg) + u6*(4571./1536+245./64*lg));
    }

    d1 = dpsi_dx*R1;
    d2 = dpsi_dx*R2;

    d11 = ddpsi_dxdx*R1*R1 + dpsi_dx*(1-R1*R1)/(x+EPS_SOFT);
    d22 = ddpsi_dxdx*R2*R2 + dpsi_dx*(1-R2*R2)/(x+EPS_SOFT);
    d12 = (ddpsi_dxdx - dpsi_dx/(x+EPS_SOFT))*R1*R2;

    psi_derivs[i_0] = psi;
    psi_derivs[i_dx1] = d1;
    psi_derivs[i_dx2] = d2;
    psi_derivs[i_dx1dx1] = d11;
    psi_derivs[i_dx2dx2] = d22;
    psi_derivs[i_dx1dx2] = d12;

    return 0;
}


// =================================================================

pNamedLens* create_pLens_offcenter_tNFW(double psi0, double xs, double rt, double xc1, double xc2)
{
    pNamedLens *pNLens = (pNamedLens*)malloc(sizeof(pNamedLens));
    pLens_offcenter_tNFW *pLens = (pLens_offcenter_tNFW*)malloc(sizeof(pLens_offcenter_tNFW));

    pLens->pNFW.psi0 = psi0;
    pLens->pNFW.xs = xs;
    pLens->pNFW.rt = rt;
    pLens->xc1 = xc1;
    pLens->xc2 = xc2;

    pNLens->lens_type = i_offcenter_tNFW;
    pNLens->pLens = pLens;

    return pNLens;
}

void free_pLens_offcenter_tNFW(pNamedLens *pNLens)
{
    free(pNLens->pLens);
    free(pNLens);
}

Lens init_lens_offcenter_tNFW(void *pLens)
{
    Lens Psi;

    Psi.psi = psi_offcenter_tNFW;
    Psi.psi_1stDerivs = psi_1stDerivs_offcenter_tNFW;
    Psi.psi_2ndDerivs = psi_2ndDerivs_offcenter_tNFW;
    Psi.pLens = pLens;

    return Psi;
}

double psi_offcenter_tNFW(double x1, double x2, void *pLens)
{
    double x1_rel, x2_rel;
    pLens_offcenter_tNFW *p = (pLens_offcenter_tNFW *)pLens;

    x1_rel = x1 - p->xc1;
    x2_rel = x2 - p->xc2;

    return psi_tNFW(x1_rel, x2_rel, &(p->pNFW));
}

int psi_1stDerivs_offcenter_tNFW(double *psi_derivs, double x1, double x2, void *pLens)
{
    double x1_rel, x2_rel;
    pLens_offcenter_tNFW *p = (pLens_offcenter_tNFW *)pLens;

    x1_rel = x1 - p->xc1;
    x2_rel = x2 - p->xc2;

    psi_1stDerivs_tNFW(psi_derivs, x1_rel, x2_rel, &(p->pNFW));

    return 0;
}

int psi_2ndDerivs_offcenter_tNFW(double *psi_derivs, double x1, double x2, void *pLens)
{
    double x1_rel, x2_rel;
    pLens_offcenter_tNFW *p = (pLens_offcenter_tNFW *)pLens;

    x1_rel = x1 - p->xc1;
    x2_rel = x2 - p->xc2;

    psi_2ndDerivs_tNFW(psi_derivs, x1_rel, x2_rel, &(p->pNFW));

    return 0;
}
```

### 3.6 `wrapper/src/clenses.pxd`

Inside the `cdef extern` block, **immediately after** the line
`pNamedLens* create_pLens_offcenterNFW(double psi0, double xs, double xc1, double xc2)`
add (same indentation as the surrounding declarations):

```cython
    pNamedLens* create_pLens_tNFW(double psi0, double xs, double rt)
    pNamedLens* create_pLens_offcenter_tNFW(double psi0, double xs, double rt, double xc1, double xc2)
```

### 3.7 `wrapper/src/clenses.pyx` — converters

**Immediately after** the `convert_pphys_to_pLens_offcenterNFW`
function (it ends `return clenses.create_pLens_offcenterNFW(...)`)
and **before** `cdef pNamedLens* convert_pphys_to_pLens_CombinedLens(Psi):`
insert verbatim:

```cython
cdef pNamedLens* convert_pphys_to_pLens_tNFW(Psi):
    cdef double psi0 = Psi.p_phys['psi0']
    cdef double xs   = Psi.p_phys['xs']
    cdef double rt   = Psi.p_phys['rt']

    return clenses.create_pLens_tNFW(psi0, xs, rt)

cdef pNamedLens* convert_pphys_to_pLens_offcenter_tNFW(Psi):
    cdef double psi0 = Psi.p_phys['psi0']
    cdef double xs   = Psi.p_phys['xs']
    cdef double rt   = Psi.p_phys['rt']
    cdef double xc1  = Psi.p_phys['xc1']
    cdef double xc2  = Psi.p_phys['xc2']

    return clenses.create_pLens_offcenter_tNFW(psi0, xs, rt, xc1, xc2)
```

### 3.8 `wrapper/src/clenses.pyx` — `implemented_lenses`

In the `implemented_lenses = [ ... ]` list, change the tail
`'ext']` to:

```cython
                      'ext',
                      'tNFW',
                      'off-center tNFW']
```

### 3.9 `wrapper/src/clenses.pyx` — name dispatch

In `cdef pNamedLens* convert_pphys_to_pLens(Psi):`, immediately
after the `elif name == 'ext': return convert_pphys_to_pLens_Ext(Psi)`
branch and **before** the final `else:` (the
`WRAPPER ERROR: Unknown lens` raise), insert:

```cython
    elif name == 'tNFW':
        return convert_pphys_to_pLens_tNFW(Psi)
    elif name == 'off-center tNFW':
        return convert_pphys_to_pLens_offcenter_tNFW(Psi)
```

---

## 4. Build and reinstall

If your GLoW source path has no spaces, run `pip install .` from it
directly. If it contains a space (Section 2), copy it to a no-space
path first, then build:

```bash
# 1. (only if the source path contains a space) copy the EDITED
#    source to a no-space location
NO_SPACE_SRC="$HOME/src/GLoW_public"
mkdir -p "$(dirname "$NO_SPACE_SRC")"
rsync -a --delete --exclude '__pycache__' --exclude '*.so' \
  --exclude 'wrapper/src/*.c' \
  "$GLOW_SRC/" "$NO_SPACE_SRC/"
cd "$NO_SPACE_SRC"

# 2. build + reinstall into the ACTIVE env. CONDA_PREFIX lets GLoW's
#    configure.py find GSL/OMP from the env; --no-build-isolation makes
#    the build use the env's cython/numpy and the env GSL. With the env
#    activated, $CONDA_PREFIX is already set.
CONDA_PREFIX="${CONDA_PREFIX:?activate your env or set CONDA_PREFIX}" \
pip install . --no-build-isolation
```

Expected: `Successfully installed glow-0.1` (a wheel is built,
the old glow uninstalled, the new one installed as a non-editable
copy into your env's
`site-packages/glow`).
Re-run steps 1–2 after any later GLoW source change.

(Pure-Python `lenses.py` works without the C build; the C build
is required for the C backends used by `It_*_C` / `Fw_FFT_C`.)

---

## 5. Verification (the agent must confirm exact reproduction)

### 5.1 Self-contained GLoW-only check (no project code)

```python
import numpy as np
from glow import lenses
from glow.wrapper import clenses as C

rs, psi0 = 3.5, 0.14
r = np.geomspace(0.05, 60.0, 60)

# (a) tNFW(rt->inf) == NFW  (Python class)
PN = lenses.Psi_NFW(p_phys={'psi0': psi0, 'xs': rs})
PT = lenses.Psi_tNFW(p_phys={'psi0': psi0, 'xs': rs, 'rt': 1e8*rs})
aN = np.asarray(PN.dpsi_dx(r)); aT = np.asarray(PT.dpsi_dx(r))
print('rt->inf dpsi vs NFW (Py):',
      np.nanmedian(np.abs(aT-aN)/(np.abs(aN)+1e-30)))   # ~1e-13

# (b) GLoW C path == Python class for tNFW
w = C.LensWrapper(lenses.Psi_tNFW(
        p_phys={'psi0': psi0, 'xs': rs, 'rt': 13.0*rs}))
PTc = lenses.Psi_tNFW(p_phys={'psi0': psi0, 'xs': rs, 'rt': 13.0*rs})
pc = np.array([float(w.psi(float(ri), 0.0)) for ri in r])
pp = np.asarray(PTc.psi_x(r))
print('C vs Python tNFW psi:',
      np.nanmedian(np.abs(pc-pp)/(np.abs(pp)+1e-30)))     # ~1e-15

# (c) dispatch wired
print('check_implemented_lens:',
      C.check_implemented_lens(lenses.Psi_offcenter_tNFW(
        p_phys={'psi0':psi0,'xs':rs,'rt':rs,'xc1':0.,'xc2':0.})))  # True
```

Acceptance: (a) ~1e-13, (b) ~1e-15, (c) `True`. If so the C build
and dispatch are byte-correct.

### 5.2 End-to-end pipeline check (this project)

After the GLoW rebuild, run the shipped one-seed smoke; it exercises
the patched GLoW tNFW lens through the full min+saddle pipeline and
must finish `ok=1 fail=0` with finite, NaN-free `F(w)`:

```bash
python run_prod_fw.py 1
```

The full research repository additionally contains standalone GLoW
tNFW regression scripts (`run_tnfw_glow_smoke.py`,
`run_tnfw_n1_closedform_verify.py`) whose acceptance figures are:
existing NFW C-vs-Py ~6e-14; `Psi_tNFW` Python == closed form 0.0;
GLoW C == Python ~1e-15; `rt->inf` == NFW ~1e-13; closed-form verify
(A) 5.8e-14, (C) <=6e-4, (D) ~1e-6, (E) 1.2e-13. They are not part of
this curated release; Section 5.1 already verifies the GLoW patch
self-containedly.

---

## 6. Provenance and scope notes

- The closed-form `_g`/`_h`/`_F` algebra is the `lenstronomy`
  `TNFW` profile (Baltz, Marshall & Oguri 2009, JCAP 01, 015),
  copied verbatim; only the GLoW `psi0` normalisation mapping
  (`psi0=4 rho0 Rs^3`; `psi=(psi0/2)h`, `psi'=(psi0/xs)g/x`,
  `kappa=(psi0/2xs^2)Fk`, `psi''=2kappa-psi'/r`) is
  project-specific and was fixed by the exact
  `rt->inf -> Psi_NFW` reduction.
- **n=1 only.** n=2/∞ have a closed total mass but not a closed
  full projected lens.
- Idempotency check: `grep -rl tNFW
  GLoW_public/lenses.py GLoW_public/wrapper` ⇒ if non-empty, the
  recipe is already applied; do not re-apply.
- NOT part of this GLoW recipe (they live in this project, not in
  GLoW): the byte-identical `type-5` tNFW in
  `sazanami_lib/wo_trace_c/wo_trace_core.c` (for the GSL tracer) and
  the SASHIMI abrupt(n=inf)->n=1 mass-match
  `sazanami_lib/tnfw.ct_abrupt_to_n1`. The full scientific write-up
  is in the accompanying paper.
