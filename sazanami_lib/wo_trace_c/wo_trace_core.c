/* wo_trace_core.c
 *
 * C acceleration of the WO-frame corrected-recipe contour tracer
 * (saddle_global_contour/solver_rigorous.py + contour_tracer.py).
 *
 * The per-component evaluators (off-center NFW, off-center SIS) are the
 * SAME math as local_glow_c/local_glow_core.c, which are direct ports of
 * GLoW_public/wrapper/glow_lib/source/lenses_lib.c. The predictor /
 * corrector iso-Fermat trace and the adaptive arc-length step replicate
 * contour_tracer.py exactly; the per-s drivers replicate
 * solver_rigorous._min_trace_single and _trace_saddle_one_s exactly.
 *
 * Flat C ABI, no GSL — consumed from Python via ctypes (wo_trace_c.py).
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <float.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_odeiv2.h>

#define EPS_SOFT        1e-15
#define EPS_SMALL_X_NFW 1e-2

/* Component: type 0 = off-center NFW (p=[psi0,xs,xc1,xc2]),
 *            type 1 = off-center SIS (p=[psi0,xc1,xc2, _ ]),
 *            type 2 = external shear  (p=[kappa,gamma1,gamma2, _ ]). */
/* type 0 off-center NFW p=[psi0,xs,xc1,xc2]; 1 off-center SIS
 * p=[psi0,xc1,xc2]; 2 external shear p=[kappa,g1,g2];
 * 3 SHARP-truncated off-center NFW p=[psi0,xs,xc1,xc2,r_t]
 *   (NFW for r<=r_t; exact point mass alpha=m_t/r, m_t the
 *    enclosed 2-D mass, for r>r_t -- continuous at r_t).
 * 4 TABULATED axisymmetric off-center lens
 *   p=[xc1,xc2,off,npts,logr0,dlogr]: radial psi(r) and
 *   alpha(r)=dpsi/dr sampled on a uniform log10(r) grid, stored
 *   in the global radtab buffer at [off .. off+2*npts) as npts
 *   psi values then npts alpha values.  Below the grid -> first
 *   sample (deep core); above -> exact point-mass extrapolation
 *   (alpha=alpha_last*r_last/r, psi=psi_last+alpha_last*r_last*
 *    ln(r/r_last)).  Used for arbitrary truncation prescriptions
 *   (BMO-2009 n, 3D-sharp-projected, ...) built in Python by the
 *   validated kappa->m->psi projection -- no per-model closed
 *   form / Hessian needed (lens_psi_grad uses psi & grad only). */
typedef struct { int type; double p[6]; } wo_comp_t;

/* global radial-table buffer for type-4 components (set once per
 * lens via wo_set_radtab before tracing; the Python caller keeps
 * the backing array alive for the duration of the trace calls) */
static const double *G_RADTAB = NULL;
static long          G_RADTAB_N = 0;
void wo_set_radtab(const double *buf, long n) {
    G_RADTAB = buf; G_RADTAB_N = n;
}

static inline void eval_tab(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2)
{
    double xc1 = p[0], xc2 = p[1];
    long   off  = (long)(p[2] + 0.5);
    long   npts = (long)(p[3] + 0.5);
    double logr0 = p[4], dlogr = p[5];
    double dx1 = x1 - xc1, dx2 = x2 - xc2;
    double r   = sqrt(dx1*dx1 + dx2*dx2);
    if (r < 1e-12 || npts < 2 || G_RADTAB == NULL
        || off < 0 || off + 2*npts > G_RADTAB_N) {
        *psi = 0.0; *gx1 = 0.0; *gx2 = 0.0; return;
    }
    const double *PS = G_RADTAB + off;
    const double *AL = G_RADTAB + off + npts;
    double lr = log10(r);
    double t  = (lr - logr0) / dlogr;
    double ps, al;
    if (t <= 0.0) {                 /* deep core: clamp to first */
        ps = PS[0]; al = AL[0];
    } else if (t >= (double)(npts - 1)) {   /* point-mass tail */
        double r_last = pow(10.0, logr0 + (npts - 1)*dlogr);
        double a_last = AL[npts - 1];
        ps = PS[npts - 1] + a_last * r_last * log(r / r_last);
        al = a_last * r_last / r;
    } else {
        long   i = (long)t;
        double f = t - (double)i;
        ps = PS[i] + f * (PS[i+1] - PS[i]);
        al = AL[i] + f * (AL[i+1] - AL[i]);
    }
    *psi = ps;
    *gx1 = al * dx1 / r;            /* alpha = dpsi/dr (>=0) */
    *gx2 = al * dx2 / r;
}

/* ---- per-component evaluators (verbatim math from local_glow_core.c) ---- */

static inline double F_NFW(double u) {
    double sqr;
    if (u > 1.0 + EPS_SOFT) { sqr = sqrt((u-1.0)*(u+1.0)); return atan(sqr)/sqr; }
    else if (u < 1.0 - EPS_SOFT) { sqr = sqrt((1.0-u)*(1.0+u)); return atanh(sqr)/sqr; }
    else return 1.0 + 2.0*fabs(u-1.0);
}

static inline void eval_offcenter_nfw(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2,
    double *h11, double *h12, double *h22)
{
    double psi0 = p[0], xs = p[1], xc1 = p[2], xc2 = p[3];
    double dx1 = x1 - xc1, dx2 = x2 - xc2;
    double x   = sqrt(dx1*dx1 + dx2*dx2);
    double u   = x/xs;
    double u2  = u*u;
    double lg  = log(0.5*u + EPS_SOFT);
    double F, dpsi_dx, ddpsi_dxdx, psi_loc;

    if (u > EPS_SMALL_X_NFW) {
        F = F_NFW(u);
        psi_loc    = psi0/2.0 * (lg*lg + (u2 - 1.0)*F*F);
        dpsi_dx    = psi0/xs  * (lg + F)/u;
        ddpsi_dxdx = -psi0/(xs*xs)
                   * (lg + (u2 + F*(1.0 - 2.0*u2))
                          / ((1.0-u)*(1.0+u) + EPS_SOFT)) / u2;
    } else {
        double u3 = u*u2, u4 = u2*u2, u5 = u4*u;
        double u6 = u4*u2, u7 = u6*u, u8 = u4*u4;
        psi_loc = -psi0/4.0 * (u2*lg + u4/8.0*(1.0 + 3.0*lg)
                  + u6/32.0*(3.0 + 20.0/3.0*lg)
                  + u8/128.0*(107.0/12.0 + 35.0/2.0*lg));
        dpsi_dx = -0.5*psi0/xs * (u*(0.5 + lg) + u3*(7.0/16.0 + 0.75*lg)
                  + u5*(37.0/96.0 + 5.0/8.0*lg)
                  + u7*(533.0/1536.0 + 35.0/64.0*lg));
        ddpsi_dxdx = -0.5*psi0/(xs*xs) * (1.5 + lg
                     + u2*(33.0/16.0 + 9.0/4.0*lg)
                     + u4*(245.0/96.0 + 25.0/8.0*lg)
                     + u6*(4571.0/1536.0 + 245.0/64.0*lg));
    }
    double xeps = x + EPS_SOFT;
    double R1 = dx1/xeps, R2 = dx2/xeps;
    *psi = psi_loc;
    *gx1 = dpsi_dx * R1;
    *gx2 = dpsi_dx * R2;
    *h11 = ddpsi_dxdx*R1*R1 + dpsi_dx*(1.0 - R1*R1)/xeps;
    *h22 = ddpsi_dxdx*R2*R2 + dpsi_dx*(1.0 - R2*R2)/xeps;
    *h12 = (ddpsi_dxdx - dpsi_dx/xeps) * R1*R2;
}

/* SHARP-truncated off-center NFW (type 3), p=[psi0,xs,xc1,xc2,r_t].
 * r<=r_t : full NFW (same as eval_offcenter_nfw on p[0..3]).
 * r >r_t : exact point mass. The enclosed 2-D mass is
 *   m_t = r_t*|grad psi_NFW|(r_t)  (radial NFW deflection at r_t),
 * so alpha is continuous at r_t (NFW alpha(r_t) = m_t/r_t). Then
 *   psi = psi_NFW(r_t) + m_t*ln(r/r_t),  grad = m_t*(dx)/r^2.
 * This is the SASHIMI-consistent abrupt truncation: each sub is a
 * single positive NFW cut at r_t, NOT GLoW's smooth (+NFW,-NFW)
 * BMO pair. */
static inline void eval_offcenter_nfw_sharp(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2,
    double *h11, double *h12, double *h22)
{
    double xc1 = p[2], xc2 = p[3], rt = p[4];
    double dx1 = x1 - xc1, dx2 = x2 - xc2;
    double r   = sqrt(dx1*dx1 + dx2*dx2);

    if (r <= rt) {
        eval_offcenter_nfw(p, x1, x2, psi, gx1, gx2, h11, h12, h22);
        return;
    }
    /* NFW value + radial deflection at the boundary point (rt
     * along the ray from the centre): NFW is circular about its
     * own centre so |grad psi_NFW| there = the radial deflection. */
    double ux = dx1/r, uy = dx2/r;
    double bx1 = xc1 + rt*ux, bx2 = xc2 + rt*uy;
    double psib, gb1, gb2, hb11, hb12, hb22;
    eval_offcenter_nfw(p, bx1, bx2, &psib, &gb1, &gb2,
                       &hb11, &hb12, &hb22);
    double alpha_t = sqrt(gb1*gb1 + gb2*gb2);
    double m_t = rt * alpha_t;            /* enclosed 2-D mass */

    double r2 = r*r, r4 = r2*r2;
    *psi = psib + m_t*log(r/rt);
    *gx1 = m_t * dx1 / r2;
    *gx2 = m_t * dx2 / r2;
    /* Hessian of m_t ln r (unused by lens_psi_grad; for completeness) */
    *h11 = m_t * (1.0/r2 - 2.0*dx1*dx1/r4);
    *h22 = m_t * (1.0/r2 - 2.0*dx2*dx2/r4);
    *h12 = m_t * (-2.0*dx1*dx2/r4);
}

/* multiplicative truncated NFW (tNFW), n=1 Baltz-Marshall-Oguri,
 * == GLoW Psi_offcenter_tNFW == lenstronomy TNFW.  type 5,
 * p=[psi0,xs,rt,xc1,xc2].  Closed form in the GLoW psi0 convention
 * (psi0=4 rho0 Rs^3): psi=(psi0/2) h, dpsi/dr=(psi0/xs) g/u,
 * kappa=(psi0/2 xs^2) Fk, ddpsi/dr^2=2 kappa - dpsi/dr / r.  For
 * u<=EPS_SMALL_X_NFW the bare-NFW Taylor (tNFW->NFW that deep in).
 * Same algebra as GLoW lenses_lib.c (verified machine-eps vs the
 * GLoW native lens). */
static inline double tNFW_L(double u, double tau) {
    return log(u/(tau + sqrt(tau*tau + u*u)));
}
static inline double tNFW_cosfn(double u) {
    if (u < 1.0) return -acosh(1.0/u)*acosh(1.0/u);
    else         return  acos(1.0/u)*acos(1.0/u);
}
static inline double tNFW_g(double u, double tau) {
    double t2 = tau*tau, F = F_NFW(u);
    return t2/((t2+1.0)*(t2+1.0))*( (t2+1.0+2.0*(u*u-1.0))*F
        + tau*M_PI + (t2-1.0)*log(tau)
        + sqrt(t2+u*u)*(-M_PI + tNFW_L(u,tau)*(t2-1.0)/tau) );
}
static inline double tNFW_h(double u, double tau) {
    double uu = u*u, t2 = tau*tau;
    double Lx = tNFW_L(u, tau), F = F_NFW(u);
    return 1.0/((t2+1.0)*(t2+1.0))*(
        2.0*t2*M_PI*(tau - sqrt(t2+uu) + tau*log(tau+sqrt(t2+uu)))
        + 2.0*(t2-1.0)*tau*sqrt(t2+uu)*Lx
        + t2*(t2-1.0)*Lx*Lx
        + 4.0*t2*(uu-1.0)*F
        + t2*(t2-1.0)*tNFW_cosfn(u)
        + t2*((t2-1.0)*log(tau) - t2 - 1.0)*log(uu)
        - t2*( (t2-1.0)*log(tau)*log(4.0*tau)
               + 2.0*log(0.5*tau)
               - 2.0*tau*(tau-M_PI)*log(tau*2.0) ) );
}
static inline double tNFW_Fkappa(double u, double tau) {
    double t2 = tau*tau, F = F_NFW(u);
    double a = t2/((t2+1.0)*(t2+1.0));
    double b, c, d, e;
    if (fabs(u-1.0) < 1e-9) b = (t2+1.0)/3.0;
    else                    b = (t2+1.0)/(u*u-1.0)*(1.0-F);
    c = 2.0*F;
    d = -M_PI/sqrt(t2+u*u);
    e = (t2-1.0)/(tau*sqrt(t2+u*u))*tNFW_L(u, tau);
    return a*(b + c + d + e);
}
static inline void eval_offcenter_tnfw(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2,
    double *h11, double *h12, double *h22)
{
    double psi0 = p[0], xs = p[1], rt = p[2];
    double xc1 = p[3], xc2 = p[4];
    double dx1 = x1 - xc1, dx2 = x2 - xc2;
    double x   = sqrt(dx1*dx1 + dx2*dx2);
    double u   = x/xs;
    double u2  = u*u;
    double dpsi_dx, ddpsi_dxdx, psi_loc;

    if (u > EPS_SMALL_X_NFW) {
        double tau = rt/xs;
        psi_loc    = 0.5*psi0*tNFW_h(u, tau);
        dpsi_dx    = psi0/xs*tNFW_g(u, tau)/u;
        ddpsi_dxdx = psi0/(xs*xs)*tNFW_Fkappa(u, tau)
                   - dpsi_dx/(x + EPS_SOFT);
    } else {
        double lg = log(0.5*u + EPS_SOFT);
        double u3 = u*u2, u4 = u2*u2, u5 = u4*u;
        double u6 = u4*u2, u7 = u6*u, u8 = u4*u4;
        psi_loc = -psi0/4.0 * (u2*lg + u4/8.0*(1.0 + 3.0*lg)
                  + u6/32.0*(3.0 + 20.0/3.0*lg)
                  + u8/128.0*(107.0/12.0 + 35.0/2.0*lg));
        dpsi_dx = -0.5*psi0/xs * (u*(0.5 + lg) + u3*(7.0/16.0 + 0.75*lg)
                  + u5*(37.0/96.0 + 5.0/8.0*lg)
                  + u7*(533.0/1536.0 + 35.0/64.0*lg));
        ddpsi_dxdx = -0.5*psi0/(xs*xs) * (1.5 + lg
                     + u2*(33.0/16.0 + 9.0/4.0*lg)
                     + u4*(245.0/96.0 + 25.0/8.0*lg)
                     + u6*(4571.0/1536.0 + 245.0/64.0*lg));
    }
    double xeps = x + EPS_SOFT;
    double R1 = dx1/xeps, R2 = dx2/xeps;
    *psi = psi_loc;
    *gx1 = dpsi_dx * R1;
    *gx2 = dpsi_dx * R2;
    *h11 = ddpsi_dxdx*R1*R1 + dpsi_dx*(1.0 - R1*R1)/xeps;
    *h22 = ddpsi_dxdx*R2*R2 + dpsi_dx*(1.0 - R2*R2)/xeps;
    *h12 = (ddpsi_dxdx - dpsi_dx/xeps) * R1*R2;
}

static inline void eval_sis(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2,
    double *h11, double *h12, double *h22)
{
    double psi0 = p[0], xc1 = p[1], xc2 = p[2];
    double dx1 = x1 - xc1, dx2 = x2 - xc2;
    double r2 = dx1*dx1 + dx2*dx2;
    double r  = sqrt(r2 + EPS_SOFT*EPS_SOFT);
    double rinv = 1.0/r, rinv3 = rinv*rinv*rinv;
    *psi = psi0 * r;
    *gx1 = psi0 * dx1 * rinv;
    *gx2 = psi0 * dx2 * rinv;
    *h11 = psi0 * (rinv - dx1*dx1*rinv3);
    *h12 = -psi0 * dx1*dx2 * rinv3;
    *h22 = psi0 * (rinv - dx2*dx2*rinv3);
}

/* external shear: same form as local_glow_core.c::eval_ext */
static inline void eval_ext(
    const double p[], double x1, double x2,
    double *psi, double *gx1, double *gx2)
{
    double k = p[0], g1 = p[1], g2 = p[2];
    *psi = 0.5*k*(x1*x1 + x2*x2)
         + 0.5*g1*(x1*x1 - x2*x2)
         + g2*x1*x2;
    *gx1 = (k+g1)*x1 + g2*x2;
    *gx2 = (k-g1)*x2 + g2*x1;
}

static inline void lens_psi_grad(
    const wo_comp_t *c, int n, double x1, double x2,
    double *psi, double *g1, double *g2)
{
    double ps=0, a=0, b=0, pp, gg1, gg2, hh11, hh12, hh22;
    for (int i=0;i<n;i++){
        if (c[i].type==0)
            eval_offcenter_nfw(c[i].p,x1,x2,&pp,&gg1,&gg2,&hh11,&hh12,&hh22);
        else if (c[i].type==1)
            eval_sis(c[i].p,x1,x2,&pp,&gg1,&gg2,&hh11,&hh12,&hh22);
        else if (c[i].type==3)
            eval_offcenter_nfw_sharp(c[i].p,x1,x2,&pp,&gg1,&gg2,&hh11,&hh12,&hh22);
        else if (c[i].type==4)
            eval_tab(c[i].p,x1,x2,&pp,&gg1,&gg2);
        else if (c[i].type==5)
            eval_offcenter_tnfw(c[i].p,x1,x2,&pp,&gg1,&gg2,&hh11,&hh12,&hh22);
        else
            eval_ext(c[i].p,x1,x2,&pp,&gg1,&gg2);
        ps+=pp; a+=gg1; b+=gg2;
    }
    *psi=ps; *g1=a; *g2=b;
}

/* ---- Fermat helpers (contour_tracer.py with _ShiftedPsi) ----
 * phi(x) = 0.5*((x1-y)^2 + x2^2) - sum_psi - phi_shift   (offset variable) */
static inline double fermat_val(const wo_comp_t *c,int n,double y,double sh,
                                double x1,double x2){
    double ps,g1,g2; lens_psi_grad(c,n,x1,x2,&ps,&g1,&g2);
    return 0.5*((x1-y)*(x1-y)+x2*x2) - ps - sh;
}
static inline void fermat_grad(const wo_comp_t *c,int n,double y,
                               double x1,double x2,double *f1,double *f2){
    double ps,g1,g2; lens_psi_grad(c,n,x1,x2,&ps,&g1,&g2);
    *f1 = x1 - y - g1;  *f2 = x2 - g2;
}

/* project_to_level_set: Newton along grad onto {phi=tau}. */
static int project(const wo_comp_t *c,int n,double y,double sh,double tau,
                   double *x1,double *x2,int max_iter,double tol){
    double a=*x1,b=*x2;
    for(int k=0;k<max_iter;k++){
        double f=fermat_val(c,n,y,sh,a,b)-tau;
        if(fabs(f)<tol){*x1=a;*x2=b;return 1;}
        double g1,g2; fermat_grad(c,n,y,a,b,&g1,&g2);
        double g2n=g1*g1+g2*g2;
        if(g2n<1e-30){*x1=a;*x2=b;return 0;}
        a-=(f/g2n)*g1; b-=(f/g2n)*g2;
    }
    *x1=a;*x2=b;return 0;
}

/* adaptive ds, identical to contour_tracer._adaptive_ds */
static inline double adaptive_ds(double x1,double x2,double gn,
        const double *subc,const double *subrs,int nsub,
        double ds_max,double ds_min,double safety,double sub_factor,
        double curv_factor,double sub_prox){
    double cand=ds_max;
    if(nsub>0){
        double best=-1;
        for(int i=0;i<nsub;i++){
            double dx=subc[2*i]-x1, dy=subc[2*i+1]-x2;
            double d=sqrt(dx*dx+dy*dy), rs=subrs[i];
            if(d < sub_prox*rs){
                double ls1=rs*sub_factor, ls2=d*0.5*sub_factor;
                double ls=ls1>ls2?ls1:ls2;
                if(best<0||ls<best) best=ls;
            }
        }
        if(best>=0 && best<cand) cand=best;
    }
    if(gn>1e-20){ double cv=curv_factor/gn; if(cv<cand) cand=cv; }
    double ds=cand*safety; if(ds<ds_min) ds=ds_min;
    if(ds>ds_max) ds=ds_max;
    return ds;
}

/* trace_closed_contour. Returns I; sets *closed,*escaped,*nsteps.
 * Retained for reference; the saddle now uses the GLoW-faithful
 * GSL conditional-driver open-arc integrator (sad_halfarc_cond). */
__attribute__((unused))
static double trace_contour(const wo_comp_t *c,int n,double y,double sh,
        double tau,double xs1,double xs2,int dir_sign,
        const double *subc,const double *subrs,int nsub,
        double ds_max,double ds_min,double safety,double sub_factor,
        double curv_factor,double sub_prox,double R_outer,
        int max_steps,int proj_iter,double proj_tol,double close_tol_factor,
        int *closed,int *escaped,int *nsteps){
    *closed=0;*escaped=0;*nsteps=0;
    double x0a=xs1,x0b=xs2;
    if(!project(c,n,y,sh,tau,&x0a,&x0b,proj_iter,proj_tol)) return 0.0;
    double xa=x0a,xb=x0b, I=0.0, ds_init=-1.0;
    for(int step=0;step<max_steps;step++){
        double g1,g2; fermat_grad(c,n,y,xa,xb,&g1,&g2);
        double gn=sqrt(g1*g1+g2*g2);
        if(gn<1e-20) break;
        double t1=dir_sign*(-g2)/gn, t2=dir_sign*(g1)/gn;
        double ds=adaptive_ds(xa,xb,gn,subc,subrs,nsub,ds_max,ds_min,
                              safety,sub_factor,curv_factor,sub_prox);
        if(ds_init<0) ds_init=ds;
        double pa=xa+ds*t1, pb=xb+ds*t2;
        if(!project(c,n,y,sh,tau,&pa,&pb,proj_iter,proj_tol)) break;
        double da=pa-xa, db=pb-xb;
        double dact=sqrt(da*da+db*db);
        double gd=gn>1e-30?gn:1e-30;
        I += dact/gd;
        (*nsteps)++;
        double rr=(pa-x0a)*(pa-x0a)+(pb-x0b)*(pb-x0b);
        if(step>20 && sqrt(rr) < close_tol_factor*ds_init){*closed=1;break;}
        if(sqrt(pa*pa+pb*pb) > R_outer){*escaped=1;break;}
        xa=pa; xb=pb;
    }
    return I;
}

/* ============================================================
 * GLoW-faithful GSL adaptive iso-Fermat contour integrator
 * (port of GLoW_public/wrapper/glow_lib/source/single_contour_lib.c
 *  integrate_contour + integrate_contour_robust). Used for the
 *  MINIMUM path. GSL's embedded error-controlled RK auto-refines
 *  the step at high curvature (the elongated WO ellipse's short
 *  axis), so the pure-quadratic residual -> machine zero (kills the
 *  seed-universal ring that the hand-rolled fixed arc-step left).
 *  The subs are ordinary lens components in c[]; the ODE grad sees
 *  them and GSL adapts automatically (no adaptive_ds/sub_factor).
 * ============================================================ */

typedef struct {
    const wo_comp_t *c; int n; double y; double x01, x02;
    void *pCond;   /* saddle conditional-driver stop (NULL for minimum) */
} c_ode_p;

/* standard alpha-param system (GLoW system_contour): u=[R,I],
 * indep alpha; x = x0 + R(cos a, sin a). */
static int sys_contour_std(double a,const double u[],double f[],void *pp){
    c_ode_p *p=(c_ode_p*)pp;
    double R=u[0];
    if(R<=0.0) return GSL_EBADFUNC;
    double ca=cos(a), sa=sin(a);
    double g1,g2;
    fermat_grad(p->c,p->n,p->y,p->x01+R*ca,p->x02+R*sa,&g1,&g2);
    double Dx1=R*ca, Dx2=R*sa;
    double dphi_R=(Dx1*g1+Dx2*g2)/R;
    double dphi_a=-Dx2*g1+Dx1*g2;
    if(dphi_R < 1e-12) return GSL_EBADFUNC;   /* -> robust */
    f[0]=-dphi_a/dphi_R;
    f[1]=R/dphi_R;
    return GSL_SUCCESS;
}

/* robust sigma-param system (GLoW system_contour_robust):
 * u=[R,I,alpha], indep sigma; no division by dphi_R. */
static int sys_contour_rob(double t,const double u[],double f[],void *pp){
    (void)t; c_ode_p *p=(c_ode_p*)pp;
    double R=u[0], a=u[2];
    if(R<=0.0) return GSL_EBADFUNC;
    double ca=cos(a), sa=sin(a);
    double g1,g2;
    fermat_grad(p->c,p->n,p->y,p->x01+R*ca,p->x02+R*sa,&g1,&g2);
    double Dx1=R*ca, Dx2=R*sa;
    f[0]=-(-Dx2*g1+Dx1*g2);
    f[1]=R;
    f[2]=(Dx1*g1+Dx2*g2)/R;
    return GSL_SUCCESS;
}

/* R_ini at alpha=0: Newton on phi(x0+R,x02)=s, bracket fallback. */
static double find_R_ini(const wo_comp_t *c,int n,double y,double sh,
                         double s,double x01,double x02,
                         double r_guess,int it){
    double R=r_guess>1e-9?r_guess:1e-3;
    for(int k=0;k<it;k++){
        double f=fermat_val(c,n,y,sh,x01+R,x02)-s;
        double g1,g2; fermat_grad(c,n,y,x01+R,x02,&g1,&g2);
        if(fabs(g1)<1e-30) break;
        double Rn=R-f/g1;
        if(Rn<=0.0) Rn=0.5*R;
        if(fabs(Rn-R)<1e-13*(1.0+fabs(R))){ R=Rn; break; }
        R=Rn;
    }
    if(R>0.0 && fabs(fermat_val(c,n,y,sh,x01+R,x02)-s)
                < 1e-7*(1.0+fabs(s))) return R;
    double lo=1e-6, hi=fmax(2.0*r_guess,1.0);
    double flo=fermat_val(c,n,y,sh,x01+lo,x02)-s;
    double fhi=fermat_val(c,n,y,sh,x01+hi,x02)-s;
    int it2=0;
    while(flo*fhi>0.0 && it2++<80){ hi*=1.7;
        fhi=fermat_val(c,n,y,sh,x01+hi,x02)-s; }
    if(flo*fhi>0.0) return -1.0;
    for(int k=0;k<100;k++){
        double mid=0.5*(lo+hi);
        double fm=fermat_val(c,n,y,sh,x01+mid,x02)-s;
        if(fm*flo<=0.0){ hi=mid; } else { lo=mid; flo=fm; }
        if(hi-lo<1e-13*(1.0+hi)) break;
    }
    return 0.5*(lo+hi);
}

/* GLoW-faithful closed minimum contour: returns I(s); *closed set.
 * epsabs=epsrel=tol (GSL embedded error control); h0 initial step. */
static double contour_gsl_min(const wo_comp_t *c,int n,double y,double sh,
        double s,double x01,double x02,double r_guess,
        double tol,double h0,int it_Rini,int *closed){
    *closed=0;
    double R_ini=find_R_ini(c,n,y,sh,s,x01,x02,r_guess,it_Rini);
    if(!(R_ini>0.0) || !isfinite(R_ini)) return 0.0;
    c_ode_p p={c,n,y,x01,x02,NULL};

    gsl_odeiv2_system sys={sys_contour_std,NULL,2,&p};
    gsl_odeiv2_driver *d=gsl_odeiv2_driver_alloc_y_new(
        &sys,gsl_odeiv2_step_rk8pd,h0,tol,tol);
    double u[2]={R_ini,0.0}, a=0.0;
    int st=gsl_odeiv2_driver_apply(d,&a,2.0*M_PI,u);
    gsl_odeiv2_driver_free(d);
    if(st==GSL_SUCCESS && isfinite(u[1]) && u[0]>0.0){
        if(fabs(u[0]/R_ini-1.0) < 1e-2) *closed=1;
        return u[1];
    }

    gsl_odeiv2_system sysr={sys_contour_rob,NULL,3,&p};
    gsl_odeiv2_driver *dr=gsl_odeiv2_driver_alloc_y_new(
        &sysr,gsl_odeiv2_step_rk8pd,h0,tol,tol);
    double ur[3]={R_ini,0.0,0.0}, sig=0.0;
    double sig_max=1e4*(R_ini+1.0); int ok=0;
    for(int seg=0; seg<20000 && sig<sig_max; seg++){
        int s2=gsl_odeiv2_driver_apply(dr,&sig,sig+0.05*M_PI,ur);
        if(s2!=GSL_SUCCESS || !isfinite(ur[2])) break;
        if(ur[2]>=2.0*M_PI){ ok=1; break; }
    }
    gsl_odeiv2_driver_free(dr);
    if(ok && isfinite(ur[1]) && ur[0]>0.0){
        if(fabs(ur[0]/R_ini-1.0) < 5e-2) *closed=1;
        return ur[1];
    }
    return 0.0;
}

/* ---- per-s drivers (replicate solver_rigorous exactly) ---- */

/* minimum: GLoW-faithful GSL adaptive closed-contour integrator.
 * Returns I; *closed set. Signature unchanged (ABI stable): the
 * old fixed-step knobs are remapped -- ptol_fac -> GSL
 * epsabs=epsrel, ds_div -> initial alpha step h0, proj_iter ->
 * R_ini Newton iters. The heuristic-step params (xav, sub
 * arrays, curv, safety, etc.) are unused: GSL error control
 * supersedes the hand-rolled arc-step. */
double wo_min_one_s(const wo_comp_t *c,int n,double y,double sh,double s,
        double xc1,double xc2,double xav1,double xav2,
        double lam_min,double lam_max,
        const double *subc,const double *subrs,int nsub,
        double ds_max_opt,double safety,double sub_factor,
        double curv_factor,double sub_prox,double R_outer,
        int max_steps,double close_tol_factor,
        double ds_div,double ptol_fac,int proj_iter,int *closed){
    (void)xav1;(void)xav2;(void)lam_max;(void)subc;(void)subrs;
    (void)nsub;(void)ds_max_opt;(void)safety;(void)sub_factor;
    (void)curv_factor;(void)sub_prox;(void)R_outer;(void)max_steps;
    (void)close_tol_factor;
    double tol = ptol_fac>0.0 ? ptol_fac : 1e-9;
    double h0  = ds_div>0.0 ? (2.0*M_PI/ds_div) : 1e-3;
    double r_guess = sqrt(2.0*s/(lam_min>1e-30?lam_min:1e-30));
    return contour_gsl_min(c,n,y,sh,s,xc1,xc2,r_guess,
                           tol,h0,proj_iter>0?proj_iter:200,closed);
}

/* ============================================================
 * GLoW-faithful conditional-driver open-arc saddle integrator
 * (port of GLoW_public/.../single_contour_lib.c
 *  integrate_contour_robust + ode_tools.c
 *  gsl_odeiv2_driver_alloc_conditional_new). The σ-robust system
 *  (no dphi_R division) is safe through the saddle; a CUSTOM GSL
 *  control type detects the sign change of a bracketing condition
 *  between accepted steps and refines h to land exactly on it,
 *  then the system fn returns ODE_COND_MET so driver_apply stops
 *  AT the escape |x|=R_cut (NOT a fixed-Δσ segment loop, which ran
 *  away). This is what the minimum-validated philosophy needs for
 *  the open saddle arc. ode_tools.c is GLoW-source (a standard-GSL
 *  control wrapper), ported here verbatim sans the GSL error
 *  handler (plain returns, no aborts).
 * ============================================================ */

#define ODE_COND_MET 37
#define CT_TRUE  1
#define CT_FALSE 0
#define CT_SIGN(x) ((x) >= 0.0 ? 1 : -1)

typedef struct {
    char cond_met, cond_initialized;
    double cond_old, tol_brack, tol_add, n_reduce_h;
    double (*brack_cond)(const double y[], const double dydt[], void *pCond);
    char (*add_cond)(const double y[], const double dydt[], void *pCond);
    void *params;
} pCondODE;

static int check_pCond(void *pCond){
    pCondODE *pc=(pCondODE*)pCond;
    if(pc!=NULL && pc->cond_met==CT_TRUE) return ODE_COND_MET;
    return GSL_SUCCESS;
}

typedef struct {
    pCondODE *p;
    gsl_odeiv2_control *std_c;
} cond_control_state_t;

static int control_set_driver_null(void *vs,const gsl_odeiv2_driver *d){
    (void)vs;(void)d; return GSL_SUCCESS;
}
static void *cond_control_alloc(void){
    return malloc(sizeof(cond_control_state_t));
}
static int cond_control_init(void *vs,double ea,double er,
                             double ay,double ad){
    cond_control_state_t *s=(cond_control_state_t*)vs;
    s->std_c=gsl_odeiv2_control_standard_new(ea,er,ay,ad);
    return GSL_SUCCESS;
}
static int cond_control_errlevel(void *vs,const double y,const double dydt,
                                 const double h,const size_t ind,
                                 double *errlev){
    cond_control_state_t *s=(cond_control_state_t*)vs;
    return gsl_odeiv2_control_errlevel(s->std_c,y,dydt,h,ind,errlev);
}
static void cond_control_free(void *vs){
    cond_control_state_t *s=(cond_control_state_t*)vs;
    gsl_odeiv2_control_free(s->std_c);
    free(s);
}
/* the heart: after the std hadjust, if the step is accepted detect a
 * sign change of brack_cond; if within tol_brack -> cond_met, else
 * reduce h and reject so we converge onto the crossing. */
static int cond_control_hadjust(void *vs,size_t dim,unsigned int ord,
        const double y[],const double yerr[],const double yp[],double *h){
    char add_met; int status; double condition;
    cond_control_state_t *s=(cond_control_state_t*)vs;
    pCondODE *p=s->p;
    gsl_odeiv2_control *c=s->std_c;
    status=c->type->hadjust(c->state,dim,ord,y,yerr,yp,h);
    if(status!=GSL_ODEIV_HADJ_DEC && p!=NULL){
        condition=p->brack_cond(y,yp,p);
        if(p->cond_initialized==CT_FALSE){
            p->cond_old=condition; p->cond_initialized=CT_TRUE;
        }
        if(CT_SIGN(condition)!=CT_SIGN(p->cond_old)){
            if(fabs(condition)<p->tol_brack){
                if(p->add_cond!=NULL) add_met=p->add_cond(y,yp,p);
                else add_met=CT_TRUE;
                if(add_met==CT_TRUE) p->cond_met=CT_TRUE;
                else p->cond_old=condition;
            } else {
                *h=*h/p->n_reduce_h;
                status=GSL_ODEIV_HADJ_DEC;
            }
        }
    }
    return status;
}
static const gsl_odeiv2_control_type cond_control_type = {
    "conditional", &cond_control_alloc, &cond_control_init,
    &cond_control_hadjust, &cond_control_errlevel,
    &control_set_driver_null, &cond_control_free
};
static gsl_odeiv2_control *ct_control_conditional_new(
        double ea,double er,pCondODE *p){
    gsl_odeiv2_control *c=gsl_odeiv2_control_alloc(&cond_control_type);
    if(c==NULL) return NULL;
    if(gsl_odeiv2_control_init(c,ea,er,1.0,0.0)!=GSL_SUCCESS){
        gsl_odeiv2_control_free(c); return NULL;
    }
    ((cond_control_state_t*)c->state)->p=p;
    return c;
}
static gsl_odeiv2_driver *ct_driver_alloc(
        const gsl_odeiv2_system *sys,double hstart,
        const gsl_odeiv2_step_type *T){
    if(sys==NULL) return NULL;
    gsl_odeiv2_driver *st=(gsl_odeiv2_driver*)calloc(
        1,sizeof(gsl_odeiv2_driver));
    if(st==NULL) return NULL;
    size_t dim=sys->dimension;
    if(dim==0){ free(st); return NULL; }
    st->sys=sys;
    st->s=gsl_odeiv2_step_alloc(T,dim);
    if(st->s==NULL){ free(st); return NULL; }
    st->e=gsl_odeiv2_evolve_alloc(dim);
    if(st->e==NULL){ gsl_odeiv2_step_free(st->s); free(st); return NULL; }
    if(!(hstart>0.0 || hstart<0.0)){
        gsl_odeiv2_evolve_free(st->e); gsl_odeiv2_step_free(st->s);
        free(st); return NULL;
    }
    st->h=hstart; st->hmin=0.0; st->hmax=DBL_MAX;
    st->nmax=0; st->n=0; st->c=NULL;
    return st;
}
static gsl_odeiv2_driver *ct_driver_alloc_conditional_new(
        const gsl_odeiv2_system *sys,const gsl_odeiv2_step_type *T,
        double hstart,double ea,double er,pCondODE *p){
    gsl_odeiv2_driver *st=ct_driver_alloc(sys,hstart,T);
    if(st==NULL) return NULL;
    st->c=ct_control_conditional_new(ea,er,p);
    if(st->c==NULL){ gsl_odeiv2_driver_free(st); return NULL; }
    gsl_odeiv2_step_set_driver(st->s,st);
    gsl_odeiv2_evolve_set_driver(st->e,st);
    gsl_odeiv2_control_set_driver(st->c,st);
    return st;
}

/* saddle escape bracket: |x - 0| - R_cut (sign - -> + at escape),
 * x from (R=u[0], alpha=u[2]) about x0 carried in pCond->params. */
typedef struct { double x01, x02, R_cut; } sad_cond_p;
static double sad_escape_brack(const double y[],const double dydt[],
                               void *vpc){
    (void)dydt;
    pCondODE *pc=(pCondODE*)vpc;
    sad_cond_p *sp=(sad_cond_p*)pc->params;
    double R=y[0], a=y[2];
    double x1=sp->x01+R*cos(a), x2=sp->x02+R*sin(a);
    return sqrt(x1*x1+x2*x2) - sp->R_cut;
}

/* σ-robust system for the saddle (GLoW system_contour_robust):
 * u=[R,I,alpha]; no division by dphi_R. Calls check_pCond so the
 * conditional driver can stop at escape; |alpha|>100 safeguard. */
static int sys_sad_rob(double t,const double u[],double f[],void *pp){
    (void)t; c_ode_p *p=(c_ode_p*)pp;
    double R=u[0], a=u[2];
    if(R<=0.0) return GSL_EBADFUNC;
    double ca=cos(a), sa=sin(a);
    double g1,g2;
    fermat_grad(p->c,p->n,p->y,p->x01+R*ca,p->x02+R*sa,&g1,&g2);
    double Dx1=R*ca, Dx2=R*sa;
    f[0]=-(-Dx2*g1+Dx1*g2);
    f[1]=R;
    f[2]=(Dx1*g1+Dx2*g2)/R;
    if(fabs(a) > 100.0) return GSL_FAILURE;
    return check_pCond(p->pCond);
}

/* One open saddle half-arc, GLoW conditional-driver: integrate σ
 * (sign = dir) from waist (R0,α0) about x_sad until |x| crosses
 * R_cut (ODE_COND_MET). Returns the (positive) arc contribution;
 * *escaped=1 iff the conditional stop fired. */
static double sad_halfarc_cond(c_ode_p *p,double R0,double a0,
        double R_cut,double tol,double h0,int dir,int *escaped){
    *escaped=0;
    pCondODE pc;
    pc.cond_met=CT_FALSE; pc.cond_initialized=CT_FALSE;
    pc.cond_old=0.0; pc.n_reduce_h=10.0;
    pc.tol_brack=1e-6*(R_cut>1.0?R_cut:1.0);
    pc.tol_add=10.0*pc.tol_brack;
    pc.brack_cond=sad_escape_brack; pc.add_cond=NULL;
    sad_cond_p scp={p->x01,p->x02,R_cut};
    pc.params=&scp;
    p->pCond=&pc;

    gsl_odeiv2_system sys={sys_sad_rob,NULL,3,p};
    double hh = dir>0 ? h0 : -h0;
    gsl_odeiv2_driver *d=ct_driver_alloc_conditional_new(
        &sys,gsl_odeiv2_step_rk8pd,hh,tol,tol,&pc);
    double I=0.0;
    if(d!=NULL){
        /* Hard step cap: ct_driver_alloc leaves nmax=0 (UNLIMITED), so
         * the single driver_apply spins forever on rare (seed,s) where
         * the escape condition is never met and the step collapses
         * (seed1 s=+2070, seed3 s=-1e-3). With nmax set, driver_apply
         * returns GSL_EMAXITER, *escaped stays 0, the point is ok=0 and
         * filled downstream. Converged points are unaffected. */
        d->nmax = 20000UL;
        double u[3]={R0,0.0,a0}, sg=0.0;
        double sgf = dir>0 ? 1.0e7 : -1.0e7;
        int st=gsl_odeiv2_driver_apply(d,&sg,sgf,u);
        if((st==ODE_COND_MET || pc.cond_met==CT_TRUE)
           && isfinite(u[1]) && isfinite(u[0])){
            *escaped=1;
            I = (dir>0)? u[1] : -u[1];
        }
        gsl_odeiv2_driver_free(d);
    }
    p->pCond=NULL;
    return I;
}

/* saddle: GLoW-faithful GSL conditional-driver open-arc integrator
 * (replaces the hand-rolled fixed-step trace_contour the pure-quad
 * gate showed floors at rho_rms~5e-3 / degenerates under SAD_ACC).
 * 2 waist points x 2 σ-directions, escape-required. ABI unchanged:
 * ptol_fac -> GSL epsabs=epsrel tol; ds_div -> initial σ step h0;
 * proj_iter -> waist-projection Newton iters. The heuristic-step
 * params (ds_max_opt/safety/sub_factor/sub_prox/close_tol_factor,
 * subc/subrs: subs are ordinary c[] components the ODE grad sees)
 * are unused -- GSL error control supersedes the hand arc-step.
 * Mirrors _trace_saddle_one_s. Returns I_tot; *ok = both waist
 * branches escaped. */
double wo_saddle_one_s(const wo_comp_t *c,int n,double y,double sh,double s,
        double xsad1,double xsad2,double lam_pos,double lam_neg,
        double ep1,double ep2,double en1,double en2,
        const double *subc,const double *subrs,int nsub,
        double R_cut,double ds_max_opt,double safety,double sub_factor,
        double sub_prox,double close_tol_factor,
        double ds_div,double ptol_fac,int proj_iter,int *ok){
    (void)ds_max_opt;(void)safety;(void)sub_factor;(void)sub_prox;
    (void)close_tol_factor;(void)subc;(void)subrs;(void)nsub;
    *ok=0;
    double aval=fabs(s);
    double ptol=(ptol_fac>0.0?ptol_fac:1e-7)*(aval>1.0?aval:1.0);
    double tol = ptol_fac>0.0 ? ptol_fac : 1e-9;
    double h0  = ds_div>0.0 ? (R_cut/ds_div) : 1e-2;
    if(h0<1e-5) h0=1e-5; if(h0>0.1) h0=0.1;
    int it_proj = proj_iter>0 ? proj_iter : 300;
    double r,w1,w2;
    if(s>0.0){ r=sqrt(2.0*s/lam_pos); w1=ep1; w2=ep2; }
    else     { r=sqrt(2.0*(-s)/(-lam_neg)); w1=en1; w2=en2; }
    c_ode_p p={c,n,y,xsad1,xsad2,NULL};
    double I_tot=0.0; int n_ok=0;
    for(int sg=0;sg<2;sg++){
        double sign=sg==0?1.0:-1.0;
        double a=xsad1+sign*r*w1, b=xsad2+sign*r*w2;
        if(!project(c,n,y,sh,s,&a,&b,it_proj,ptol)) continue;
        double R0=sqrt((a-xsad1)*(a-xsad1)+(b-xsad2)*(b-xsad2));
        double a0=atan2(b-xsad2,a-xsad1);
        if(!(R0>0.0) || !isfinite(R0)) continue;
        int branch_ok=0;
        for(int di=0;di<2;di++){
            int d = di==0? +1 : -1;
            int esc;
            double I=sad_halfarc_cond(&p,R0,a0,R_cut,tol,h0,d,&esc);
            if(esc && isfinite(I)){ I_tot+=I; branch_ok=1; }
        }
        if(branch_ok) n_ok++;
    }
    *ok = (n_ok==2)?1:0;
    return I_tot;
}
