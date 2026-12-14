"""Regression tests for the minimum-image tail correction.

Regression anchor (2026-07-16): ``compute_minimum_fw_wo``'s nested
``_tail()`` references ``_logtail_ft`` / ``_const_tail_ft``, which were
defined only in ``sazanami_lib.saddle`` and never imported by
``sazanami_lib.minimum`` — so every call with the default
``tail_correct=True`` and >=8 finite R(s) points raised ``NameError``.
The path went unexercised in production (min_method='glow' is the
production minimum engine) until a downstream analysis first called it
end-to-end. Both helpers now live in ``sazanami_lib.core`` (saddle.py
must stay droppable for a minimum-only build, so minimum.py cannot
import from it); these tests pin the shared import surface and run
``compute_minimum_fw_wo`` end-to-end through the default tail path on a
synthetic lens.

pytest-compatible ``test_*`` functions PLUS a ``__main__`` runner
(pytest is optional).  Run standalone::

  OMP_NUM_THREADS=1 python sazanami_lib/tests/test_minimum_tail.py
"""
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import sazanami_lib.core as core                  # noqa: E402
import sazanami_lib.minimum as minimum            # noqa: E402
import sazanami_lib.saddle as saddle              # noqa: E402
import sazanami_lib.solver_rigorous as sr         # noqa: E402

# End-to-end knobs: accuracy is irrelevant here (the test guards the
# code PATH, not the numerics), so the trace is deliberately coarse.
DS_DIV_COARSE = 150.0     # vs production MIN_ACC ds_div=2000
N_S = 12                  # >= 8 finite R(s) points engage _tail's fit
S_LO, S_HI = 1e-2, 20.0
W_GRID = np.geomspace(0.1, 5.0, 40)


class _GaussianBumpLens:
    """Weak circular Gaussian bump, psi = A exp(-r^2 / 2 sigma^2).

    Minimal duck-typed stand-in for a GLoW lens: the pure-Python tracer
    only needs psi / dpsi_vec / ddpsi_vec. A=0.05 keeps the Fermat
    Hessian positive definite everywhere (single minimum, all contours
    closed) while making R(s) = I - 2*pi*sqrt(mu) genuinely nonzero, so
    the tail fit runs on real structure.
    """

    def __init__(self, A: float = 0.05, sigma: float = 1.0):
        self.A = float(A)
        self.s2 = float(sigma) ** 2

    def psi(self, x1, x2):
        return self.A * np.exp(-(x1 * x1 + x2 * x2) / (2.0 * self.s2))

    def dpsi_vec(self, x1, x2):
        e = self.psi(x1, x2)
        return (-x1 * e / self.s2, -x2 * e / self.s2)

    def ddpsi_vec(self, x1, x2):
        e = self.psi(x1, x2)
        d11 = e * (x1 * x1 / self.s2 - 1.0) / self.s2
        d12 = e * (x1 * x2 / self.s2) / self.s2
        d22 = e * (x2 * x2 / self.s2 - 1.0) / self.s2
        return (d11, d12, d22)


class _WoStub:
    """The compute_minimum_fw_wo-facing slice of WaveOpticsMicroLens."""

    image_type = "minimum"

    def __init__(self, Psi, y_W: float):
        self.Psi_GO_WO = Psi
        self.Psi_full_WO = Psi
        self.y_W = float(y_W)
        self.sub_centers_WO = None
        self.sub_rs_WO = None
        self.n_wo_subs = 0
        self.beta = 1.0
        self.xi0_WO = 1.0


def _run_min_fw(tail_correct: bool, w_grid: np.ndarray = W_GRID):
    """compute_minimum_fw_wo on the synthetic lens, pure-Python tracer."""
    wo = _WoStub(_GaussianBumpLens(), y_W=0.3)
    use_c_saved = minimum.USE_C
    ds_div_saved = core.MIN_ACC["ds_div"]
    minimum.USE_C = False        # C path needs a real GLoW lens
    core.MIN_ACC["ds_div"] = DS_DIV_COARSE
    try:
        return minimum.compute_minimum_fw_wo(
            wo, w_grid, s_lo=S_LO, s_hi=S_HI, n_s=N_S,
            tail_correct=tail_correct)
    finally:
        minimum.USE_C = use_c_saved
        core.MIN_ACC["ds_div"] = ds_div_saved


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_tail_helpers_shared_import_surface():
    """core owns _logtail_ft/_const_tail_ft; minimum, saddle and the
    solver_rigorous shim all expose the SAME objects (the NameError
    regression was minimum.py lacking these names entirely)."""
    for mod in (minimum, saddle, sr):
        assert mod._logtail_ft is core._logtail_ft, mod.__name__
        assert mod._const_tail_ft is core._const_tail_ft, mod.__name__


def test_logtail_c0_matches_const_tail():
    """Documented consistency: _logtail_ft(a0, c=0) == _const_tail_ft(a0)."""
    w = np.geomspace(0.01, 30.0, 50)
    np.testing.assert_allclose(
        core._logtail_ft(0.7, 0.0, 25.0, w),
        core._const_tail_ft(0.7, 25.0, w),
        rtol=0.0, atol=1e-14)


def test_compute_minimum_fw_wo_default_tail_end_to_end():
    """End-to-end compute_minimum_fw_wo with tail_correct=True (the
    default). Before the fix this raised NameError('_logtail_ft')."""
    res = _run_min_fw(tail_correct=True)
    for name, F in (("F_full", res.F_full), ("F_GO", res.F_GO)):
        assert F.shape == W_GRID.shape, name
        assert np.all(np.isfinite(F)), name
    # loose physics sanity: a weak (A=0.05) bump keeps |F| near the
    # unlensed unity envelope — catches garbage, not precision
    assert np.all(np.abs(res.F_GO) > 0.3)
    assert np.all(np.abs(res.F_GO) < 3.0)
    # identical GO/full lens (no subs) => identical per-lens recipe
    np.testing.assert_allclose(res.F_full, res.F_GO, rtol=1e-8)


def test_tail_correction_actually_engages():
    """The default tail path must CHANGE F(w) relative to
    tail_correct=False (guards against a future silent 'return 0.0')."""
    F_tail = _run_min_fw(tail_correct=True).F_GO
    F_notail = _run_min_fw(tail_correct=False).F_GO
    assert np.max(np.abs(F_tail - F_notail)) > 1e-10


def test_minimum_fw_is_self_referenced():
    """Regression (2026-07-17): F_full/F_GO must
    be self-referenced to each image's own arrival time — NO baked-in
    e^{i w img.phi} reference phase. Before the fix the factor was
    applied unconditionally, so any nonzero img.phi wound the phase
    across the band (full ±180° scatter at production w-ranges) and
    inflated a downstream rho_min (which assumes minimum
    F_GO = sqrt(mu), real) by ~200x.

    On this lens phi_full = -0.0479, so the OLD convention winds up to
    max(w)*|phi| = 1.44 rad at w=30 while the genuine (self-referenced)
    modulation phase measures 0.027 rad — the 0.1 rad threshold cleanly
    separates the two regimes with >10x margin each way."""
    w_wide = np.geomspace(0.1, 30.0, 60)
    res = _run_min_fw(tail_correct=True, w_grid=w_wide)
    # the test only has teeth if the reference phi is genuinely nonzero
    assert abs(res.phi_full) > 0.01, res.phi_full
    assert np.max(np.abs(w_wide * res.phi_full)) > 1.0   # old-bug winding
    for name, F in (("F_full", res.F_full), ("F_GO", res.F_GO)):
        max_ang = float(np.max(np.abs(np.angle(F))))
        assert max_ang < 0.1, f"{name}: max|angle|={max_ang:.4f} rad"


if __name__ == "__main__":
    n_fail = 0
    for fn in (test_tail_helpers_shared_import_surface,
               test_logtail_c0_matches_const_tail,
               test_compute_minimum_fw_wo_default_tail_end_to_end,
               test_tail_correction_actually_engages,
               test_minimum_fw_is_self_referenced):
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            n_fail += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    sys.exit(1 if n_fail else 0)
