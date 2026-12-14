# Changelog

## v1.1.0 -- code behind Paper II (arXiv:2606.21519)

### Added
- **Saddle image.** `sazanami_lib/saddle.py`: patch-localized contour trace of
  I(s), analytic geometric-optics (quadratic) subtraction with the exact
  `F_q = -i sqrt(mu)`, and a parameter-free analytic far-field tail set by the
  enclosed subhalo monopole (`compute_saddle_fw_clean`, the production recipe).
- `compute_wo_realization(images=("minimum", "saddle"))` is the new default;
  `saddle_overrides` passes options to the saddle recipe.
- `run_prod_fw.py` computes and saves both images (`sad_*` keys, including
  `sad_FGO`, `sad_phifull`, the traced I(s) and the per-image catalog) plus the
  macro-level heavy-subhalo catalog (`heavy_*`).
- `run_prod_fw.py` environment overrides `PROD_OUTDIR`, `PROD_RSAMPLE` and
  `PROD_YSRC`. The Paper II fiducial uses `PROD_RSAMPLE=1.0`; the default 2.0
  is the convergence-doubling test.
- `wo_frame`: per-subhalo far-field monopole `sub_Mt_WO`, used by the saddle tail.
- Validation: `validate/run_production_saddle_fw_glow10seed.py` (saddle F(w)
  vs GLoW `Fw_FFT_C`, 10 seeds) and `validate/run_wo_saddle_glowFT_gate.py`.
- Regression tests: `sazanami_lib/tests/test_minimum_tail.py`.

### Fixed
- `sashimi_c.py`: `dDdz` used `OmegaM * h**-2` in `Omega_Lambda(z)`; now
  `OmegaL / (OmegaL + OmegaM (1+z)^3)`. `Na_calc` is now evaluated on the
  `m_200` accretion-mass grid consistently.
- `compute_minimum_fw_wo` (the bespoke minimum, `min_method='bespoke'`; not the
  default GLoW minimum): the tail helpers `_const_tail_ft`/`_logtail_ft` are now
  defined in `core.py` (they were missing, raising `NameError` on the default
  tail path), and the per-image F(w) is self-referenced to its own arrival time
  (a spurious `exp(i w phi)` reference phase was removed).

## v1.0.0 -- minimum image (Paper I)

Initial release: minimum-image wave-optics F(w) with CDM subhalos.
