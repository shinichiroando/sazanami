<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-on-dark.svg">
    <img src="assets/logo.svg" alt="sazanami" width="380">
  </picture>
</p>

# SAZANAMI

**SAZANAMI** — *Strong-lensing Amplification at Z, Arrival-time Numerics and
Modulation Imprints.* Also *sazanami* (漣), "ripples" -- the wave-optics
modulation this code computes -- its ending *-mi* echoing **SASHIMI**, the
subhalo model it builds on, a nod to the dark-matter substructure that makes
the ripples.

---

`sazanami` computes the wave-optics amplification factor F(w) of a strongly
lensed gravitational wave, **image by image** (the minimum and the saddle),
when the macro image is perturbed by a population of cold-dark-matter subhalos.
It targets the imprint of substructure on lensed massive-black-hole-binary
signals in the LISA band.

**v1.1.0** is the code behind Paper II (arXiv:2606.21519), which adds the
saddle image to the minimum-only v1.0.0 used for Paper I.

The pipeline:

- builds a macro lens (host NFW + brightest-cluster-galaxy SIS + heavy
  subhalos) and finds its images (stationary points of the Fermat potential);
- draws a light-subhalo population near a chosen macro image with the
  **SASHIMI** subhalo model (bundled `sashimi_c.py`);
- computes F(w) for that image:
  - **minimum** image -- GLoW's time-/frequency-domain solvers
    (`It_SingleContour_C` + `Fw_FFT_C`), with a GSL "true-I(tau)" contour
    trace injected for accuracy;
  - **saddle** image -- a bespoke patch-localized contour trace with analytic
    geometric-optics subtraction and an analytic far-field tail, cross-checked
    against GLoW.

Subhalos use a truncated-NFW (tNFW, n=1 Baltz-Marshall-Oguri) profile, which
requires a small, purely additive **tNFW lens patch to GLoW** (see below).

## Requirements

- Python 3.11 (a conda or venv environment).
- [GLoW](https://github.com/miguelzuma/glow_public) **v0.1**, patched with the
  native tNFW lens -- **required** (see
  [GLoW_tNFW_reproducibility.md](GLoW_tNFW_reproducibility.md)).
- NumPy, SciPy, Astropy, tqdm.
- GSL (GNU Scientific Library) and a C compiler, for the bundled C extension.
- The SASHIMI subhalo model is bundled as `sashimi_c.py`
  (upstream: <https://github.com/shinichiroando/sashimi-c>).

## Installation

1. Create and activate a Python 3.11 environment with the dependencies:
   ```bash
   conda create -n sazanami python=3.11 numpy scipy astropy tqdm gsl
   conda activate sazanami
   ```
   (A venv works too; GSL may instead come from your system package manager.)

2. Install **GLoW v0.1 with the tNFW patch**. The patch is purely additive
   (no existing GLoW lens is changed) and fully scripted in
   [GLoW_tNFW_reproducibility.md](GLoW_tNFW_reproducibility.md). Without it the
   subhalo lens is unavailable and the pipeline will not run.

3. Build the C extension (the contour tracer):
   ```bash
   make -C sazanami_lib/wo_trace_c          # uses $CONDA_PREFIX for GSL
   # or pass paths explicitly:
   # make -C sazanami_lib/wo_trace_c GSL_INC=/path/include GSL_LIBDIR=/path/lib
   ```

4. `sazanami` runs directly from the source tree (no install step). Run scripts
   from the repository root, or put the root on `PYTHONPATH`:
   ```bash
   export PYTHONPATH="$PWD:$PYTHONPATH"
   python -c "import sazanami; print(sazanami.MacroLens)"
   ```

## Quick start

Compute F(w) for one Monte Carlo realization (one random subhalo draw), both
images:

```bash
python run_prod_fw.py 1            # seed 1  -> seed_001.npz
python run_prod_fw.py 2 3 4        # explicit seed list
python run_prod_fw.py              # the default seed range
```

The run uses **all available CPU cores** by default; cap it with
`PROD_NWORKERS=4 python run_prod_fw.py 1`. Each seed writes a self-contained
`seed_{NNN}.npz`; existing files are skipped, so interrupted runs resume.

Other environment overrides: `PROD_OUTDIR` (output directory), `PROD_STATUS`
(status-file name), `PROD_YSRC` (source impact parameter, default 0.1) and
`PROD_RSAMPLE` (light-subhalo sampling radius in units of R_near, default 2.0).
**The Paper II fiducial ensemble uses `PROD_RSAMPLE=1.0`**; the default 2.0 is
the convergence-doubling test of that paper:

```bash
PROD_RSAMPLE=1.0 python run_prod_fw.py 1
```

## Output

Each `seed_{NNN}.npz` holds, for both images: the frequency grid and complex
amplification (`min_w`/`min_Fw`, `sad_w`/`sad_Fw`, with the saddle GO reference
`sad_FGO`), the time-/arc-domain curves (`min_ItH`/`min_ItL`,
`sad_Ifull`/`sad_IGO`), the macro Fermat data (`*_fermat`, `*_jac`,
`*_sqrtmu`), the per-image light-subhalo catalogs (`*_m_sub`, positions,
`rs`/`rhos`/`rt`, wave-/geometric-optics flags) and the macro-level heavy
subhalo catalog (`heavy_*`). The physical frequency is `f = w * f0` with
`f0 = 3 mHz`. The saddle F(w) carries the linear macro-delay phase
`w * sad_phifull`; `dt_sec` is wall-clock time, not a physical delay. See
`run_prod_fw.py` for the exact key list.

## Validation / reproduction

`validate/` holds the cross-checks:

- `run_wo_minimum_area_arbiter_tnfw.py` -- minimum I(tau) vs a lens-agnostic
  co-area arbiter;
- `run_production_saddle_fw_glow10seed.py` -- saddle F(w) from the production
  recipe vs GLoW's own FFT (`Fw_FFT_C`) on the same traced I(s), over 10 seeds;
- `run_wo_saddle_glowFT_gate.py` -- an analytic pure-quadratic saddle I(tau)
  through GLoW's FFT, checked against the exact GO answer;
- `plot_area_arbiter_tnfw.py` -- plotting helper.

`sazanami_lib/tests/test_minimum_tail.py` holds regression tests (runs under
pytest or standalone).

## Repository layout

```
sazanami.py              top-level pipeline (MacroLens, MicroLens, F(w))
sazanami_lib/            production library
  core.py                shared WO-frame / image / FT / tracer-pool helpers
  minimum.py             minimum-image F(w) (compute_minimum_fw_wo)
  saddle.py              saddle-image F(w) (compute_saddle_fw_clean)
  solver_rigorous.py     back-compat shim (re-exports core + minimum + saddle)
  tnfw.py                n=1 tNFW math + SASHIMI mass-match
  contour_tracer.py      iso-Fermat contour primitives
  solver.py              contour-solver helpers
  wo_frame.py            wave-optics frame construction
  wo_trace_c/            GSL adaptive contour tracer (C, via ctypes)
  tests/                 regression tests
sashimi_c.py             SASHIMI subhalo model (bundled)
run_prod_fw.py           production Monte Carlo runner
validate/                validation / cross-check drivers
GLoW_tNFW_reproducibility.md   how to add the tNFW lens to GLoW
```

## The GLoW tNFW patch

`sazanami` needs a native truncated-NFW lens inside GLoW. The change is small,
purely additive, and reproduced byte-for-byte by following
[GLoW_tNFW_reproducibility.md](GLoW_tNFW_reproducibility.md). It is written and
verified against **GLoW v0.1**; a later GLoW release may need the recipe
adapted.

## License

MIT -- see [LICENSE](LICENSE). `sazanami` depends on, but does not
redistribute, GLoW (GPL-3.0); install it yourself per the patch recipe. The
bundled `sashimi_c.py` is part of SASHIMI by the same author.

## Citation

If you use `sazanami`, please cite the accompanying papers and the upstream
GLoW and SASHIMI works:

- S. Ando, *Wave-optics imprints of dark matter subhalos on strongly lensed
  gravitational waves*, [arXiv:2603.04267](https://arxiv.org/abs/2603.04267)
  (Paper I; minimum image, v1.0.0);
- S. Ando, *Wave-optics imprints of dark matter subhalos on strongly lensed
  gravitational waves. II. Saddle images and detectability*,
  [arXiv:2606.21519](https://arxiv.org/abs/2606.21519) (Paper II; v1.1.0).
