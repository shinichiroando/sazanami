<p align="center">
  <img src="assets/logo.svg" alt="sazanami" width="380">
</p>

# SAZANAMI

**SAZANAMI** — *Strong-lensing Amplification at Z, Arrival-time Numerics and
Modulation Imprints.* Also *sazanami* (漣), "ripples" -- the wave-optics
modulation this code computes -- its ending *-mi* echoing **SASHIMI**, the
subhalo model it builds on, a nod to the dark-matter substructure that makes
the ripples.

---

`sazanami` computes the wave-optics amplification factor F(w) of a strongly
lensed gravitational wave **minimum image**, when that image is perturbed by a
population of cold-dark-matter subhalos. It targets the imprint of substructure
on lensed massive-black-hole-binary signals in the LISA band.

This is **v1 (minimum-only)**; the saddle-image extension is a later release.

The pipeline:

- builds a macro lens (host NFW + brightest-cluster-galaxy SIS + heavy
  subhalos) and finds its images (stationary points of the Fermat potential);
- draws a light-subhalo population near a chosen macro image with the
  **SASHIMI** subhalo model (bundled `sashimi_c.py`);
- computes the **minimum**-image F(w) via GLoW's time-/frequency-domain
  solvers (`It_SingleContour_C` + `Fw_FFT_C`), with a GSL "true-I(tau)"
  contour trace injected for accuracy.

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

## Output

Each `seed_{NNN}.npz` holds, for the minimum image: the frequency grid and
complex amplification (`min_w`/`min_Fw`), the time-domain curves
(`min_ItH`/`min_ItL`), the macro Fermat data (`min_fermat`/`min_jac`/
`min_sqrtmu`), and the per-image light-subhalo catalog (`min_m_sub`,
positions, `rs`/`rhos`/`rt`, wave-/geometric-optics flags). See
`run_prod_fw.py` for the exact key list.

## Validation / reproduction

`validate/` holds the minimum-image cross-check:

- `run_wo_minimum_area_arbiter_tnfw.py` -- minimum I(tau) vs a lens-agnostic
  co-area arbiter;
- `plot_area_arbiter_tnfw.py` -- plotting helper.

## Repository layout

```
sazanami.py              top-level pipeline (MacroLens, MicroLens, F(w))
sazanami_lib/            production library
  core.py                shared WO-frame / image / FT / tracer-pool helpers
  minimum.py             minimum-image F(w) (compute_minimum_fw_wo)
  solver_rigorous.py     back-compat shim (re-exports core + minimum)
  tnfw.py                n=1 tNFW math + SASHIMI mass-match
  contour_tracer.py      iso-Fermat contour primitives
  solver.py              contour-solver helpers
  wo_frame.py            wave-optics frame construction
  wo_trace_c/            GSL adaptive contour tracer (C, via ctypes)
sashimi_c.py             SASHIMI subhalo model (bundled)
run_prod_fw.py           production Monte Carlo runner
validate/                minimum-image validation driver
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

If you use `sazanami`, please cite the accompanying paper (in preparation) and
the upstream GLoW and SASHIMI works.
