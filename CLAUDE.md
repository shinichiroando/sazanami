# CLAUDE.md

Guidance for Claude Code (and other AI agents) working in the **sazanami**
repository. See [README.md](README.md) for the user-facing overview.

## What this is

`sazanami` computes the wave-optics amplification factor F(w) of a strongly
lensed gravitational wave, per image (minimum and saddle), with a population
of cold-dark-matter subhalos (SASHIMI) perturbing the macro image. v1.1.0 is
the code behind Paper II (arXiv:2606.21519).

## Python environment

All Python work targets **Python 3.11** with NumPy, SciPy, Astropy, tqdm, and a
patched **GLoW v0.1** (below). Use any environment manager (conda or venv);
activate it so `python`/`pip` resolve to it. Examples assume the active
interpreter.

```bash
conda create -n sazanami python=3.11 numpy scipy astropy tqdm gsl
conda activate sazanami
```

## GLoW tNFW patch (required)

`sazanami` needs a native truncated-NFW lens in GLoW -- a small, purely
additive patch. Follow [GLoW_tNFW_reproducibility.md](GLoW_tNFW_reproducibility.md)
verbatim (verified against GLoW v0.1). Without it the subhalo lens is
unavailable and the pipeline will not run.

> Build gotcha: GLoW's `configure.py` breaks if the GLoW source path contains a
> space; build GLoW from a no-space path (the recipe explains this). This only
> affects the GLoW build, not sazanami itself.

## Build the C extension

```bash
make -C sazanami_lib/wo_trace_c       # uses $CONDA_PREFIX for GSL
```

`wo_trace_core.so` is loaded by `sazanami_lib/wo_trace_c/wo_trace_c.py` via
ctypes. Rebuild after editing `wo_trace_core.c`.

## Run

```bash
python run_prod_fw.py 1                   # one seed -> seed_001.npz
PROD_NWORKERS=4 python run_prod_fw.py 1   # cap workers (default = all cores)
PROD_RSAMPLE=1.0 python run_prod_fw.py 1  # Paper II fiducial (default 2.0 = convergence test)
```

Run single-threaded BLAS (`OMP_NUM_THREADS=1`); multiprocessing uses macOS
`spawn`, so scripts are `if __name__ == "__main__"`-guarded.

## Architecture

```
MacroLens          host NFW + BCG SIS + heavy subhalos; find_stationary_points -> images
   |
MicroLens(macro)   draws light subhalos (SASHIMI) near one macro image
   |
WaveOpticsMicroLens(micro)   computes F(w) for that image + its subhalos
```

- **Minimum** image: GLoW `It_SingleContour_C` + `Fw_FFT_C`, with a GSL
  "true-I(tau)" trace injected (`sazanami._inject_gsl_minimum_It`).
- **Saddle** image: bespoke patch-localized contour trace
  (`sazanami_lib.saddle.compute_saddle_fw_clean`) with analytic
  geometric-optics subtraction + parameter-free analytic far-field tail,
  cross-checked against GLoW.
- A subhalo is folded into the macro lens (geometric optics) when either
  `w_sub` or `w_E` exceeds `w_th_GO = 100`; only the rest enter the
  diffraction integral.
- Subhalos: n=1 tNFW (`sazanami_lib.tnfw`), SASHIMI abrupt -> n=1 mass-matched.

## Key files

| Path | Purpose |
|------|---------|
| `sazanami.py` | top-level pipeline (MacroLens / MicroLens / F(w)) |
| `sazanami_lib/core.py` | shared WO-frame / image / FT / tracer-pool helpers |
| `sazanami_lib/minimum.py` | minimum-image F(w) (`compute_minimum_fw_wo`) |
| `sazanami_lib/saddle.py` | saddle-image F(w) (`compute_saddle_fw_clean`) |
| `sazanami_lib/solver_rigorous.py` | back-compat shim (re-exports core + minimum + saddle) |
| `sazanami_lib/tnfw.py` | n=1 tNFW math + SASHIMI mass-match |
| `sazanami_lib/contour_tracer.py` | iso-Fermat contour primitives |
| `sazanami_lib/wo_frame.py` | wave-optics frame construction |
| `sazanami_lib/wo_trace_c/` | GSL adaptive contour tracer (C, ctypes) |
| `sashimi_c.py` | SASHIMI subhalo model (bundled) |
| `run_prod_fw.py` | production Monte Carlo runner |
| `validate/` | cross-check drivers (area arbiters, GLoW FFT cross-check) |
| `GLoW_tNFW_reproducibility.md` | the GLoW patch recipe |

## Gotchas

- **Do not set `DYLD_LIBRARY_PATH` for Python.** Pointing it at the conda lib
  dir makes SciPy load the wrong BLAS (`_caxpy$NEWLAPACK` not found). The Python
  process resolves its own libraries; the C extension links GSL from the active
  env. (`DYLD_LIBRARY_PATH` would only matter for standalone compiled
  executables, of which there are none here.)
- **`backend='glow'` is the only backend** (the per-image F(w) path).
- Each seed writes a self-contained `seed_{NNN}.npz`; existing files are skipped
  (interrupted runs resume).

## Validation

`validate/run_wo_minimum_area_arbiter_tnfw.py` checks the minimum I(tau)
against a lens-agnostic co-area arbiter;
`validate/run_production_saddle_fw_glow10seed.py` checks the saddle F(w)
against GLoW's own FFT on the same traced I(s).
`sazanami_lib/tests/test_minimum_tail.py` holds regression tests.
