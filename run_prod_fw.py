"""Production minimum-image F(w), 2*R_near default, 1e-10 mass floor.

Per the 2026-06-02 request:
  * subhalos sampled within 2*R_near (new default R_sample_factor=2.0; surface
    density held fixed, count ~ factor^2);
  * lightest subhalo = light_sub_mass_frac = 1e-10 * M_host = 100 Msun;
  * all other parameters at the validated production fiducial
    (M200=1e12, z_L=0.5, z_S=1.5, c200=10/1.5, y_src=0.1, heavy_sub_mass_frac=1e-3,
     BCG=SIS sigma_v=250, sub_profile='tnfw', ext background, min_method='glow');
  * I(tau) saved for the minimum; full per-image light-subhalo catalog
    saved so different mass ranges can be re-analysed offline.

PARALLELISM (important):
  Each seed runs in the MAIN process and uses ALL available cores for BOTH
  phases:
    - minimum (GLoW It/Fw + GSL true-I trace): parallelised across n_workers;
    - saddle  (bespoke trace): a ProcessPoolExecutor with n_workers,
      which REQUIRES a non-daemonic parent -> so seeds run SEQUENTIALLY in the
      main process (NOT inside an outer multiprocessing.Pool; daemonic pool
      workers cannot spawn the saddle's inner pool, which would force the
      saddle to run single-threaded and be ~hours/seed).
  PROD_NWORKERS sets the inner pool size; it DEFAULTS TO os.cpu_count() (all
  available cores). Set it lower (e.g. PROD_NWORKERS=4) to leave the machine
  responsive for other work.

Output: one self-contained npz per seed (seed_{NNN}.npz). Robust to kills
(a missing file just re-runs; existing files are skipped).

Usage:
  python run_prod_fw.py 1                    # timing probe (seed 1)
  python run_prod_fw.py                      # seeds 1..50 (default)
  python run_prod_fw.py 2 3 4 ...            # explicit seed list
  PROD_NWORKERS=4 python run_prod_fw.py 1    # cap workers (default = all cores)
"""
import os
# thread caps for numpy/BLAS (GLoW's own OpenMP is separate and ~9 by default)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import sys
import time
import traceback
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
# STATUS file name overridable via PROD_STATUS so a second batch (e.g. seeds
# 51..200) can log separately without clobbering a still-running batch.
STATUS = os.path.join(HERE, os.environ.get("PROD_STATUS", "status.txt"))

# --- run configuration (the production fiducial) -----------------------------
N_SEEDS_DEFAULT = 50
N_W = 200
F0_HZ = 3.0e-3
LSMF = 1.0e-10          # lightest sub = 1e-10 * M200 = 100 Msun
R_SAMPLE_FACTOR = 2.0   # sample within 2 * R_near (new default; explicit here)
MACRO_KW = dict(
    M200_per_Msun=1e12, z_L=0.5, c200=10 / 1.5, z_S=1.5, y_src=0.1,
    heavy_sub_mass_frac=1e-3, include_bcg=True, bcg_model="SIS",
    bcg_sigma_v_kms=250.0, include_subs=True, use_einstein_go=True)


def _status(msg):
    with open(STATUS, "a", buffering=1) as f:
        f.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")


def _seed_path(seed):
    return os.path.join(HERE, f"seed_{seed:03d}.npz")


def _catalog(micro):
    """Per-image light-subhalo catalog for offline mass-range analysis."""
    s = micro.subs
    return dict(
        m_sub=np.asarray(s["m_sub"], float),
        x1off=np.asarray(s["x1_offset_sub"], float),
        x2off=np.asarray(s["x2_offset_sub"], float),
        x1abs=np.asarray(s["x1_sub"], float),
        x2abs=np.asarray(s["x2_sub"], float),
        rs=np.asarray(s["rs_sub"], float),
        rhos=np.asarray(s["rhos_sub"], float),
        rt=np.asarray(s["rt_sub"], float),
        isWO=np.asarray(s["is_WO_sub"], bool),
        isGO=np.asarray(s["is_GO_sub"], bool),
        Rnearcode=np.asarray(s["R_near_code"], float),
        nwo=int(np.sum(s["is_WO_sub"])))


def work(seed, n_workers):
    """Compute + save one seed (runs in the MAIN process)."""
    import sazanami as gs

    if os.path.exists(_seed_path(seed)):
        _status(f"SKIP  seed{seed} (file exists)")
        return dict(seed=seed, skipped=True, err=None)

    t0 = time.time()
    _status(f"START seed{seed}")
    try:
        macro = gs.MacroLens(rng_seed=seed, **MACRO_KW)
        out = gs.compute_wo_realization(
            macro, images=("minimum",),
            light_sub_mass_frac=LSMF, R_sample_factor=R_SAMPLE_FACTOR,
            n_w=N_W, n_workers=n_workers, verbose=False)

        def _geom(img_type):
            img = gs._resolve_image(macro.images, img_type)
            jac = np.asarray(img["jacobian"], float)
            sqrtmu = 1.0 / np.sqrt(abs(np.linalg.det(jac)))
            return jac, float(sqrtmu), float(img["fermat"])

        mn = out["minimum"]
        wave = mn["wave"]
        min_jac, min_sqrtmu, min_fermat = _geom("minimum")
        cmin = _catalog(mn["micro"])

        blob = dict(
            seed=seed, light_sub_mass_frac=LSMF,
            R_sample_factor=R_SAMPLE_FACTOR,
            M200_per_Msun=MACRO_KW["M200_per_Msun"], z_L=MACRO_KW["z_L"],
            z_S=MACRO_KW["z_S"], c200=MACRO_KW["c200"],
            y_src=MACRO_KW["y_src"],
            heavy_sub_mass_frac=MACRO_KW["heavy_sub_mass_frac"],
            bcg_sigma_v_kms=MACRO_KW["bcg_sigma_v_kms"], f0_Hz=F0_HZ, n_w=N_W,
            dt_sec=0.0,
            # minimum
            min_w=np.asarray(mn["w"], float),
            min_Fw=np.asarray(mn["Fw"], complex),
            min_sqrtmu=min_sqrtmu, min_fermat=min_fermat, min_jac=min_jac,
            min_tH=np.asarray(wave.t_H, float),
            min_ItH=np.asarray(wave.It_H),
            min_tL=np.asarray(wave.t_L, float),
            min_ItL=np.asarray(wave.It_L),
        )
        for k, v in cmin.items():
            blob[f"min_{k}"] = v

        dt = time.time() - t0
        blob["dt_sec"] = dt
        np.savez(_seed_path(seed), **blob)
        _status(f"DONE  seed{seed}  {dt:.0f}s  nwo(min={cmin['nwo']})")
        return dict(seed=seed, dt=dt, nwo_min=cmin["nwo"],
                    skipped=False, err=None)
    except Exception as e:
        _status(f"FAIL  seed{seed}  {type(e).__name__}: {e}")
        return dict(seed=seed, err=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc(), dt=time.time() - t0)


def main():
    seeds = [int(a) for a in sys.argv[1:]] or list(
        range(1, N_SEEDS_DEFAULT + 1))
    n_workers = int(os.environ.get("PROD_NWORKERS", str(os.cpu_count() or 1)))
    open(STATUS, "w").close()
    _status(f"launch {len(seeds)} seeds SEQUENTIAL, saddle n_workers={n_workers} "
            f"(ext bg, lsmf={LSMF:g}, R_sample_factor={R_SAMPLE_FACTOR}, "
            f"n_w={N_W})")
    t0 = time.time()
    done, fail, skip = [], [], []
    for seed in seeds:
        rec = work(seed, n_workers)
        if rec.get("err"):
            fail.append(rec)
        elif rec.get("skipped"):
            skip.append(rec)
        else:
            done.append(rec)
        n = len(done) + len(fail) + len(skip)
        _status(f"progress {n}/{len(seeds)} "
                f"(ok={len(done)} fail={len(fail)} skip={len(skip)})")
    wall = time.time() - t0
    if done:
        dts = sorted(r["dt"] for r in done)
        med = dts[len(dts) // 2]
        _status(f"ALL DONE wall={wall:.0f}s  ok={len(done)} fail={len(fail)} "
                f"skip={len(skip)}  per-seed[min/med/max]="
                f"{dts[0]:.0f}/{med:.0f}/{dts[-1]:.0f}s")
    else:
        _status(f"ALL DONE wall={wall:.0f}s  ok=0 fail={len(fail)} "
                f"skip={len(skip)}")
    for r in fail:
        _status(f"  seed{r['seed']} FAILED: {r['err']}")
    print(f"wall={wall:.0f}s ok={len(done)} fail={len(fail)} skip={len(skip)}",
          flush=True)


if __name__ == "__main__":
    main()
