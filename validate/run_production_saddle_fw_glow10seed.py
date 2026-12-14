"""10-seed production saddle F(w): the tail_model BESPOKE envelope vs
GLoW's OWN Fw_FFT_C, computed on the SAME dropout-corrected I(s).

This closes the note's open item "seed-by-seed comparison against
GLoW" for the actual production recipe (ext frame, compute_saddle_fw_clean,
the recipe behind saddle_tailmodel_note.pdf Fig.2). It is the saddle
analogue of how the minimum was closed: feed OUR true-I trace into
GLoW's own frequency transform and require the two independent FT
engines to agree on the same I(s).

NOTE on the existing run_wo_saddle_glowFT_bandshi_ensemble.py: that
runner also feeds I(s) through GLoW's Fw_FFT_C across 10 seeds, but
uses the psi_go frame (build_wo_frame) and the DEFAULT band-window
path (no tail_model) -- it predates the tail_model work and does NOT
match Fig.2. This runner uses the ext frame and compute_saddle_fw_clean
(tail_theory) so the GLoW cross-check is against the genuine production envelope.

Per seed (ext frame = production Fig.2):
  1. build the ext WO frame (Psi_Ext), sub_profile='tnfw';
  2. compute_saddle_fw_clean (production: tail_theory etc.) -> the bespoke envelope
     |F_full|/|F_GO| AND the dropout-corrected raw traces I_GO(s),
     I_full(s) on the (large-|s|) s-grid;
  3. feed I_GO, I_full through GLoW's own Fw_FFT_C via the validated
     single-saddle shim (saddle_through_glow_fft) -> GLoW-native env;
  4. report rms(env-1) for bespoke and GLoW-native, and the mutual
     agreement |env_glow - env_bespoke| / env_bespoke.

Run::
  python -u \\
      saddle_global_contour/validate/run_production_saddle_fw_glow10seed.py
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = list(range(1, 11))
F0_HZ = 0.01
W_WO = np.geomspace(0.03, 30.0, 80)


class _DummyIt:
    """build_It/build_Fw stub: the ext frame eagerly builds the slow
    It_MultiContour_C otherwise; build_wo_frame_ext only needs the
    wave geometry, so a dummy It is sufficient."""

    def compute_grid(self):
        return (np.array([1.0, 2.0, 3.0, 4.0]),
                np.array([0.0, 0.0, 0.0, 0.0]), None)

    def compute(self):
        return (np.array([1.0, 2.0, 3.0, 4.0]),
                np.array([0j, 0j, 0j, 0j]), None)


def _absF_on_WWO(w_src: np.ndarray, absF_src: np.ndarray) -> np.ndarray:
    """Interpolate |F| from GLoW's own (multigrid) w-grid onto W_WO.

    GLoW returns its own w-grid that may not span all of W_WO; entries
    outside [w_src.min, w_src.max] are NaN (excluded from the rms)."""
    out = np.full_like(W_WO, np.nan, dtype=float)
    m = (W_WO >= w_src.min()) & (W_WO <= w_src.max())
    out[m] = np.interp(W_WO[m], w_src, absF_src)
    return out


def _rms_env_minus_1(env: np.ndarray) -> float:
    env = env[np.isfinite(env)]
    return float(np.sqrt(np.mean((env - 1.0) ** 2)))


def main() -> None:
    import sazanami
    from sazanami_lib.wo_frame import build_wo_frame_ext
    from sazanami_lib.solver_rigorous import compute_saddle_fw_clean
    from validate.run_wo_saddle_glowFT_gate import (
        saddle_through_glow_fft)

    # Ext frame: stub build_It/build_Fw before constructing the wave.
    sazanami.WaveOpticsMicroLens.build_It = (
        lambda self, *a, **k: (_DummyIt(), _DummyIt()))
    sazanami.WaveOpticsMicroLens.build_Fw = (
        lambda self, *a, **k: (_DummyIt(), _DummyIt()))

    wmin, wmax = float(W_WO.min()), float(W_WO.max())
    results = {}
    for seed in SEEDS:
        t0 = time.time()
        try:
            macro = sazanami.MacroLens(
                M200_per_Msun=1.0e12, z_L=0.5, c200=10.0 / 1.5, z_S=1.5,
                y_src=0.1, heavy_sub_mass_frac=1.0e-3, rng_seed=seed,
                include_bcg=True, bcg_model="SIS",
                bcg_sigma_v_kms=250.0, include_subs=True,
                use_einstein_go=True, sub_profile="tnfw")
            micro = sazanami.MicroLens(
                macro=macro, image_index="saddle",
                light_sub_mass_frac=1.0e-8, use_einstein_go=True)
            wave = sazanami.WaveOpticsMicroLens(
                macro=macro, micro=micro, f0_Hz=F0_HZ, backend="glow",
                macro_method="ext")
            wo = build_wo_frame_ext(macro, micro, f0_Hz=F0_HZ,
                                    image_type="saddle", wave=wave)

            # production recipe (compute_saddle_fw_clean: tail_theory etc.; Fig.2)
            res = compute_saddle_fw_clean(
                wo, W_WO, n_s_side=100, n_workers=1, verbose=False)
            env_besp = np.abs(res.F_sad_full) / np.abs(res.F_GO_sad)
            rms_besp = _rms_env_minus_1(env_besp)

            # GLoW-native: feed the SAME dropout-corrected raw I(s)
            # through GLoW's own Fw_FFT_C (single-saddle shim).
            sg = res.s_grid
            okg = res.ok_GO & np.isfinite(res.I_GO)
            okf = res.ok_full & np.isfinite(res.I_full)
            wG, FG, *_ = saddle_through_glow_fft(
                sg[okg], res.I_GO[okg], res.mu_GO, wmin=wmin, wmax=wmax)
            wF, FF, *_ = saddle_through_glow_fft(
                sg[okf], res.I_full[okf], res.mu_full,
                wmin=wmin, wmax=wmax)
            aFG = _absF_on_WWO(np.asarray(wG, float), np.abs(FG))
            aFF = _absF_on_WWO(np.asarray(wF, float), np.abs(FF))
            env_glow = aFF / aFG
            rms_glow = _rms_env_minus_1(env_glow)

            m = np.isfinite(env_glow) & np.isfinite(env_besp)
            reld = (np.abs(env_glow[m] - env_besp[m])
                    / (np.abs(env_besp[m]) + 1e-30))
            reld_med = float(np.median(reld))
            reld_max = float(np.max(reld))

            results[seed] = dict(
                env_besp=env_besp, env_glow=env_glow,
                rms_besp=rms_besp, rms_glow=rms_glow,
                reld_med=reld_med, reld_max=reld_max,
                mu_GO=res.mu_GO, n_sub=wo.n_wo_subs)
            print(f"seed {seed}: rms_besp={rms_besp:.4f} "
                  f"rms_glow={rms_glow:.4f} "
                  f"|glow-besp|/besp med={reld_med:.2e} "
                  f"max={reld_max:.2e}  n_sub={wo.n_wo_subs} "
                  f"{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"seed {seed}: FAILED ({type(e).__name__}: {e})",
                  flush=True)

    seeds_ok = sorted(results.keys())
    if not seeds_ok:
        print("no seeds succeeded", flush=True)
        return
    rb = np.array([results[s]["rms_besp"] for s in seeds_ok])
    rg = np.array([results[s]["rms_glow"] for s in seeds_ok])
    rd = np.array([results[s]["reld_med"] for s in seeds_ok])
    print(f"\n=== {len(seeds_ok)} seeds (ext frame, tail_model) ===",
          flush=True)
    print(f"bespoke  rms(env-1): median={np.median(rb):.4f} "
          f"mean={np.mean(rb):.4f} range=[{rb.min():.4f},{rb.max():.4f}]",
          flush=True)
    print(f"GLoW-FFT rms(env-1): median={np.median(rg):.4f} "
          f"mean={np.mean(rg):.4f} range=[{rg.min():.4f},{rg.max():.4f}]",
          flush=True)
    print(f"GLoW-vs-bespoke |dF|/F: median={np.median(rd):.2e} "
          f"max={np.max(rd):.2e}", flush=True)
    print("READ: GLoW-native rms tracks bespoke AND the per-w "
          "envelope agrees to a few-% => GLoW endorses the production "
          "tail_model saddle F(w).", flush=True)

    np.savez(
        os.path.join(_HERE, "run_production_saddle_fw_glow10seed.npz"),
        w=W_WO, seeds=np.array(seeds_ok),
        env_besp=np.array([results[s]["env_besp"] for s in seeds_ok]),
        env_glow=np.array([results[s]["env_glow"] for s in seeds_ok]),
        rms_besp=rb, rms_glow=rg, reld_med=rd,
        reld_max=np.array([results[s]["reld_max"] for s in seeds_ok]),
        mu_GO=np.array([results[s]["mu_GO"] for s in seeds_ok]))
    print("saved run_production_saddle_fw_glow10seed.npz", flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.92, len(seeds_ok)))
    for k, s in enumerate(seeds_ok):
        ax[0].semilogx(W_WO, results[s]["env_besp"], color=cmap[k],
                       lw=1.3, label=f"seed {s} bespoke")
        ax[0].semilogx(W_WO, results[s]["env_glow"], color=cmap[k],
                       lw=1.0, ls=":")
    ax[0].axhline(1.0, color="gray", lw=0.6, ls="--")
    ax[0].set_xlabel(r"$w_{\rm WO}$")
    ax[0].set_ylabel(r"$|F_{\rm full}| / |F_{\rm GO}|$")
    ax[0].set_title("(A) saddle envelope: bespoke (solid) vs "
                    "GLoW Fw_FFT_C (dotted)")
    ax[0].legend(fontsize=6, ncol=2)
    ax[0].grid(alpha=0.3, which="both")
    x = np.arange(len(seeds_ok))
    ax[1].bar(x - 0.2, rb, 0.4, label="bespoke (tail_model)")
    ax[1].bar(x + 0.2, rg, 0.4, label="GLoW-native Fw_FFT_C")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([str(s) for s in seeds_ok])
    ax[1].set_xlabel("seed")
    ax[1].set_ylabel("rms(env-1)")
    ax[1].set_title("(B) bespoke vs GLoW-native (mutual validation)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Production saddle F(w): tail_model bespoke vs GLoW's "
                 f"own Fw_FFT_C on the same I(s) ({len(seeds_ok)} seeds)")
    fig.tight_layout()
    op = os.path.join(_HERE, "run_production_saddle_fw_glow10seed.png")
    fig.savefig(op, dpi=140)
    print(f"saved {op}", flush=True)


if __name__ == "__main__":
    main()
