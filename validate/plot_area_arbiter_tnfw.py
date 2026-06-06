"""Figure for the tNFW minimum lens-agnostic area-method arbiter
(reads run_wo_minimum_area_arbiter_tnfw.npz).

Left : I(s) -- area (truth) vs our GSL trace vs GLoW forceMin.
Right: relative error to the converged area truth for both
       (ours_GSL ~ 1e-4 == true I; GLoW forceMin ~ 0.5% off).
"""
from __future__ import annotations

import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(_HERE, "run_wo_minimum_area_arbiter_tnfw.npz")
PNG = os.path.join(_HERE, "run_wo_minimum_area_arbiter_tnfw.png")


def main():
    d = np.load(NPZ)
    s = d["s"]
    Ah, Al = d["I_area_hi"], d["I_area_lo"]
    Io, Ig = d["I_ours"], d["I_glow"]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(s, Ah, "ko-", lw=1.4, ms=6,
               label="area method (truth, N=10000)")
    ax[0].plot(s, Io, "rs--", lw=1.1, ms=5,
               label="ours: GSL trace (native tNFW)")
    ax[0].plot(s, Ig, "b^:", lw=1.1, ms=5,
               label="GLoW forceMin (same tNFW lens)")
    ax[0].set_xlabel("s = tau - phi_min")
    ax[0].set_ylabel("I(s)")
    ax[0].set_title("tNFW minimum I(s): area-method arbiter "
                    "(seed 2, Psi_GO + WO subs)")
    ax[0].legend(fontsize=9)

    ax[1].axhline(0.0, color="k", lw=0.5)
    ax[1].plot(s, Io / Ah - 1.0, "rs--", lw=1.2, ms=6,
               label="ours/area - 1  (~1e-4 == true I)")
    ax[1].plot(s, Ig / Ah - 1.0, "b^:", lw=1.2, ms=6,
               label="GLoW forceMin/area - 1  (~0.5% wrong)")
    conv = np.abs(Ah - Al) / (np.abs(Ah) + 1e-30)
    ax[1].plot(s, conv, "k.", ms=4,
               label="area convergence |N10k-N6k|/area")
    ax[1].set_xlabel("s = tau - phi_min")
    ax[1].set_ylabel("relative to converged area truth")
    ax[1].set_yscale("symlog", linthresh=1e-5)
    ax[1].set_title("ours = true I to ~1e-4; "
                    "GLoW forceMin systematically off")
    ax[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"saved {PNG}", flush=True)
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
