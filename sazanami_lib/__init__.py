"""sazanami_lib -- production modules for ``sazanami.py``.

Per-image wave-optics (WO) F(w) pipeline: tNFW sub-halo profile +
GSL true-I injection + GLoW It/Fw for the minimum, and a bespoke
contour trace for the saddle.

Modules:
  * ``tnfw``           -- multiplicative n=1 tNFW math; SASHIMI
                          abrupt(n=inf) -> n=1 mass-match
                          (``ct_abrupt_to_n1``); ``Mt_closed_*``.
  * ``contour_tracer`` -- iso-Fermat contour tracer primitives.
  * ``solver``         -- contour-solver helpers.
  * ``wo_frame``       -- WO-frame construction (``build_wo_frame``).
  * ``solver_rigorous``-- per-image WO minimum/saddle recipe;
                          ``compute_minimum_fw_wo`` and the GSL
                          true-I ``_min_trace_single`` used by
                          ``sazanami._inject_gsl_minimum_It``.
  * ``wo_trace_c``     -- ctypes wrapper + C core (GSL adaptive
                          tracer; native type-5 tNFW).
"""
from __future__ import annotations

__all__: list[str] = []
