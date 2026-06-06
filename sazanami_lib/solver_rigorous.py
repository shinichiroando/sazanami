"""sazanami_lib.solver_rigorous -- back-compat shim.

Re-exports the core / minimum submodules (minimum-only v1; the saddle
submodule is a v2 feature and is not included in this build).
"""
from sazanami_lib.core import *  # noqa: F401,F403
from sazanami_lib.core import (  # noqa: F401
    _ShiftedPsi, _classify, _PARG, _pool_init, _pool_one, _parallel_trace,
)
from sazanami_lib.minimum import *  # noqa: F401,F403
from sazanami_lib.minimum import _min_trace_single, _trace_I_over_s  # noqa: F401
__all__ = [
    "WOImage", "refine_wo_image",
    "analytic_step_ft", "analytic_log_ft",
    "MinFwResult", "compute_minimum_fw_wo",
]
