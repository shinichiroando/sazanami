"""sazanami_lib.solver_rigorous -- back-compat shim.

Re-exports the core / minimum / saddle submodules (split 2026-06-06).
New code can import those submodules directly; a minimum-only build
drops sazanami_lib.saddle.
"""
from sazanami_lib.core import *  # noqa: F401,F403
from sazanami_lib.core import (  # noqa: F401
    _ShiftedPsi, _classify, _PARG, _pool_init, _pool_one, _parallel_trace,
    _const_tail_ft, _logtail_ft,
)
from sazanami_lib.minimum import *  # noqa: F401,F403
from sazanami_lib.minimum import _min_trace_single, _trace_I_over_s  # noqa: F401
from sazanami_lib.saddle import *  # noqa: F401,F403
from sazanami_lib.saddle import (  # noqa: F401
    _saddle_eig, _trace_saddle_one_s, _sad_trace_single,
    _trace_saddle_I_over_s, _bad_fill_impact, _filon_rho_interp,
    _lns_over_s_ft, _joint_step_ft,
)

__all__ = [
    "WOImage", "refine_wo_image",
    "analytic_step_ft", "analytic_log_ft", "analytic_invs_ft",
    "analytic_invs_logs_ft",
    "conj_lowpass_envelope",
    "MinFwResult", "compute_minimum_fw_wo",
    "SaddleFwResult", "compute_saddle_fw_wo", "compute_saddle_fw_clean",
]
