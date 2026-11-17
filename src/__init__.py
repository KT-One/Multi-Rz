"""
Multi-Rz: per-round R_z control for Dicke state preparation.

Public API
----------
Physics:
  build_M, initial_state_idx

Control / metrics:
  get_device, optimize, optimize_batch,
  f_raw_single, f_raw_batch       [canonical: |Σc_s|²/C]
  f_abs_single, f_abs_batch       [legacy magnitude-only: (Σ|c_s|)²/C]

Probe:
  run_grid, run_query

Utilities:
  setup_logging, ensure_dir, project_root
"""

from .physics import build_M, initial_state_idx
from .control import get_device, optimize, optimize_batch, f_raw_single, f_raw_batch, f_abs_single, f_abs_batch
from .probe import run_grid, run_query
from .utils import setup_logging, ensure_dir, project_root
