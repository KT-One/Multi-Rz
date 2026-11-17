# Multi-Rz

Source code for the original **multi-round \(R_z\) control method for Dicke-state preparation**.

This repository contains the numerical implementation accompanying the research manuscript: exact sequential partial-SWAP collisions, differentiable per-round phase control, quantum Fisher information analysis, fidelity-versus-depth studies, target comparisons, and a leading-order near-SWAP model.

The underlying computational routines and numerical protocols are retained from the original research implementation. File organization, import paths, and documentation were simplified for external review; the scientific algorithms have not been replaced by alternative implementations.

## Requirements

Python 3.12+, NumPy, PyTorch, pandas, SciPy, and tqdm. Install from the repository root:

```bash
python -m pip install -e .
```

CUDA is supported through the installed PyTorch build. Small examples can run on CPU.

## Source layout

| Path | Purpose |
| --- | --- |
| `src/physics.py` | Exact collision sequence and fixed-excitation round matrix |
| `src/control.py` | Standard single-qubit \(R_z\) convention; single-case and batched Adam optimization |
| `src/matrix_free.py` | Exact collision propagation without materializing the dense matrix |
| `src/probe.py` | Single-case and coupling-grid wrappers |
| `experiments/geometry.py` | Exact state derivatives, QFIM and spectrum diagnostics |
| `experiments/reaching.py` | Multistart reaching and structural-QFIM study |
| `experiments/qfim_landscape.py` | Coupling-dependent QFIM landscape |
| `experiments/target_curves.py` | Full-horizon fidelity scans and target comparisons |
| `experiments/target_bank.py`, `target_extension.py` | Reproducible target-bank expansion and subsequent optimization |
| `experiments/effective_solver.py`, `effective_curve.py` | Leading-order near-SWAP slow-time optimization |
| `experiments/microscopic_curve.py`, `effective_comparison.py` | Exact finite-detuning validation and comparison |
| `experiments/*analysis.py` | Reanalysis of generated numerical curves |

The study scripts preserve their established result fields and numerical protocols. Extra helper modules in `experiments/` are used by these scripts.

## Quick checks

From the repository root:

```bash
python -m experiments.qfim_landscape --smoke --device cpu --out-dir results/qfim
python -m experiments.target_curves --study fig5 --smoke --device cpu --out-dir results/target_curves
```

These are small functionality checks, not reproductions of the full published sweeps.

To run a single fixed-horizon optimization directly:

```python
import torch
from src.control import optimize

result = optimize(
    N=4, K=2, T=3, gamma_sh=1.2, gamma_in=0.7,
    n_epochs=30, device=torch.device("cpu")
)
print(result["F_raw_before"], result["F_raw_after"])
```

Each numerical driver supports `--help`. Full studies require explicit systems, coupling grids, restart budgets, seeds, and output directories; see [Numerical methods](docs/methods.md).

## Scope

No manuscripts, plots, generated result tables, precomputed controls, notebooks, archived studies, internal project files, or research logs are included. Results can be supplied and cited separately.

An observed threshold-crossing horizon depends on optimization budget and the searched horizons; it is not automatically a certified global minimum. The leading-order near-SWAP model should be checked against exact finite-detuning simulations before drawing physical conclusions.

For a journal submission, pin the source commit used for each independently supplied result dataset.
