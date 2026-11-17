# Multi-Rz

Numerical implementation of per-round \(R_z\) control for Dicke-state preparation in a collision-based quantum system.

The code covers chronological partial-SWAP collisions, differentiable phase control, quantum Fisher information (QFIM), fidelity-versus-depth calculations, target-state comparisons, and near-SWAP dynamics.

## Setup

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
```

This creates the project environment and installs dependencies from `pyproject.toml`. PyTorch uses CUDA when a compatible GPU and CUDA-enabled installation are available.

## Code structure

| Path | Description |
| --- | --- |
| `src/physics.py` | Collision sequence and fixed-excitation round matrix |
| `src/control.py` | Per-round \(R_z\) evolution and Adam optimization |
| `src/matrix_free.py` | Exact matrix-free collision propagation |
| `src/probe.py` | Single-case and coupling-grid runs |
| `experiments/geometry.py` | State derivatives and QFIM calculations |
| `experiments/reaching.py` | Fidelity and structural-QFIM studies across circuit depths |
| `experiments/qfim_landscape.py` | QFIM landscape across collision parameters |
| `experiments/target_curves.py` | Full-horizon fidelity scans for different targets |
| `experiments/target_bank.py`, `experiments/target_extension.py` | Target generation and optimization |
| `experiments/effective_solver.py`, `experiments/effective_curve.py` | Near-SWAP effective dynamics |
| `experiments/microscopic_curve.py`, `experiments/effective_comparison.py` | Finite-detuning simulations and comparison |

## Run

Run small numerical examples from the repository root:

```bash
uv run python -m experiments.qfim_landscape --smoke --device cpu --out-dir results/qfim
uv run python -m experiments.target_curves --study fig5 --smoke --device cpu --out-dir results/target_curves
```

For a single fixed-horizon optimization:

```bash
uv run python - <<'PY'
import torch
from src.control import optimize

result = optimize(
    N=4, K=2, T=3,
    gamma_sh=1.2, gamma_in=0.7,
    n_epochs=30, device=torch.device("cpu"),
)
print(result["F_raw_before"], result["F_raw_after"])
PY
```

Use `uv run python -m experiments.reaching --help` or the corresponding `--help` command for another study to inspect its parameters. Study scripts write results to the selected output directory.

See [Numerical methods and conventions](docs/methods.md) for the physical model, equations, and analysis procedures.
