# Multi-Rz

Reference Python implementation of **per-round single-qubit \(R_z\) control for Dicke-state preparation** in a collision-based quantum system.

The code implements the chronological partial-SWAP collision sequence, fixed-excitation state propagation, differentiable phase control, multistart numerical optimization, exact small-system quantum Fisher information calculations, and the leading-order near-SWAP effective model. It is intended to accompany a research manuscript and independently supplied numerical results.

## Install

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

PyTorch runs on CPU by default and can use CUDA where supported.

## Run a small example

```bash
python -m examples.quickstart --n 4 --k 2 --rounds 4 --restarts 2 --epochs 40
python -m pytest -q
```

The example prints the uncontrolled and best observed Dicke fidelities and does not create files. For larger experiments, call `multi_rz.optimize_phases` or the lower-level functions in the package directly.

## Implementation

| File | Purpose |
| --- | --- |
| `multi_rz/model.py` | Fixed-excitation basis, collision order, exact matrix and matrix-free state propagation |
| `multi_rz/control.py` | Per-round \(R_z\) evolution, target fidelity, multistart Adam optimization |
| `multi_rz/geometry.py` | Exact state Jacobian, quantum Fisher information matrix and spectrum statistics |
| `multi_rz/effective.py` | Residue-dependent near-SWAP generators and slow-time evolution |
| `tests/test_methods.py` | Independent full-Hilbert-space checks and small-system numerical tests |
| `docs/methods.md` | Equations, numerical conventions, and scope of the implementation |

## Scope and reproducibility

This repository contains **source code only**. It deliberately excludes numerical tables, simulation outputs, trained controls, plots, notebooks, manuscripts, internal development records, and experiment-specific infrastructure. Numerical datasets and figure-generation material may be released separately.

The optimizer reports the **best fidelity observed under finite restarts and training steps**. These values are not proofs of globally optimal control times. The effective near-SWAP model is a leading-order approximation and should be compared with exact microscopic dynamics before drawing finite-detuning conclusions.

See [Methods and conventions](docs/methods.md) for physical definitions and numerical precision.
