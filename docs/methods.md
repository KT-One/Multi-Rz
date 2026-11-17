# Numerical methods and conventions

## Collision model

Work in the \(K\)-excitation sector of \(N\) qubits, with dimension \(C=\binom{N}{K}\). Basis vectors are ordered lexicographically by occupied qubit indices. The input state occupies the first \(K\) qubits, and the target is

\[
|D_N^K\rangle=C^{-1/2}\sum_{|s|=K}|s\rangle.
\]

A collision between qubits \(p,q\) uses

\[
U_{pq}(\gamma)=\cos(\gamma)I+i\sin(\gamma)\,\mathrm{SWAP}_{pq}.
\]

One round consists of sequential collisions between each initially excited qubit and two registers of the remaining qubits, including neighboring collisions within each register. The chronological sequence is defined in `src/physics.py`.

The dense matrix `build_M` and the matrix-free propagator both implement this same chronological word. The dense map is stored as complex128 and cached locally outside version control.

## Per-round phase control

After each collision round the code applies

\[
R_z(\boldsymbol\theta_t)=\bigotimes_{j=1}^{N}
\exp(-i\theta_{tj}Z_j/2).
\]

For a basis state with occupied sites \(s\), this produces phase

\[
\phi_s(\boldsymbol\theta_t)
=\sum_{j\in s}\theta_{tj}-\frac12\sum_{j=1}^{N}\theta_{tj}.
\]

The controlled state after \(T\) rounds is the chronological product
\[
|\psi_T\rangle=[R_z(\boldsymbol\theta_T)M]\cdots
[R_z(\boldsymbol\theta_1)M]|\psi_0\rangle.
\]

The optimization objective is the Dicke-state fidelity
\(F_D=|\langle D_N^K|\psi_T\rangle|^2\), computed from the full complex overlap. The code also provides a magnitude-only overlap for comparison.

The numerical routines include single-case and batched Adam optimization, multistart optimization, and optional L-BFGS refinement in selected study protocols. Each study specifies its initialization, seeds, restarts, and optimization budget.

## Geometry and reaching-time analysis

The pure-state quantum Fisher information matrix is
\[
Q_{ij}=4\operatorname{Re}\left(
\langle\partial_i\psi|\partial_j\psi\rangle
-\langle\partial_i\psi|\psi\rangle
 \langle\psi|\partial_j\psi\rangle
\right).
\]

The exact Jacobian, spectral measures, and effective rank are defined in `experiments/geometry.py`. Numerical rank cutoffs are specified by each study.

For each integer horizon, the scripts record the highest fidelity across optimization restarts. Threshold-crossing, peak, and plateau horizons are calculated from the resulting fidelity curves. Run parameters include the random seed, restart count, optimizer budget, numerical precision, and horizon grid.

## Near-SWAP calculations

Write \(\gamma_{\rm sh}=\pi/2-\epsilon\), \(\gamma_{\rm in}=\pi/2-\lambda\epsilon\), and use slow time \(\tau=\epsilon T\). `experiments/effective_solver.py` constructs residue-dependent generators from the full-SWAP permutation and optimizes the leading-order effective evolution. `experiments/effective_curve.py` evaluates its fidelity curve.

`experiments/microscopic_curve.py` uses the exact collision map at finite detuning. `experiments/effective_comparison.py` compares microscopic threshold horizons with effective-model predictions.

## Running the studies

The principal entry points can be inspected with:

```bash
uv run python -m experiments.reaching --help
uv run python -m experiments.qfim_landscape --help
uv run python -m experiments.target_curves --help
uv run python -m experiments.target_bank --help
uv run python -m experiments.target_extension --help
uv run python -m experiments.effective_curve --help
uv run python -m experiments.microscopic_curve --help
```

Experimental drivers write CSV, JSON, or NumPy outputs to their configured directories.
