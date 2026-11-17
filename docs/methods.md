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

One round consists of sequential collisions between each initially excited qubit and two registers of the remaining qubits, including neighboring collisions within each register. The exact chronological sequence is specified in `src/physics.py`. Its order is physical and is **not** interchangeable with an unordered or averaged gate sequence.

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

The primary fidelity is the full complex overlap
\(F_D=|\langle D_N^K|\psi_T\rangle|^2\).
The magnitude-only overlap provided for comparison is not the same measure and is not the optimization objective.

The original numerical routines include a single-case Adam optimizer, batched control, multistart optimizers, and optional follow-up L-BFGS in selected study protocols. Different studies intentionally have different seeding and restart contracts; do not substitute the simple single-case optimizer for a published study script.

## Geometry and reaching-time analysis

The pure-state quantum Fisher information matrix is
\[
Q_{ij}=4\operatorname{Re}\left(
\langle\partial_i\psi|\partial_j\psi\rangle
-\langle\partial_i\psi|\psi\rangle
 \langle\psi|\partial_j\psi\rangle
\right).
\]

The exact Jacobian, spectral measures, and effective rank are defined in `experiments/geometry.py`. Study scripts specify numerical cutoffs explicitly; these are numerical rank definitions, not claims of analytical rank.

For each fixed integer horizon, reported best fidelities arise from a finite optimization ensemble. First-observed threshold times, peak times, and plateau times are defined only relative to that ensemble and its scanned horizon set. Preserve every run's seed, restart count, optimizer budget, device precision, and horizon grid when comparing results.

## Near-SWAP calculations

Write \(\gamma_{\rm sh}=\pi/2-\epsilon\), \(\gamma_{\rm in}=\pi/2-\lambda\epsilon\), and use slow time \(\tau=\epsilon T\). `experiments/effective_solver.py` constructs residue-dependent generators from the full-SWAP permutation and optimizes the leading-order effective evolution. `experiments/effective_curve.py` evaluates its fidelity curve.

`experiments/microscopic_curve.py` instead uses the original exact collision map at finite detuning, and `experiments/effective_comparison.py` compares its threshold horizons with the effective predictions. The effective approximation is not an exact finite-detuning circuit.

## Reproducing results

The principal entry points can be inspected with:

```bash
python -m experiments.reaching --help
python -m experiments.qfim_landscape --help
python -m experiments.target_curves --help
python -m experiments.target_bank --help
python -m experiments.target_extension --help
python -m experiments.effective_curve --help
python -m experiments.microscopic_curve --help
```

The experimental drivers write their own CSV, JSON, or NumPy outputs to user-specified locations. No outputs are tracked here.

**Important:** The source commit and numerical dataset should be referenced together in any publication. Scripts alone do not establish the claimed numerical results or guarantee global optimization.
