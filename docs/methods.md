# Methods and numerical conventions

## System and collision ordering

The Hilbert space is restricted to the sector containing exactly \(K\) excitations among \(N\) qubits, with dimension \(C=\binom{N}{K}\). Basis states are ordered lexicographically by their sets of excited qubits. The localized input is \(|0,1,\ldots,K-1\rangle\), and the Dicke target is the equal-phase state

\[
|D_N^K\rangle=\frac{1}{\sqrt{\binom{N}{K}}}\sum_{|s|=K}|s\rangle.
\]

The first \(K\) qubits sequentially interact with two registers formed from the remaining qubits. For each qubit and register position, a shuttle collision is followed, where applicable, by intra-register collisions with the previous and next sites. This ordered sequence is defined explicitly in `multi_rz/model.py`. Its order is part of the physical model; the gates must not be arbitrarily rearranged.

Every collision on sites \(p,q\) uses the partial-SWAP operator

\[
U_{pq}(\gamma)=\cos(\gamma)I+i\sin(\gamma)\operatorname{SWAP}_{pq}.
\]

Thus equal-occupation basis states acquire phase \(e^{i\gamma}\), while a pair with one excitation mixes under the corresponding two-dimensional rotation. `round_matrix` constructs the exact one-round operator \(M\); `apply_round` applies that same operation without storing \(M\). Both use complex128 arithmetic.

## Controlled evolution and fidelity

After each collision round, apply independently adjustable single-qubit rotations

\[
R_z(\theta_j)=e^{-i\theta_j Z/2}.
\]

In the fixed-excitation basis, their diagonal phase is \(\phi_s=\sum_{j\in s}\theta_j-\frac12\sum_j\theta_j\). For \(T\) rounds, the evolution is

\[
|\psi_T\rangle=[R_z(\boldsymbol\theta_T)M]\cdots[R_z(\boldsymbol\theta_1)M]|\psi_0\rangle.
\]

The Dicke fidelity is \(F_D=|\langle D_N^K|\psi_T\rangle|^2\), not the phase-insensitive sum of amplitude magnitudes. A common shift of all \(N\) angles in any layer changes only the overall phase. The numerical optimizers fix one angle per layer to zero to remove this redundant coordinate.

`optimize_phases` uses multiple Adam restarts, one initialized at zero and the remainder at seeded Gaussian angles. It retains the best observed control vector, not simply the final optimizer iterate. For target-dependent comparisons, supply a normalized vector using the `target=` argument. Set the seed, number of restarts, training epochs, and integer horizon explicitly when reporting experiments. All phase parameters are real float64; amplitudes and collision maps are complex128.

## Quantum Fisher information

For a normalized pure output state and the complex state Jacobian \(J_i=\partial_{\theta_i}|\psi\rangle\), the code evaluates

\[
Q_{ij}=4\operatorname{Re}\left[\langle J_i|J_j\rangle-\langle J_i|\psi\rangle\langle\psi|J_j\rangle\right].
\]

The default numerical rank threshold is \(10^{-9}\lambda_{\max}\), and the reported effective rank is \((\operatorname{tr}Q)^2/\operatorname{tr}(Q^2)\). The direct Jacobian is intended for small to medium parameter counts. It becomes expensive at large \(T(N-1)\).

## Leading-order near-SWAP model

Write \(\gamma_{\rm sh}=\pi/2-\epsilon\), \(\gamma_{\rm in}=\pi/2-\lambda\epsilon\), and \(\tau=\epsilon T\). At the full-SWAP point, the chronological collision word induces a qubit permutation of finite order \(q\). `effective_generators` constructs the \(q\) residue-dependent exchange generators from the conjugated collision edges. `effective_state` integrates their phase-conjugated average along a piecewise-constant control sequence, with an optional terminal diagonal phase. `optimize_effective` uses Adam to search over those controls.

This is a leading-order effective description, not an exact finite-\(\epsilon\) circuit compilation. Conclusions about physical hitting times require independent checks with the exact collision dynamics. No fit to microscopic results is performed by the effective routines.

## Numerical scope

- The exact fixed-excitation sector scales as \(\binom{N}{K}\); a dense one-round matrix scales quadratically in that dimension.
- Numerical optimizers are stochastic and may miss better controls. Fidelity versus horizon curves should report seeds, restart budgets, optimization epochs, and the scanned horizons.
- The example and unit tests are functional checks, not replacements for a full experimental protocol or journal validation.
- No numerical result files or figures are included in this repository.
