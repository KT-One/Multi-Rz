"""Run a small Dicke-preparation optimization without writing result files."""

import argparse

from multi_rz.control import optimize_phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--gamma-sh", type=float, default=1.2)
    parser.add_argument("--gamma-in", type=float, default=0.7)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    result = optimize_phases(
        args.n, args.k, args.rounds, args.gamma_sh, args.gamma_in,
        restarts=args.restarts, epochs=args.epochs, seed=args.seed, device=args.device,
    )
    print(f"Uncontrolled Dicke fidelity: {result.fidelity_before:.8f}")
    print(f"Best observed controlled fidelity: {result.fidelity_after:.8f}")
    print(f"Best restart: {result.best_restart}")
    print(f"Angle array shape (rounds, qubits): {result.angles.shape}")


if __name__ == "__main__":
    main()
