#!/usr/bin/env python3
"""Build the append-only V4 target bank without changing V3 target vectors.

The historical target_curves.py generator used one sequential RNG for
all target classes. Increasing its count from 8 to 16 therefore changes the
later classes. This utility instead imports the exact historical vectors for
indices 0..7 and appends indices 8..15 from class-separated, index-stable RNG
streams.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

CLASSES = ("phase_uniform", "random_sign", "random_positive", "haar")
OLD_KEY_RE = re.compile(r"^(phase_uniform|random_sign|random_positive|haar)__(\d+)__seed_(\d+)$")
PROTOCOL = "v4-target-bank-append-v1"


def vector_hash(vector: np.ndarray) -> str:
    array = np.ascontiguousarray(vector, dtype=np.complex128)
    return hashlib.sha256(array.view(np.float64).tobytes()).hexdigest()


def stable_seed(n: int, k: int, target_class: str, index: int) -> int:
    text = f"{PROTOCOL}|N={n}|K={k}|class={target_class}|index={index}".encode("utf-8")
    digest = hashlib.sha256(text).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def generate_target(c: int, target_class: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if target_class == "phase_uniform":
        phase = rng.uniform(0.0, 2.0 * math.pi, size=c)
        return np.exp(1j * phase).astype(np.complex128) / math.sqrt(c)
    if target_class == "random_sign":
        sign = rng.choice(np.asarray([-1.0, 1.0]), size=c)
        return sign.astype(np.complex128) / math.sqrt(c)
    if target_class == "random_positive":
        amplitude = rng.random(c)
        amplitude /= np.linalg.norm(amplitude)
        return amplitude.astype(np.complex128)
    if target_class == "haar":
        vector = rng.normal(size=c) + 1j * rng.normal(size=c)
        vector /= np.linalg.norm(vector)
        return vector.astype(np.complex128)
    raise ValueError(target_class)


def parse_old_bank(path: Path, c: int, old_count: int) -> tuple[dict[tuple[str, int], np.ndarray], list[dict[str, object]]]:
    vectors: dict[tuple[str, int], np.ndarray] = {}
    rows: list[dict[str, object]] = []
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            match = OLD_KEY_RE.match(key)
            if not match:
                if key.startswith("dicke__"):
                    continue
                raise ValueError(f"unexpected old-bank key: {key}")
            target_class, index_text, old_seed_text = match.groups()
            index = int(index_text)
            if index >= old_count:
                continue
            vector = np.asarray(data[key], dtype=np.complex128)
            if vector.shape != (c,):
                raise ValueError(f"{key}: expected shape {(c,)}, got {vector.shape}")
            norm = float(np.linalg.norm(vector))
            if not np.isclose(norm, 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(f"{key}: target norm {norm} is not 1")
            slot = (target_class, index)
            if slot in vectors:
                raise ValueError(f"duplicate historical target slot {slot}")
            vectors[slot] = vector.copy()
            rows.append({
                "target_class": target_class,
                "target_index": index,
                "source": "historical_v3",
                "historical_key": key,
                "historical_seed": int(old_seed_text),
                "v4_seed": None,
                "sha256": vector_hash(vector),
            })
    expected = {(kind, index) for kind in CLASSES for index in range(old_count)}
    missing = sorted(expected - set(vectors))
    if missing:
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(f"old bank is incomplete; missing {missing[:8]}{suffix}")
    return vectors, rows


def build_bank(n: int, k: int, old_bank: Path, out_npz: Path, out_manifest: Path, old_count: int, final_count: int) -> None:
    if not (0 < k < n):
        raise ValueError("require 0 < K < N")
    if not (0 < old_count <= final_count):
        raise ValueError("require 0 < old_count <= final_count")
    c = math.comb(n, k)
    vectors, rows = parse_old_bank(old_bank, c, old_count)

    for target_class in CLASSES:
        for index in range(old_count, final_count):
            seed = stable_seed(n, k, target_class, index)
            vector = generate_target(c, target_class, seed)
            vectors[(target_class, index)] = vector
            rows.append({
                "target_class": target_class,
                "target_index": index,
                "source": "v4_append",
                "historical_key": None,
                "historical_seed": None,
                "v4_seed": seed,
                "sha256": vector_hash(vector),
            })

    payload = {
        f"{kind}__{index:02d}": vectors[(kind, index)]
        for kind in CLASSES
        for index in range(final_count)
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    rows.sort(key=lambda row: (CLASSES.index(str(row["target_class"])), int(row["target_index"])))
    manifest = {
        "protocol": PROTOCOL,
        "N": n,
        "K": k,
        "C": c,
        "old_bank": str(old_bank),
        "old_count_per_class": old_count,
        "final_count_per_class": final_count,
        "classes": list(CLASSES),
        "targets": rows,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_bank(npz_path: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = {}
    for row in manifest["targets"]:
        key = f"{row['target_class']}__{int(row['target_index']):02d}"
        expected[key] = str(row["sha256"])
    with np.load(npz_path, allow_pickle=False) as data:
        if set(data.files) != set(expected):
            missing = sorted(set(expected) - set(data.files))
            extra = sorted(set(data.files) - set(expected))
            raise ValueError(f"bank keys mismatch; missing={missing}, extra={extra}")
        for key, sha in expected.items():
            got = vector_hash(np.asarray(data[key], dtype=np.complex128))
            if got != sha:
                raise ValueError(f"hash mismatch for {key}: {got} != {sha}")
    print(f"verified {len(expected)} targets: {npz_path}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--N", type=int, required=True)
    build.add_argument("--K", type=int, required=True)
    build.add_argument("--old-bank", type=Path, required=True)
    build.add_argument("--out-npz", type=Path, required=True)
    build.add_argument("--out-manifest", type=Path, required=True)
    build.add_argument("--old-count", type=int, default=8)
    build.add_argument("--final-count", type=int, default=16)
    verify = sub.add_parser("verify")
    verify.add_argument("--npz", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    return p


def main() -> None:
    args = parser().parse_args()
    if args.command == "build":
        build_bank(args.N, args.K, args.old_bank, args.out_npz, args.out_manifest, args.old_count, args.final_count)
        verify_bank(args.out_npz, args.out_manifest)
    else:
        verify_bank(args.npz, args.manifest)


if __name__ == "__main__":
    main()
