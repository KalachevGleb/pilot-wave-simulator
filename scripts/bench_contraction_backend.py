from __future__ import annotations

import argparse
import csv
import sys
import time

import numpy as np

from pilot_wave import PilotWaveSampler
from pilot_wave.noise import NoiseModel, with_noise
from pilot_wave.qaoa import qaoa_circuit, random_grid_ising


def main() -> None:
    args = parse_args()
    model = random_grid_ising(args.side, args.side, np.random.default_rng(args.seed))
    circuit = qaoa_circuit(model, gammas=[args.gamma] * args.depth, betas=[args.beta] * args.depth)
    if args.noisy:
        circuit = with_noise(circuit, NoiseModel.article(noise_scale=args.noise_scale))

    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=[
            "backend",
            "side",
            "qubits",
            "depth",
            "noisy",
            "shots",
            "prep_s",
            "sample_s",
            "per_sample_s",
        ],
    )
    writer.writeheader()

    for backend in args.backends:
        sample_rng = np.random.default_rng(args.seed + 10_000)
        t0 = time.perf_counter()
        sampler = PilotWaveSampler(
            circuit,
            rng=sample_rng,
            schedule=args.schedule,
            cotengra_optimizer=args.cotengra_optimizer,
            cotengra_max_repeats=args.cotengra_max_repeats,
            contraction_backend=backend,
        )
        prep_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        sampler.sample_many(
            args.shots,
            memory_limit_bytes=int(args.memory_limit_gb * 1024**3),
            progress=args.progress,
            progress_desc=f"{backend} backend",
        )
        sample_s = time.perf_counter() - t0

        writer.writerow(
            {
                "backend": backend,
                "side": args.side,
                "qubits": args.side * args.side,
                "depth": args.depth,
                "noisy": args.noisy,
                "shots": args.shots,
                "prep_s": f"{prep_s:.6f}",
                "sample_s": f"{sample_s:.6f}",
                "per_sample_s": f"{sample_s / args.shots:.9f}",
            }
        )
        sys.stdout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare NumPy and PyTorch batched contraction backends.")
    parser.add_argument("--side", type=int, default=6)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--backends", nargs="+", choices=("numpy", "torch"), default=("numpy", "torch"))
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--schedule", choices=("auto", "cotengra", "greedy"), default="cotengra")
    parser.add_argument("--cotengra-optimizer", choices=("random-greedy", "hyper"), default="random-greedy")
    parser.add_argument("--cotengra-max-repeats", type=int, default=16)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--gamma", type=float, default=0.31)
    parser.add_argument("--beta", type=float, default=0.27)
    parser.add_argument("--progress", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
