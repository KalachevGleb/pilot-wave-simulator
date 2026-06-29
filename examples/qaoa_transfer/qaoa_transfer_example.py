from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot_wave import PilotWaveSampler
from pilot_wave.noise import NoiseModel, with_noise
from pilot_wave.qaoa import (
    load_transfer_parameters,
    qaoa_circuit,
    random_weighted_grid,
    rescale_gamma,
)

# Allow ``examples.common`` to be imported when run as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.common import (  # noqa: E402
    reference_energy_from_bitstrings,
    weighted_grid_model,
)


def run_depth(
    side: int,
    mode: str,
    depth: int,
    shots: int,
    seed: int,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
    parameters: dict[int, dict[str, list[float]]],
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    noise_model: NoiseModel,
    progress: bool,
    verbose: bool = True,
) -> pd.DataFrame:
    run_label = f"{mode} p={depth}"
    if depth not in parameters:
        raise ValueError(f"transfer parameters do not contain p={depth}")
    if mode not in {"ideal", "noisy"}:
        raise ValueError(f"unsupported mode: {mode}")

    log_status(verbose, f"{run_label}: rescale transfer parameters")
    gammas = rescale_gamma(side * side, len(edges), weights, parameters[depth]["gamma"])
    betas = np.asarray(parameters[depth]["beta"], dtype=float)

    log_status(verbose, f"{run_label}: build QAOA circuit")
    circuit = qaoa_circuit(weighted_grid_model(side, edges, weights), gammas=gammas, betas=betas)
    if mode == "noisy":
        # Article noise parameters: p1=0.005, p2=0.01, readout=0.05,
        # 30 ns / 80 ns gate times, T1=100 us, Tphi=50 us.
        log_status(verbose, f"{run_label}: insert article noise channels")
        circuit = with_noise(circuit, noise_model)

    log_status(verbose, f"{run_label}: prepare sampler/topology/schedules")
    started = time.perf_counter()
    sampler = PilotWaveSampler(
        circuit,
        rng=np.random.default_rng(seed + 10_000 * (mode == "noisy") + depth),
        schedule=schedule,
        cotengra_optimizer=cotengra_optimizer,
        cotengra_max_repeats=cotengra_max_repeats,
        contraction_backend=contraction_backend,
    )
    log_status(verbose, f"{run_label}: sampler prepared in {time.perf_counter() - started:.2f}s")

    log_status(verbose, f"{run_label}: sample {shots} trajectories")
    started = time.perf_counter()
    samples = sampler.sample_many(
        shots,
        memory_limit_bytes=memory_limit_bytes,
        progress=progress,
        progress_desc=run_label,
    )
    log_status(verbose, f"{run_label}: sampled in {time.perf_counter() - started:.2f}s")

    log_status(verbose, f"{run_label}: aggregate bitstring frequencies")
    counts = Counter(tuple(int(bit) for bit in sample) for sample in samples)

    rows = []
    for bitstring, count in counts.items():
        rows.append(
            {
                "mode": mode,
                "p": depth,
                "bitstring": "".join(str(bit) for bit in bitstring),
                "energy": float(reference_energy_from_bitstrings(edges, weights, bitstring)),
                "count": count,
                "probability": count / shots,
            }
        )
    return pd.DataFrame(rows).sort_values("energy").reset_index(drop=True)


def log_status(enabled: bool, message: str) -> None:
    if enabled:
        print(message, flush=True)


def plot_distribution(data: pd.DataFrame, side: int, shots: int, output_path: Path) -> None:
    """Plot the two reference experiments side by side: ideal and noisy."""

    modes = [mode for mode in ("ideal", "noisy") if mode in set(data["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(6 * len(modes), 6), squeeze=False, sharey=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, mode in zip(axes[0], modes, strict=True):
        mode_data = data[data["mode"] == mode]
        for depth in sorted(mode_data["p"].unique(), reverse=True):
            frame = mode_data[mode_data["p"] == depth]
            ax.scatter(
                frame["energy"],
                frame["probability"],
                color=colors[(int(depth) - 1) % len(colors)],
                s=20,
                alpha=0.3,
                label=f"p={depth}",
            )
        ax.set_yscale("log")
        ax.legend()
        ax.set_xlabel("Energy")
        title = "without noise" if mode == "ideal" else "with article noise"
        ax.set_title(f"{title}\ngrid {side}x{side}, samples = {shots}")
    axes[0, 0].set_ylabel("Probability")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)


def main() -> None:
    args = parse_args()
    transfer_path = args.transfer_csv
    parameters = load_transfer_parameters(transfer_path)
    edges, weights = random_weighted_grid(args.side, args.seed)
    noise_model = NoiseModel.article(noise_scale=args.noise_scale)

    frames = []
    for mode in args.modes:
        for depth in args.depths:
            print(f"running {mode}, p={depth}, shots={args.shots}", flush=True)
            frames.append(
                run_depth(
                    side=args.side,
                    mode=mode,
                    depth=depth,
                    shots=args.shots,
                    seed=args.seed,
                    schedule=args.schedule,
                    cotengra_optimizer=args.cotengra_optimizer,
                    cotengra_max_repeats=args.cotengra_max_repeats,
                    contraction_backend=args.contraction_backend,
                    memory_limit_bytes=int(args.memory_limit_gb * 1024**3),
                    parameters=parameters,
                    edges=edges,
                    weights=weights,
                    noise_model=noise_model,
                    progress=args.progress,
                    verbose=True,
                )
            )
    data = pd.concat(frames, ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "qaoa_transfer_distribution.csv", index=False)
    for mode, mode_data in data.groupby("mode"):
        mode_data.to_csv(args.output_dir / f"qaoa_transfer_distribution_{mode}.csv", index=False)
    plot_distribution(data, args.side, args.shots, args.output_dir / "qaoa_transfer_distribution.png")
    print(f"wrote {args.output_dir / 'qaoa_transfer_distribution.csv'}")
    for mode in sorted(data["mode"].unique()):
        print(f"wrote {args.output_dir / f'qaoa_transfer_distribution_{mode}.csv'}")
    print(f"wrote {args.output_dir / 'qaoa_transfer_distribution.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapted QAOA transfer-parameter example.")
    parser.add_argument("--side", type=int, default=4)
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--depths", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--modes", nargs="+", choices=("ideal", "noisy"), default=("ideal", "noisy"))
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--no-progress", action="store_false", dest="progress", default=True)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--transfer-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "transfer.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/qaoa_transfer"))
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--schedule", choices=("auto", "cotengra", "greedy"), default="cotengra")
    parser.add_argument("--cotengra-optimizer", choices=("random-greedy", "hyper"), default="random-greedy")
    parser.add_argument("--cotengra-max-repeats", type=int, default=16)
    parser.add_argument("--contraction-backend", choices=("numpy", "torch"), default="torch")
    return parser.parse_args()


if __name__ == "__main__":
    main()
