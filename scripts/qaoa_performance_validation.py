from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from pilot_wave import DensityMatrixSimulator, PilotWaveSampler
from pilot_wave.noise import NoiseModel, with_noise
from pilot_wave.qaoa import qaoa_circuit, random_grid_ising
from pilot_wave.sampler import empirical_probabilities


def build_qaoa_grid_circuit(
    m: int,
    *,
    seed: int,
    depth: int,
    gamma: float,
    beta: float,
    noisy: bool,
    noise_scale: float,
):
    """Build the p-layer grid-QAOA circuits used in the paper experiments.

    The article experiments use random Ising instances on square grids.  This
    helper keeps the instance generation deterministic and applies the same
    gate-local noise model as ``NoiseModel.article``.  The defaults here use
    much smaller grids/shot counts than the paper-scale runs.
    """

    rng = np.random.default_rng(seed + 1_003 * m)
    model = random_grid_ising(m, m, rng)
    circuit = qaoa_circuit(model, gammas=[gamma] * depth, betas=[beta] * depth)
    if noisy:
        circuit = with_noise(circuit, NoiseModel.article(noise_scale=noise_scale))
    return circuit


def run_runtime_scaling(
    *,
    m_values: Iterable[int],
    shots: int,
    modes: Iterable[str],
    seed: int,
    depth: int,
    gamma: float,
    beta: float,
    noise_scale: float,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
) -> list[dict[str, object]]:
    """Measure preparation and sampling time versus grid size.

    This corresponds to the paper's cost-scaling plots, but in reference-code
    form: one sampler construction builds the full structural TN schedule once,
    and ``sample_many`` reuses that prepared topology for all shots.
    """

    rows: list[dict[str, object]] = []
    for mode in modes:
        noisy = mode == "noisy"
        for m in m_values:
            circuit = build_qaoa_grid_circuit(
                m,
                seed=seed,
                depth=depth,
                gamma=gamma,
                beta=beta,
                noisy=noisy,
                noise_scale=noise_scale,
            )
            rng = np.random.default_rng(seed + 20_000 + 17 * m + (1 if noisy else 0))

            t0 = time.perf_counter()
            sampler = PilotWaveSampler(
                circuit,
                rng=rng,
                schedule=schedule,
                cotengra_optimizer=cotengra_optimizer,
                cotengra_max_repeats=cotengra_max_repeats,
                contraction_backend=contraction_backend,
            )
            prep_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            sampler.sample_many(shots, memory_limit_bytes=memory_limit_bytes)
            sample_s = time.perf_counter() - t0

            rows.append(
                {
                    "experiment": "runtime_scaling",
                    "mode": mode,
                    "m": m,
                    "qubits": m * m,
                    "depth": depth,
                    "shots": shots,
                    "operations": len(circuit.operations),
                    "structural_gates": len(sampler.prepared.operation_topology),
                    "prepared_prefixes": len(sampler.prepared.contraction_plans),
                    "prep_s": prep_s,
                    "sample_s": sample_s,
                    "per_sample_s": sample_s / shots,
                }
            )
    return rows


def run_batch_scaling(
    *,
    m: int,
    shot_values: Iterable[int],
    mode: str,
    seed: int,
    depth: int,
    gamma: float,
    beta: float,
    noise_scale: float,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
    stop_ratio: float | None = None,
) -> list[dict[str, object]]:
    """Measure amortization from batched amplitude queries.

    The prepared sampler is intentionally constructed once.  The loop changes
    only the number of PW trajectories in the batch, which exposes whether the
    cotengra-derived prefix schedules are being reused as intended.
    """

    noisy = mode == "noisy"
    circuit = build_qaoa_grid_circuit(
        m,
        seed=seed,
        depth=depth,
        gamma=gamma,
        beta=beta,
        noisy=noisy,
        noise_scale=noise_scale,
    )
    rng = np.random.default_rng(seed + 30_000 + m + (1 if noisy else 0))

    t0 = time.perf_counter()
    sampler = PilotWaveSampler(
        circuit,
        rng=rng,
        schedule=schedule,
        cotengra_optimizer=cotengra_optimizer,
        cotengra_max_repeats=cotengra_max_repeats,
        contraction_backend=contraction_backend,
    )
    prep_s = time.perf_counter() - t0

    rows: list[dict[str, object]] = []
    baseline_s: float | None = None
    for shots in shot_values:
        t0 = time.perf_counter()
        sampler.sample_many(shots, memory_limit_bytes=memory_limit_bytes)
        sample_s = time.perf_counter() - t0
        if baseline_s is None:
            baseline_s = sample_s
        ratio_to_one = sample_s / baseline_s if baseline_s else 1.0
        rows.append(
            {
                "experiment": "batch_scaling",
                "mode": mode,
                "m": m,
                "qubits": m * m,
                "depth": depth,
                "shots": shots,
                "operations": len(circuit.operations),
                "structural_gates": len(sampler.prepared.operation_topology),
                "prepared_prefixes": len(sampler.prepared.contraction_plans),
                "prep_s": prep_s,
                "sample_s": sample_s,
                "per_sample_s": sample_s / shots,
                "ratio_to_one_sample": ratio_to_one,
            }
        )
        if stop_ratio is not None and ratio_to_one >= stop_ratio:
            break
    return rows


def run_accuracy_convergence(
    *,
    m: int,
    shot_values: Iterable[int],
    seed: int,
    depth: int,
    gamma: float,
    beta: float,
    noise_scale: float,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Compare noisy PW samples against the exact density-matrix distribution.

    The density-matrix simulator is exponential and is used only for small
    circuits.  It is the independent reference for the paper's noisy PW Markov
    process, while PW itself never evolves a full state vector.
    """

    shot_values = tuple(sorted({int(value) for value in shot_values}))
    if not shot_values:
        raise ValueError("shot_values must not be empty")

    circuit = build_qaoa_grid_circuit(
        m,
        seed=seed,
        depth=depth,
        gamma=gamma,
        beta=beta,
        noisy=True,
        noise_scale=noise_scale,
    )

    t0 = time.perf_counter()
    exact = DensityMatrixSimulator().probabilities(circuit)
    density_s = time.perf_counter() - t0

    rng = np.random.default_rng(seed + 40_000 + m)
    t0 = time.perf_counter()
    sampler = PilotWaveSampler(
        circuit,
        rng=rng,
        schedule=schedule,
        cotengra_optimizer=cotengra_optimizer,
        cotengra_max_repeats=cotengra_max_repeats,
        contraction_backend=contraction_backend,
    )
    prep_s = time.perf_counter() - t0

    max_shots = max(shot_values)
    t0 = time.perf_counter()
    samples = sampler.sample_many(max_shots, memory_limit_bytes=memory_limit_bytes)
    sample_s = time.perf_counter() - t0

    metric_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    for shots in shot_values:
        empirical = empirical_probabilities(samples[:shots])
        metrics = distribution_metrics(exact, empirical)
        metric_rows.append(
            {
                "experiment": "accuracy_convergence",
                "mode": "noisy",
                "m": m,
                "qubits": m * m,
                "depth": depth,
                "shots": shots,
                "operations": len(circuit.operations),
                "structural_gates": len(sampler.prepared.operation_topology),
                "prepared_prefixes": len(sampler.prepared.contraction_plans),
                "density_s": density_s,
                "prep_s": prep_s,
                "sample_s_total": sample_s,
                "max_abs_error": metrics["max_abs_error"],
                "total_variation": metrics["total_variation"],
                "l2_error": metrics["l2_error"],
            }
        )

    final_empirical = empirical_probabilities(samples[:max_shots])
    for bitstring in sorted(exact):
        distribution_rows.append(
            {
                "experiment": "accuracy_distribution",
                "mode": "noisy",
                "m": m,
                "qubits": m * m,
                "depth": depth,
                "shots": max_shots,
                "bitstring": "".join(str(bit) for bit in bitstring),
                "exact_probability": exact.get(bitstring, 0.0),
                "pw_probability": final_empirical.get(bitstring, 0.0),
            }
        )

    return metric_rows, distribution_rows


def distribution_metrics(
    exact: dict[tuple[int, ...], float],
    empirical: dict[tuple[int, ...], float],
) -> dict[str, float]:
    support = set(exact) | set(empirical)
    differences = np.array(
        [float(empirical.get(bitstring, 0.0) - exact.get(bitstring, 0.0)) for bitstring in support],
        dtype=float,
    )
    return {
        "max_abs_error": float(np.max(np.abs(differences))) if len(differences) else 0.0,
        "total_variation": float(0.5 * np.sum(np.abs(differences))),
        "l2_error": float(np.sqrt(np.sum(differences * differences))),
    }


def powers_of_two(start: int, stop: int) -> tuple[int, ...]:
    values: list[int] = []
    value = int(start)
    while value <= int(stop):
        values.append(value)
        value *= 2
    return tuple(values)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    memory_limit_bytes = int(args.memory_limit_gb * 1024**3)
    output_dir = args.output_dir

    if args.experiment in {"all", "runtime"}:
        runtime_rows = run_runtime_scaling(
            m_values=range(args.runtime_min_m, args.runtime_max_m + 1),
            shots=args.runtime_shots,
            modes=args.runtime_modes,
            seed=args.seed,
            depth=args.depth,
            gamma=args.gamma,
            beta=args.beta,
            noise_scale=args.noise_scale,
            schedule=args.schedule,
            cotengra_optimizer=args.cotengra_optimizer,
            cotengra_max_repeats=args.cotengra_max_repeats,
            contraction_backend=args.contraction_backend,
            memory_limit_bytes=memory_limit_bytes,
        )
        write_csv(output_dir / "runtime_scaling.csv", runtime_rows)
        print(f"wrote {output_dir / 'runtime_scaling.csv'}", file=sys.stderr)

    if args.experiment in {"all", "batch"}:
        batch_rows = run_batch_scaling(
            m=args.batch_m,
            shot_values=powers_of_two(args.batch_start_shots, args.batch_max_shots),
            mode=args.batch_mode,
            seed=args.seed,
            depth=args.depth,
            gamma=args.gamma,
            beta=args.beta,
            noise_scale=args.noise_scale,
            schedule=args.schedule,
            cotengra_optimizer=args.cotengra_optimizer,
            cotengra_max_repeats=args.cotengra_max_repeats,
            contraction_backend=args.contraction_backend,
            memory_limit_bytes=memory_limit_bytes,
            stop_ratio=args.batch_stop_ratio,
        )
        write_csv(output_dir / "batch_scaling.csv", batch_rows)
        print(f"wrote {output_dir / 'batch_scaling.csv'}", file=sys.stderr)

    if args.experiment in {"all", "accuracy"}:
        metric_rows, distribution_rows = run_accuracy_convergence(
            m=args.accuracy_m,
            shot_values=args.accuracy_shots,
            seed=args.seed,
            depth=args.depth,
            gamma=args.gamma,
            beta=args.beta,
            noise_scale=args.noise_scale,
            schedule=args.schedule,
            cotengra_optimizer=args.cotengra_optimizer,
            cotengra_max_repeats=args.cotengra_max_repeats,
            contraction_backend=args.contraction_backend,
            memory_limit_bytes=memory_limit_bytes,
        )
        write_csv(output_dir / "accuracy_convergence.csv", metric_rows)
        write_csv(output_dir / "accuracy_distribution.csv", distribution_rows)
        print(f"wrote {output_dir / 'accuracy_convergence.csv'}", file=sys.stderr)
        print(f"wrote {output_dir / 'accuracy_distribution.csv'}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scaled-down reproduction experiments for noisy QAOA pilot-wave sampling."
    )
    parser.add_argument("experiment", nargs="?", choices=("all", "runtime", "batch", "accuracy"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("results/qaoa_performance_validation"))
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--schedule", choices=("auto", "cotengra", "greedy"), default="cotengra")
    parser.add_argument("--cotengra-optimizer", choices=("random-greedy", "hyper"), default="random-greedy")
    parser.add_argument("--cotengra-max-repeats", type=int, default=16)
    parser.add_argument("--contraction-backend", choices=("numpy", "torch"), default="torch")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.31)
    parser.add_argument("--beta", type=float, default=0.27)
    parser.add_argument("--noise-scale", type=float, default=5.0)

    parser.add_argument("--runtime-min-m", type=int, default=1)
    parser.add_argument("--runtime-max-m", type=int, default=10)
    parser.add_argument("--runtime-shots", type=int, default=32)
    parser.add_argument("--runtime-modes", nargs="+", choices=("ideal", "noisy"), default=("ideal", "noisy"))

    parser.add_argument("--batch-m", type=int, default=10)
    parser.add_argument("--batch-mode", choices=("ideal", "noisy"), default="noisy")
    parser.add_argument("--batch-start-shots", type=int, default=1)
    parser.add_argument("--batch-max-shots", type=int, default=1024)
    parser.add_argument("--batch-stop-ratio", type=float, default=4.0)

    parser.add_argument("--accuracy-m", type=int, default=3)
    parser.add_argument("--accuracy-shots", type=int, nargs="+", default=(1000, 2000, 4000, 8000, 12000))
    return parser.parse_args()


if __name__ == "__main__":
    main()
