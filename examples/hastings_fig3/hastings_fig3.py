from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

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
    reference_energy_from_spins,
    weighted_grid_model,
)


def hastings_algorithm(
    j_matrix: np.ndarray,
    depth: int = 1,
    fields: np.ndarray | None = None,
    batch_size: int = 1,
    minimize: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Run the classical local-update algorithm from Hastings' appendix.

    Args:
        j_matrix: Symmetric Ising coupling matrix in the plotted convention.
        depth: Number of local update steps. This is compared to QAOA depth
            ``p`` in Fig. 3.
        fields: Optional linear terms. The Fig. 3 experiment uses no fields,
            so callers normally pass ``None``.
        batch_size: Number of independent random initial spin vectors.
        minimize: Whether to minimize the Ising objective. If ``False``, the
            sign of the update coefficient is flipped for maximization.
        rng: Random generator used to initialize spins.

    Returns:
        Spin samples with shape ``(batch_size, num_qubits)`` and values ``±1``.

    Implementation details:
        The article appendix writes ``v[t+1] = g_t(v[t] + c_t F_t)`` with
        ``F_t = 2 J v_t + h`` and uses ``c_t = 0.3``. This version sets ``g_t``
        to identity and uses the sign of ``c_t`` to choose minimization versus
        maximization.
    """

    generator = np.random.default_rng() if rng is None else rng
    j_matrix = np.asarray(j_matrix, dtype=float)
    num_variables = j_matrix.shape[0]
    if fields is None:
        fields = np.zeros(num_variables, dtype=float)
    fields = np.broadcast_to(np.asarray(fields, dtype=float), (batch_size, num_variables))
    coefficient = -0.3 if minimize else 0.3

    values = generator.choice([-1.0, 1.0], size=(batch_size, num_variables))
    for _ in range(int(depth)):
        force = 2.0 * (values @ j_matrix) + fields
        values = values + coefficient * force
    return np.where(values >= 0.0, 1, -1).astype(np.int8)


def run_uniform_trials(
    num_qubits: int,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    batch_size: int,
    trial_count: int,
    rng: np.random.Generator,
    trial_chunk_size: int,
    progress: bool,
) -> pd.DataFrame:
    """Run the uniform best-of-batch baseline.

    Args:
        num_qubits: Number of Ising variables.
        edges: Grid edges.
        weights: Ising objective weights.
        batch_size: Number of candidate samples per trial.
        trial_count: Number of independent best-of-batch trials.
        rng: Random generator used for uniform spin draws.
        trial_chunk_size: Number of trials processed per chunk.
        progress: Whether to show a chunk progress bar.

    Returns:
        DataFrame with one row per trial and the best energy found in that
        trial's uniform batch.
    """

    rows: list[dict[str, object]] = []
    chunks = trial_chunks(trial_count, trial_chunk_size)
    iterator = tqdm(chunks, desc="Uniform trials", unit="chunk", disable=not progress)
    for start, stop in iterator:
        chunk_trials = stop - start
        spins = rng.choice([-1, 1], size=(chunk_trials, batch_size, num_qubits))
        energies = reference_energy_from_spins(edges, weights, spins)
        rows.extend(
            {
                "algorithm": "Uniform",
                "family": "Uniform",
                "mode": "classical",
                "depth": 0,
                "trial": trial,
                "energy": float(energy),
            }
            for trial, energy in zip(range(start, stop), np.min(energies, axis=1), strict=True)
        )
    return pd.DataFrame(rows)


def run_hastings_trials(
    j_matrix: np.ndarray,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    depth: int,
    batch_size: int,
    trial_count: int,
    rng: np.random.Generator,
    trial_chunk_size: int,
    progress: bool,
) -> pd.DataFrame:
    """Run Hastings best-of-batch trials for one depth.

    Args:
        j_matrix: Symmetric Ising coupling matrix in the plotted convention.
        edges: Grid edges.
        weights: Ising objective weights.
        depth: Hastings update depth.
        batch_size: Number of Hastings samples per trial.
        trial_count: Number of independent best-of-batch trials.
        rng: Random generator used by Hastings initialization.
        trial_chunk_size: Number of trials processed per chunk.
        progress: Whether to show a chunk progress bar.

    Returns:
        DataFrame with one best energy per trial.
    """

    rows: list[dict[str, object]] = []
    chunks = trial_chunks(trial_count, trial_chunk_size)
    iterator = tqdm(chunks, desc=f"Hastings p={depth}", unit="chunk", disable=not progress)
    for start, stop in iterator:
        chunk_trials = stop - start
        spins = hastings_algorithm(
            j_matrix,
            depth=depth,
            batch_size=chunk_trials * batch_size,
            minimize=True,
            rng=rng,
        ).reshape((chunk_trials, batch_size, j_matrix.shape[0]))
        energies = reference_energy_from_spins(edges, weights, spins)
        rows.extend(
            {
                "algorithm": f"Hastings: p = {depth}",
                "family": "Hastings",
                "mode": "classical",
                "depth": depth,
                "trial": trial,
                "energy": float(energy),
            }
            for trial, energy in zip(range(start, stop), np.min(energies, axis=1), strict=True)
        )
    return pd.DataFrame(rows)


def run_qaoa_trials(
    side: int,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    parameters: dict[int, dict[str, list[float]]],
    depth: int,
    mode: str,
    batch_size: int,
    trial_count: int,
    seed: int,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
    noise_model: NoiseModel,
    inner_progress: bool,
) -> pd.DataFrame:
    """Run ideal or noisy QAOA best-of-batch trials for one depth.

    Args:
        side: Square-grid side length.
        edges: Grid edges.
        weights: Ising objective weights.
        parameters: Transfer-parameter table keyed by QAOA depth.
        depth: QAOA circuit depth.
        mode: Either ``"ideal"`` or ``"noisy"``.
        batch_size: Number of circuit samples per trial.
        trial_count: Number of independent best-of-batch trials.
        seed: Base random seed.
        schedule: Contraction schedule mode passed to ``PilotWaveSampler``.
        cotengra_optimizer: Cotengra optimizer preset.
        cotengra_max_repeats: Cotengra optimizer repeat count.
        contraction_backend: Batched contraction backend.
        memory_limit_bytes: Approximate amplitude-oracle microbatch memory
            limit.
        noise_model: Noise parameters used when ``mode == "noisy"``.
        inner_progress: Whether ``sample_many`` should show its operation-level
            progress bar.

    Returns:
        DataFrame with one best energy per trial.

    Implementation details:
        Fig. 3 conceptually repeats ``trial_count`` independent batches of
        ``batch_size`` samples. The experiment should not add another Python
        loop around the sampler: for a fixed ``mode/depth`` we draw all
        ``trial_count * batch_size`` QAOA samples in one batched sampler call and
        reshape the returned bitstrings into best-of-batch trials.
    """

    if depth not in parameters:
        raise ValueError(f"transfer parameters do not contain p={depth}")
    if mode not in {"ideal", "noisy"}:
        raise ValueError(f"unsupported QAOA mode: {mode}")

    run_label = f"QAOA p={depth} ({mode})"
    print(f"{run_label}: rescale transfer parameters", flush=True)
    gammas = rescale_gamma(side * side, len(edges), weights, parameters[depth]["gamma"])
    betas = np.asarray(parameters[depth]["beta"], dtype=float)

    print(f"{run_label}: build circuit", flush=True)
    circuit = qaoa_circuit(weighted_grid_model(side, edges, weights), gammas=gammas, betas=betas)
    if mode == "noisy":
        print(f"{run_label}: insert article noise channels", flush=True)
        circuit = with_noise(circuit, noise_model)

    print(f"{run_label}: prepare sampler/topology/schedules", flush=True)
    started = time.perf_counter()
    sampler = PilotWaveSampler(
        circuit,
        rng=np.random.default_rng(seed + 10_000 * (mode == "noisy") + depth),
        schedule=schedule,
        cotengra_optimizer=cotengra_optimizer,
        cotengra_max_repeats=cotengra_max_repeats,
        contraction_backend=contraction_backend,
    )
    print(f"{run_label}: sampler prepared in {time.perf_counter() - started:.2f}s", flush=True)

    total_samples = trial_count * batch_size
    print(f"{run_label}: sample {total_samples} trajectories", flush=True)
    started = time.perf_counter()
    samples = sampler.sample_many(
        total_samples,
        memory_limit_bytes=memory_limit_bytes,
        progress=inner_progress,
        progress_desc=run_label,
    ).reshape((trial_count, batch_size, side * side))
    print(f"{run_label}: sampled in {time.perf_counter() - started:.2f}s", flush=True)

    energies = reference_energy_from_bitstrings(edges, weights, samples)
    best_energies = np.min(energies, axis=1)
    rows = [
        {
            "algorithm": f"QAOA: p = {depth} ({mode})",
            "family": "QAOA",
            "mode": mode,
            "depth": depth,
            "trial": trial,
            "energy": float(energy),
        }
        for trial, energy in enumerate(best_energies)
    ]
    return pd.DataFrame(rows)


def simulated_annealing_baseline(
    num_qubits: int,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    num_reads: int,
    num_sweeps: int,
    seed: int,
) -> float:
    """Compute the SA reference line with D-Wave Neal.

    Args:
        num_qubits: Number of Ising variables.
        edges: Grid edges.
        weights: Ising objective weights.
        num_reads: Number of annealing reads.
        num_sweeps: Number of sweeps per read.
        seed: Random seed passed to Neal.

    Returns:
        Best SA energy in the same ``s @ J @ s`` convention as the histogram.

    Implementation details:
        Neal's Ising energy is ``sum_edges J_ij s_i s_j``, while the histogram
        plots ``s @ J @ s`` for a symmetric adjacency matrix, so the edge
        biases passed to Neal are doubled.
    """

    import neal

    linear = {qubit: 0.0 for qubit in range(num_qubits)}
    quadratic = {
        (int(left), int(right)): 2.0 * float(weight)
        for (left, right), weight in zip(edges, weights, strict=True)
    }
    sampler = neal.SimulatedAnnealingSampler()
    sampleset = sampler.sample_ising(
        linear,
        quadratic,
        num_reads=int(num_reads),
        num_sweeps=int(num_sweeps),
        seed=int(seed),
    )
    return float(sampleset.first.energy)


def run_experiment(
    side: int,
    depths: tuple[int, ...],
    modes: tuple[str, ...],
    batch_size: int,
    trial_count: int,
    trial_chunk_size: int,
    seed: int,
    transfer_csv: Path,
    noise_scale: float,
    schedule: str,
    cotengra_optimizer: str,
    cotengra_max_repeats: int,
    contraction_backend: str,
    memory_limit_bytes: int,
    sa_reads: int,
    sa_sweeps: int,
    progress: bool,
    inner_progress: bool,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, float]:
    """Run the complete Fig. 3-style comparison for one square grid.

    Args:
        side: Square-grid side length.
        depths: QAOA/Hastings depths to include.
        modes: QAOA modes, usually ``("ideal", "noisy")``.
        batch_size: Number of candidate samples per best-of-batch trial.
        trial_count: Number of best-of-batch trials.
        trial_chunk_size: Number of trials processed per chunk for the cheap
            classical baselines. QAOA sampling is intentionally not chunked
            here: each ``mode/depth`` uses one ``sample_many`` call.
        seed: Base random seed.
        transfer_csv: CSV with fixed QAOA transfer parameters.
        noise_scale: Scale factor for ``NoiseModel.article``.
        schedule: Contraction schedule mode.
        cotengra_optimizer: Cotengra optimizer preset.
        cotengra_max_repeats: Cotengra optimizer repeat count.
        contraction_backend: Batched contraction backend.
        memory_limit_bytes: Approximate amplitude-oracle microbatch memory
            limit.
        sa_reads: Number of Neal reads for the SA baseline.
        sa_sweeps: Number of Neal sweeps for the SA baseline.
        progress: Whether to show outer progress bars.
        inner_progress: Whether to show operation-level progress inside QAOA
            sampling.
        output_dir: Optional directory where partial CSVs are written after
            every completed algorithm.

    Returns:
        Pair ``(data, sa_energy)``. ``data`` has one row per best-of-batch
        trial; ``sa_energy`` is the vertical reference-line value.
    """

    parameters = load_transfer_parameters(transfer_csv)
    edges, weights = random_weighted_grid(side, seed)
    num_qubits = side * side
    j_matrix = symmetric_adjacency(num_qubits, edges, weights)
    noise_model = NoiseModel.article(noise_scale=noise_scale)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"grid={side}x{side}, N={num_qubits}", flush=True)
    print(f"trials={trial_count}, batch_size={batch_size}, depths={depths}", flush=True)
    print("SA baseline: run Neal simulated annealing", flush=True)
    sa_energy = simulated_annealing_baseline(
        num_qubits,
        edges,
        weights,
        num_reads=sa_reads,
        num_sweeps=sa_sweeps,
        seed=seed + 777,
    )
    print(f"SA baseline energy = {sa_energy:.6g}", flush=True)

    frames: list[pd.DataFrame] = []

    print("Uniform: sample best-of-batch trials", flush=True)
    frames.append(
        run_uniform_trials(
            num_qubits,
            edges,
            weights,
            batch_size,
            trial_count,
            np.random.default_rng(seed + 1),
            trial_chunk_size,
            progress,
        )
    )
    write_partial(frames, output_dir)

    for depth in depths:
        print(f"Hastings p={depth}: sample best-of-batch trials", flush=True)
        frames.append(
            run_hastings_trials(
                j_matrix,
                edges,
                weights,
                depth,
                batch_size,
                trial_count,
                np.random.default_rng(seed + 100 + depth),
                trial_chunk_size,
                progress,
            )
        )
        write_partial(frames, output_dir)

    for mode in modes:
        for depth in depths:
            frames.append(
                run_qaoa_trials(
                    side,
                    edges,
                    weights,
                    parameters,
                    depth,
                    mode,
                    batch_size,
                    trial_count,
                    seed,
                    schedule,
                    cotengra_optimizer,
                    cotengra_max_repeats,
                    contraction_backend,
                    memory_limit_bytes,
                    noise_model,
                    inner_progress,
                )
            )
            write_partial(frames, output_dir)

    data = pd.concat(frames, ignore_index=True)
    data.insert(0, "side", side)
    data.insert(1, "num_qubits", num_qubits)
    data.insert(2, "batch_size", batch_size)
    return data, sa_energy


def symmetric_adjacency(
    num_qubits: int,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
) -> np.ndarray:
    """Build the symmetric coupling matrix used by Hastings.

    Args:
        num_qubits: Number of Ising variables.
        edges: Grid edges.
        weights: Ising objective weights.

    Returns:
        Symmetric ``num_qubits x num_qubits`` adjacency matrix.
    """

    matrix = np.zeros((num_qubits, num_qubits), dtype=float)
    for (left, right), weight in zip(edges, weights, strict=True):
        matrix[left, right] = float(weight)
        matrix[right, left] = float(weight)
    return matrix


def trial_chunks(trial_count: int, trial_chunk_size: int) -> list[tuple[int, int]]:
    """Split best-of-batch trials into deterministic chunks.

    Args:
        trial_count: Total number of trials.
        trial_chunk_size: Maximum number of trials per chunk.

    Returns:
        List of half-open ``(start, stop)`` trial ranges.
    """

    if trial_count <= 0:
        raise ValueError("trial_count must be positive")
    if trial_chunk_size <= 0:
        raise ValueError("trial_chunk_size must be positive")
    return [
        (start, min(trial_count, start + trial_chunk_size))
        for start in range(0, trial_count, trial_chunk_size)
    ]


def write_partial(frames: list[pd.DataFrame], output_dir: Path | None) -> None:
    """Write partial experiment data after each completed algorithm.

    Args:
        frames: Completed result frames.
        output_dir: Directory for ``hastings_fig3_partial.csv`` or ``None``.
    """

    if output_dir is None:
        return
    pd.concat(frames, ignore_index=True).to_csv(
        output_dir / "hastings_fig3_partial.csv",
        index=False,
    )


def summarize_results(data: pd.DataFrame, sa_energy: float) -> pd.DataFrame:
    """Summarize best-of-batch energy distributions by algorithm.

    Args:
        data: Trial-level best-energy data.
        sa_energy: SA baseline energy.

    Returns:
        Summary table with mean, standard deviation, and quantiles.
    """

    summary = (
        data.groupby(["side", "num_qubits", "algorithm"], sort=False)["energy"]
        .agg(["count", "mean", "std", "min", "median"])
        .reset_index()
    )
    summary["sa_energy"] = float(sa_energy)
    return summary


def plot_fig3_distribution(
    data: pd.DataFrame,
    sa_energy: float,
    output_path: Path | None = None,
    bins: int = 40,
):
    """Plot the Fig. 3-style histogram.

    Args:
        data: Trial-level best-energy data.
        sa_energy: SA baseline energy drawn as a vertical dashed line.
        output_path: Optional image path. If provided, the figure is saved.
        bins: Number of histogram bins per panel.

    Returns:
        Matplotlib figure.
    """

    import matplotlib.pyplot as plt

    sides = list(dict.fromkeys(data["side"].tolist()))
    fig, axes = plt.subplots(
        1,
        len(sides),
        figsize=(6.2 * len(sides), 3.8),
        squeeze=False,
        sharey=True,
    )
    color_by_algorithm = {
        "Uniform": "#bdbdbd",
        "QAOA: p = 2 (noisy)": "#9fb3ff",
        "QAOA: p = 2 (ideal)": "#6366ff",
        "QAOA: p = 1 (noisy)": "#66bd63",
        "QAOA: p = 1 (ideal)": "#98df8a",
        "Hastings: p = 2": "#fdbf4f",
        "Hastings: p = 1": "#f1cf82",
    }
    draw_order = [
        "Uniform",
        "QAOA: p = 2 (noisy)",
        "QAOA: p = 2 (ideal)",
        "QAOA: p = 1 (noisy)",
        "QAOA: p = 1 (ideal)",
        "Hastings: p = 2",
        "Hastings: p = 1",
    ]

    for ax, side in zip(axes[0], sides, strict=True):
        panel = data[data["side"] == side]
        global_min = min(float(panel["energy"].min()), float(sa_energy))
        global_max = float(panel["energy"].max())
        bin_edges = np.linspace(global_min, global_max, int(bins) + 1)

        for algorithm in draw_order:
            values = panel.loc[panel["algorithm"] == algorithm, "energy"].to_numpy()
            if values.size == 0:
                continue
            ax.hist(
                values,
                bins=bin_edges,
                color=color_by_algorithm.get(algorithm, None),
                alpha=0.68 if algorithm != "Uniform" else 0.85,
                histtype="stepfilled",
                linewidth=0.8,
                label=algorithm,
            )

        ax.axvline(sa_energy, color="#555555", linestyle="--", linewidth=2.0, zorder=0)
        ymax = ax.get_ylim()[1]
        ax.text(
            sa_energy,
            0.92 * ymax,
            "Best solution (SA)",
            rotation=90,
            va="top",
            ha="right",
            color="#555555",
        )
        ax.set_title(r"$N$ = " + f"{int(side) * int(side)}")
        ax.set_xlabel("Energy")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
        ax.legend(frameon=False, fontsize=9)

    axes[0, 0].set_ylabel("Counts")
    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
    return fig


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    memory_limit_bytes = int(args.memory_limit_gb * 1024**3)
    data, sa_energy = run_experiment(
        side=args.side,
        depths=tuple(args.depths),
        modes=tuple(args.modes),
        batch_size=args.batch_size,
        trial_count=args.trial_count,
        trial_chunk_size=args.trial_chunk_size,
        seed=args.seed,
        transfer_csv=args.transfer_csv,
        noise_scale=args.noise_scale,
        schedule=args.schedule,
        cotengra_optimizer=args.cotengra_optimizer,
        cotengra_max_repeats=args.cotengra_max_repeats,
        contraction_backend=args.contraction_backend,
        memory_limit_bytes=memory_limit_bytes,
        sa_reads=args.sa_reads,
        sa_sweeps=args.sa_sweeps,
        progress=args.progress,
        inner_progress=args.inner_progress,
        output_dir=output_dir,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "hastings_fig3_best_energies.csv"
    summary_path = output_dir / "hastings_fig3_summary.csv"
    data.to_csv(data_path, index=False)
    summarize_results(data, sa_energy).to_csv(summary_path, index=False)
    print(f"wrote {data_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapted Hastings/QAOA Fig. 3 experiment.")
    parser.add_argument("--side", type=int, default=10)
    parser.add_argument("--depths", type=int, nargs="+", default=(1, 2))
    parser.add_argument("--modes", nargs="+", choices=("ideal", "noisy"), default=("ideal", "noisy"))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--trial-count", type=int, default=4000)
    parser.add_argument("--trial-chunk-size", type=int, default=10)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--transfer-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "transfer.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/hastings_fig3"))
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--schedule", choices=("auto", "cotengra", "greedy"), default="cotengra")
    parser.add_argument("--cotengra-optimizer", choices=("random-greedy", "hyper"), default="random-greedy")
    parser.add_argument("--cotengra-max-repeats", type=int, default=16)
    parser.add_argument("--contraction-backend", choices=("numpy", "torch"), default="torch")
    parser.add_argument("--sa-reads", type=int, default=100)
    parser.add_argument("--sa-sweeps", type=int, default=2000)
    parser.add_argument("--no-progress", action="store_false", dest="progress", default=True)
    parser.add_argument(
        "--no-inner-progress",
        action="store_false",
        dest="inner_progress",
        default=True,
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
