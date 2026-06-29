"""QAOA circuit construction for Ising models on grids.

This module builds the QAOA ansatz used by the paper experiments: a layer of
Hadamards followed by ``p`` repetitions of an ``RZZ``/``RZ`` cost layer and an
``RX`` mixer layer.

Spin convention: a measured bit ``b`` corresponds to the spin
``s = 1 - 2*b`` (bit ``0`` is spin ``+1``). The Ising energy of ``IsingModel``
is ``E(s) = sum_edges J_e * s_i * s_j + sum_i h_i * s_i``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .circuit import Circuit
from .gates import H, rx, rz, rzz


@dataclass(frozen=True)
class IsingModel:
    """Ising problem instance ``E(s) = sum_e J_e s_i s_j + sum_i h_i s_i``.

    Attributes:
        num_qubits: Number of spins/qubits.
        edges: Pairs of zero-based qubit indices, one per coupling.
        couplings: Array of couplings ``J_e``, aligned with ``edges``.
        fields: Array of local fields ``h_i`` of length ``num_qubits``.
    """

    num_qubits: int
    edges: tuple[tuple[int, int], ...]
    couplings: np.ndarray
    fields: np.ndarray


def grid_edges(rows: int, cols: int) -> tuple[tuple[int, int], ...]:
    """List nearest-neighbor edges of a ``rows x cols`` grid.

    Qubits are numbered row-major: qubit ``r * cols + c`` sits at row ``r``,
    column ``c``. Each vertex is connected to its right and bottom neighbor.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.

    Returns:
        Tuple of ``(qubit, qubit)`` pairs; ``2 * rows * cols - rows - cols``
        edges in total.

    Example:
        >>> grid_edges(2, 2)
        ((0, 1), (0, 2), (1, 3), (2, 3))
    """
    edges: list[tuple[int, int]] = []
    for row in range(rows):
        for col in range(cols):
            qubit = row * cols + col
            if col + 1 < cols:
                edges.append((qubit, qubit + 1))
            if row + 1 < rows:
                edges.append((qubit, qubit + cols))
    return tuple(edges)


def random_grid_ising(
    rows: int,
    cols: int,
    rng: np.random.Generator,
    coupling_scale: float = 1.0,
    field_scale: float = 1.0,
) -> IsingModel:
    """Draw a random Ising instance on a grid with normal couplings and fields.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.
        rng: NumPy random generator; consumes ``len(edges) + rows*cols``
            normal draws.
        coupling_scale: Standard deviation of the edge couplings ``J_e``.
        field_scale: Standard deviation of the local fields ``h_i``.

    Returns:
        ``IsingModel`` with ``rows * cols`` qubits on the grid from
        ``grid_edges``.

    Example:
        >>> model = random_grid_ising(3, 3, np.random.default_rng(0))
        >>> model.num_qubits, len(model.edges)
        (9, 12)
    """
    edges = grid_edges(rows, cols)
    return IsingModel(
        num_qubits=rows * cols,
        edges=edges,
        couplings=rng.normal(0.0, coupling_scale, size=len(edges)),
        fields=rng.normal(0.0, field_scale, size=rows * cols),
    )


def random_weighted_grid(side: int, seed: int) -> tuple[tuple[tuple[int, int], ...], np.ndarray]:
    """Draw the standard-normal weighted square grid used by the experiments.

    Unlike ``random_grid_ising``, this returns raw edge weights without local
    fields, in the ``s @ J @ s`` energy convention of the example plots (a
    symmetric adjacency matrix counts every edge twice).

    Args:
        side: Square-grid side length (``side * side`` qubits).
        seed: Seed for ``np.random.default_rng``; the same seed reproduces the
            same problem instance across the examples.

    Returns:
        Pair ``(edges, weights)``: grid edges from ``grid_edges(side, side)``
        and one standard-normal weight per edge.
    """
    rng = np.random.default_rng(seed)
    edges = grid_edges(side, side)
    weights = rng.normal(size=len(edges))
    return edges, weights


def qaoa_circuit(
    model: IsingModel,
    gammas: tuple[float, ...] | list[float] | np.ndarray,
    betas: tuple[float, ...] | list[float] | np.ndarray,
) -> Circuit:
    """Build a depth-``p`` QAOA circuit for an Ising model.

    The circuit prepares ``|+...+>`` with Hadamards and then applies, for every
    layer ``t``: ``exp(-i*gamma_t*J_e*Z Z)`` for each edge (gate
    ``RZZ(2*gamma_t*J_e)``), ``exp(-i*gamma_t*h_i*Z)`` for each nonzero field
    (gate ``RZ(2*gamma_t*h_i)``), and the mixer ``RX(2*beta_t)`` on every
    qubit. Gates with exactly zero angle are skipped.

    Args:
        model: Ising instance supplying the graph, couplings, and fields.
        gammas: Cost-layer angles, one per QAOA layer.
        betas: Mixer-layer angles; must have the same length as ``gammas``.

    Returns:
        ``Circuit`` on ``model.num_qubits`` qubits. Measuring it in the
        computational basis samples the QAOA distribution; bit ``b`` maps to
        spin ``s = 1 - 2*b``.

    Raises:
        ValueError: If ``gammas`` and ``betas`` have different lengths.

    Example:
        >>> model = random_grid_ising(2, 2, np.random.default_rng(0))
        >>> circuit = qaoa_circuit(model, gammas=[0.31], betas=[0.27])
        >>> circuit.num_qubits
        4
    """
    gammas = tuple(float(gamma) for gamma in gammas)
    betas = tuple(float(beta) for beta in betas)
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have the same length")

    circuit = Circuit(model.num_qubits)
    for qubit in range(model.num_qubits):
        circuit.gate(H, (qubit,), name="H")

    for layer, (gamma, beta) in enumerate(zip(gammas, betas, strict=True)):
        for (left, right), coupling in zip(model.edges, model.couplings, strict=True):
            angle = 2.0 * gamma * float(coupling)
            if angle != 0.0:
                circuit.gate(rzz(angle), (left, right), name=f"RZZ[{layer}]")
        for qubit, field in enumerate(model.fields):
            angle = 2.0 * gamma * float(field)
            if angle != 0.0:
                circuit.gate(rz(angle), (qubit,), name=f"RZ[{layer}]")
        for qubit in range(model.num_qubits):
            circuit.gate(rx(2.0 * beta), (qubit,), name=f"RX[{layer}]")

    return circuit


def load_transfer_parameters(path: str | Path) -> dict[int, dict[str, list[float]]]:
    """Load fixed transferred QAOA angles from a CSV table.

    The experiments use precomputed "transfer" angles instead of optimizing
    QAOA variationally; the repository ships them in ``examples/transfer.csv``.

    Args:
        path: CSV file with columns ``p``, ``gamma``, and ``beta``, where
            ``gamma``/``beta`` hold comma-separated lists of ``p`` floats.

    Returns:
        Mapping from QAOA depth ``p`` to ``{"gamma": [...], "beta": [...]}``
        with ``p`` angles in each list.

    Example:
        >>> parameters = load_transfer_parameters("examples/transfer.csv")
        >>> parameters[1]["gamma"]
        [0.5]
    """
    parameters: dict[int, dict[str, list[float]]] = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            depth = int(row["p"])
            parameters[depth] = {
                "gamma": [float(value.strip()) for value in row["gamma"].split(",")],
                "beta": [float(value.strip()) for value in row["beta"].split(",")],
            }
    return parameters


def rescale_gamma(
    num_qubits: int,
    edge_count: int,
    weights: np.ndarray,
    gamma: list[float] | np.ndarray,
) -> np.ndarray:
    """Rescale transferred gamma angles to one weighted problem instance.

    Transferred angles are tabulated for unweighted regular graphs. For a
    weighted instance they are multiplied by
    ``arctan(1 / sqrt(d - 1)) / w_rms``, where ``d = 2 * edge_count /
    num_qubits`` is the average degree and ``w_rms`` is the RMS edge weight.
    Beta angles are not rescaled.

    Args:
        num_qubits: Number of graph vertices.
        edge_count: Number of graph edges.
        weights: Edge weights of the instance.
        gamma: Transferred gamma angles (for example from
            ``load_transfer_parameters``).

    Returns:
        Array of rescaled gamma angles, same length as ``gamma``.

    Raises:
        ValueError: If the average degree is not greater than one.
    """
    average_degree = 2.0 * edge_count / num_qubits
    if average_degree <= 1.0:
        raise ValueError("gamma rescaling expects average degree > 1")
    model_norm = float(np.sqrt(np.mean(weights * weights)))
    scaling = np.arctan(1.0 / np.sqrt(average_degree - 1.0)) / model_norm
    return - np.asarray(gamma, dtype=float) * scaling # apply minus sign to comply with convention in the source of transfer parameters
