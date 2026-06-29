"""Shared helpers for the example scripts.

These encode the *plotting/objective conventions* used by the figures, not the
core algorithm, so they live alongside the examples rather than in the installed
``pilot_wave`` package. They are exercised by ``tests/test_examples_common.py``.

Energy convention: the figures use the objective ``s @ J @ s`` for a symmetric
adjacency matrix, which equals ``2 * sum_edges w_ij s_i s_j``. The spin of a
measured bit ``b`` is ``s = 1 - 2*b`` (bit ``0`` is spin ``+1``).
"""

from __future__ import annotations

import numpy as np

from pilot_wave.qaoa import IsingModel


def weighted_grid_model(
    side: int,
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
) -> IsingModel:
    """Build the zero-field cost model passed to ``pilot_wave.qaoa_circuit``.

    The QAOA helper emits ``RZZ(2*gamma*coupling)`` per edge; the examples use
    the edge weights directly as couplings and carry no local fields.

    Args:
        side: Square-grid side length (``side * side`` qubits).
        edges: Grid edges.
        weights: One coupling weight per edge, aligned with ``edges``.

    Returns:
        ``IsingModel`` with ``side * side`` qubits and zero local fields.
    """

    return IsingModel(
        num_qubits=side * side,
        edges=edges,
        couplings=np.asarray(weights, dtype=float),
        fields=np.zeros(side * side, dtype=float),
    )


def reference_energy_from_spins(
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    spins: np.ndarray,
) -> np.ndarray:
    """Evaluate the reference objective ``s @ J @ s`` for spin samples.

    Args:
        edges: Grid edges.
        weights: Edge weights in the symmetric adjacency matrix.
        spins: Spin array with shape ``(..., num_qubits)`` and values ``±1``.

    Returns:
        Objective values with shape ``spins.shape[:-1]``.

    Implementation details:
        A symmetric adjacency matrix stores each edge twice in ``s @ J @ s``,
        so the plotted energy is ``2 * sum_edges w_ij s_i s_j``.
    """

    spin_array = np.asarray(spins, dtype=float)
    flat = spin_array.reshape((-1, spin_array.shape[-1]))
    energies = np.zeros(flat.shape[0], dtype=float)
    for (left, right), weight in zip(edges, weights, strict=True):
        energies += 2.0 * float(weight) * flat[:, left] * flat[:, right]
    return energies.reshape(spin_array.shape[:-1])


def reference_energy_from_bitstrings(
    edges: tuple[tuple[int, int], ...],
    weights: np.ndarray,
    bitstrings: np.ndarray,
) -> np.ndarray:
    """Evaluate reference energies for sampled computational-basis bitstrings.

    Args:
        edges: Grid edges.
        weights: Ising objective weights.
        bitstrings: Bit array with shape ``(..., num_qubits)``; a single
            bitstring of shape ``(num_qubits,)`` yields a scalar (0-d array).

    Returns:
        Objective values with shape ``bitstrings.shape[:-1]``.
    """

    spins = 1.0 - 2.0 * np.asarray(bitstrings, dtype=float)
    return reference_energy_from_spins(edges, weights, spins)
