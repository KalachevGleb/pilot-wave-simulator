"""Unit tests for the shared example helpers in ``examples.common``.

The example scripts themselves are not under test, but the logic they share
(model construction and the plotting energy objective) is consolidated here and
covered directly, including a check against an independent reference formula so
the consolidated implementation cannot silently drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.common import (
    reference_energy_from_bitstrings,
    reference_energy_from_spins,
    weighted_grid_model,
)
from pilot_wave.qaoa import grid_edges


def _independent_energy(edges, weights, spins):
    """Plain ``2 * sum_edges w_ij s_i s_j`` written out independently."""
    total = 0.0
    for (left, right), weight in zip(edges, weights, strict=True):
        total += 2.0 * float(weight) * float(spins[left]) * float(spins[right])
    return total


def test_weighted_grid_model_is_zero_field():
    edges = grid_edges(2, 2)
    weights = np.array([0.5, -1.0, 2.0, 0.25])
    model = weighted_grid_model(2, edges, weights)

    assert model.num_qubits == 4
    assert model.edges == edges
    np.testing.assert_array_equal(model.couplings, weights)
    np.testing.assert_array_equal(model.fields, np.zeros(4))


def test_weighted_grid_model_copies_weights_as_float():
    edges = grid_edges(2, 2)
    model = weighted_grid_model(2, edges, [1, -2, 3, 4])
    assert model.couplings.dtype == np.float64


def test_energy_matches_independent_reference():
    edges = grid_edges(3, 3)
    rng = np.random.default_rng(0)
    weights = rng.normal(size=len(edges))
    for _ in range(20):
        spins = rng.choice([-1.0, 1.0], size=9)
        got = reference_energy_from_spins(edges, weights, spins)
        assert got.shape == ()
        np.testing.assert_allclose(float(got), _independent_energy(edges, weights, spins))


def test_bitstrings_match_spins():
    edges = grid_edges(2, 3)
    weights = np.array([1.0, -0.5, 2.0, 0.75, -1.5, 0.3, 1.1])
    bits = np.array([[0, 1, 0, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
    spins = 1.0 - 2.0 * bits

    np.testing.assert_allclose(
        reference_energy_from_bitstrings(edges, weights, bits),
        reference_energy_from_spins(edges, weights, spins),
    )


def test_batched_shape_is_preserved():
    edges = grid_edges(2, 2)
    weights = np.array([1.0, 1.0, 1.0, 1.0])
    spins = np.ones((5, 7, 4))
    energies = reference_energy_from_spins(edges, weights, spins)
    assert energies.shape == (5, 7)
    # all-aligned spins: every edge contributes 2 * w, four edges -> 8.0
    np.testing.assert_allclose(energies, np.full((5, 7), 8.0))


def test_single_bitstring_is_scalar():
    edges = grid_edges(2, 2)
    weights = np.array([1.0, 1.0, 1.0, 1.0])
    energy = reference_energy_from_bitstrings(edges, weights, np.zeros(4, dtype=int))
    assert energy.shape == ()
    assert float(energy) == pytest.approx(8.0)
