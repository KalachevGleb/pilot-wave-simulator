import unittest

import numpy as np

from pilot_wave import Channel, Circuit, DensityMatrixSimulator, PilotWaveSampler
from pilot_wave.gates import H, X, Z, cnot, rx, rz
from pilot_wave.matrix import is_diagonal, monomial_permutation
from pilot_wave.noise import amplitude_damping, depolarizing
from pilot_wave.sampler import empirical_probabilities
from pilot_wave.tn import PreparedTensorNetwork, gate_tensor


class ReferenceAndPilotWaveTests(unittest.TestCase):
    def assert_probabilities_close(self, empirical, expected, atol):
        all_bitstrings = set(empirical) | set(expected)
        for bitstring in all_bitstrings:
            self.assertLessEqual(
                abs(empirical.get(bitstring, 0.0) - expected.get(bitstring, 0.0)),
                atol,
                msg=f"probability mismatch for {bitstring}",
            )

    def test_density_matrix_reference_handles_amplitude_damping(self):
        circuit = Circuit(1)
        circuit.gate(X, [0], name="X")
        circuit.channel(amplitude_damping(0.25), [0], name="AD")

        probabilities = DensityMatrixSimulator().probabilities(circuit)

        self.assertAlmostEqual(probabilities[(0,)], 0.25, places=12)
        self.assertAlmostEqual(probabilities[(1,)], 0.75, places=12)

    def test_tensor_network_amplitude_oracle_contracts_amplitudes(self):
        circuit = Circuit(1)
        circuit.gate(H, [0], name="H")

        prepared = PreparedTensorNetwork(circuit)
        amplitudes = prepared.amplitudes(circuit.operations, 1, [(0,), (1,)])

        np.testing.assert_allclose(
            amplitudes,
            np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)]),
            atol=1e-12,
        )

    def test_batched_tensor_network_amplitudes_match_scalar(self):
        circuit = Circuit(2)
        circuit.gate(H, [0], name="H")
        circuit.gate(cnot(), [0, 1], name="CNOT")

        prepared = PreparedTensorNetwork(circuit)
        bitstrings = np.array([(0, 0), (1, 1)], dtype=np.uint8)
        sample_indices = np.array([0, 1], dtype=np.int64)
        final_diagonal = np.ones((2, 2, 2), dtype=np.complex128)
        tensors = [
            np.stack([gate_tensor(H, 1), gate_tensor(H, 1)], axis=0),
            np.stack([gate_tensor(cnot(), 2), gate_tensor(cnot(), 2)], axis=0),
        ]

        batched = prepared.batched_amplitudes(
            tensors,
            2,
            bitstrings,
            sample_indices,
            final_diagonal,
        )
        scalar = prepared.amplitudes(circuit.operations, 2, bitstrings)

        np.testing.assert_allclose(batched, scalar, atol=1e-12)

    def test_prefix_projection_slices_diagonal_gate_on_initial_frontier_scalar(self):
        circuit = Circuit(2)
        circuit.gate(rz(0.3), [0], name="RZ0")
        circuit.gate(H, [1], name="H1")

        prepared = PreparedTensorNetwork(circuit, schedule="greedy", contraction_backend="numpy")
        amplitudes = prepared.amplitudes(
            circuit.operations,
            2,
            [(0, 0), (1, 0), (0, 1), (1, 1)],
        )

        phase = np.exp(-0.15j) / np.sqrt(2.0)
        np.testing.assert_allclose(
            amplitudes,
            np.array([phase, 0.0, phase, 0.0], dtype=np.complex128),
            atol=1e-12,
        )

    def test_pilot_wave_samples_diagonal_gate_on_initial_frontier_before_other_branch(self):
        circuit = Circuit(2)
        circuit.gate(rz(0.3), [0], name="RZ0")
        circuit.gate(H, [1], name="H1")

        sampler = PilotWaveSampler(
            circuit,
            rng=np.random.default_rng(0),
            schedule="greedy",
            contraction_backend="numpy",
        )
        samples = sampler.sample_many(400)

        np.testing.assert_array_equal(samples[:, 0], np.zeros(400, dtype=np.uint8))
        self.assertGreater(float(samples[:, 1].mean()), 0.35)
        self.assertLess(float(samples[:, 1].mean()), 0.65)

    def test_torch_batched_backend_matches_numpy(self):
        circuit = Circuit(2)
        circuit.gate(H, [0], name="H")
        circuit.gate(cnot(), [0, 1], name="CNOT")

        bitstrings = np.array([(0, 0), (1, 1), (0, 1), (1, 0)], dtype=np.uint8)
        sample_indices = np.array([0, 1, 0, 1], dtype=np.int64)
        final_diagonal = np.ones((2, 2, 2), dtype=np.complex128)
        tensors = [
            np.stack([gate_tensor(H, 1), gate_tensor(H, 1)], axis=0),
            np.stack([gate_tensor(cnot(), 2), gate_tensor(cnot(), 2)], axis=0),
        ]

        numpy_prepared = PreparedTensorNetwork(circuit, contraction_backend="numpy")
        torch_prepared = PreparedTensorNetwork(circuit, contraction_backend="torch")

        numpy_amplitudes = numpy_prepared.batched_amplitudes(
            tensors,
            2,
            bitstrings,
            sample_indices,
            final_diagonal,
        )
        torch_amplitudes = torch_prepared.batched_amplitudes(
            tensors,
            2,
            bitstrings,
            sample_indices,
            final_diagonal,
        )

        np.testing.assert_allclose(torch_amplitudes, numpy_amplitudes, atol=1e-12)

    def test_pilot_wave_matches_bell_distribution(self):
        circuit = Circuit(2)
        circuit.gate(H, [0], name="H")
        circuit.gate(cnot(), [0, 1], name="CNOT")

        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(1234))
        samples = sampler.sample_many(6000)
        empirical = empirical_probabilities(samples)
        expected = DensityMatrixSimulator().probabilities(circuit)

        self.assert_probabilities_close(empirical, expected, atol=0.035)

    def test_large_prefix_probabilities_do_not_freeze_updates(self):
        circuit = Circuit(60)
        for qubit in range(circuit.num_qubits):
            circuit.gate(H, [qubit], name=f"H{qubit}")

        sampler = PilotWaveSampler(
            circuit,
            rng=np.random.default_rng(123),
            schedule="greedy",
        )
        samples = sampler.sample_many(300)

        # Regression check for the PW transition normalizer: after many H
        # gates, a valid full-bitstring prefix probability is exponentially
        # small. It still must be normalized relatively inside the local block;
        # otherwise high-index qubits stay frozen at zero.
        tail_marginals = samples[:, -10:].mean(axis=0)
        self.assertGreater(float(np.min(tail_marginals)), 0.25)
        self.assertLess(float(np.max(tail_marginals)), 0.75)

    def test_noisy_pilot_wave_matches_density_matrix_reference(self):
        circuit = Circuit(2)
        circuit.gate(H, [0], name="H")
        circuit.gate(cnot(), [0, 1], name="CNOT")
        circuit.channel(amplitude_damping(0.30), [0], name="AD0")
        circuit.gate(rx(0.73), [1], name="RX1")
        circuit.channel(depolarizing(0.18), [1], name="DEP1")

        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(20240525))
        samples = sampler.sample_many(30000)
        empirical = empirical_probabilities(samples)
        expected = DensityMatrixSimulator().probabilities(circuit)

        self.assert_probabilities_close(empirical, expected, atol=0.015)

    def test_scalar_sample_path_matches_density_matrix_reference(self):
        circuit = Circuit(2)
        circuit.gate(H, [0], name="H")
        circuit.gate(cnot(), [0, 1], name="CNOT")
        circuit.channel(amplitude_damping(0.30), [0], name="AD0")

        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(777))
        samples = np.array([sampler.sample() for _ in range(4000)], dtype=np.uint8)
        empirical = empirical_probabilities(samples)
        expected = DensityMatrixSimulator().probabilities(circuit)

        self.assert_probabilities_close(empirical, expected, atol=0.04)

    def test_structure_classification_is_exact(self):
        # rx(pi) is the X gate up to phase, but its diagonal entries are
        # cos(pi/2) ~ 6e-17, not exact zeros. Structural classification must
        # not use a numerical tolerance, so this gate is treated as a general
        # branching gate rather than a monomial one.
        nearly_antidiagonal = rx(np.pi)
        self.assertFalse(is_diagonal(nearly_antidiagonal))
        self.assertIsNone(monomial_permutation(nearly_antidiagonal))

        # The sampled distribution must still be exact: amplitude queries give
        # probability ~1 to the flipped state.
        circuit = Circuit(1)
        circuit.gate(nearly_antidiagonal, [0], name="RX(pi)")
        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(5))
        samples = sampler.sample_many(64)
        np.testing.assert_array_equal(samples, np.ones_like(samples))

        # Exact zeros written by construction must keep exact classification.
        self.assertTrue(is_diagonal(Z))
        self.assertEqual(monomial_permutation(X), [1, 0])

    def test_channel_rejects_inconsistent_kraus_factors(self):
        kraus = depolarizing(0.2)
        wrong_factors = tuple((X,) for _ in kraus)
        with self.assertRaises(ValueError):
            Channel(kraus=kraus, qubits=(0,), kraus_factors=wrong_factors)


if __name__ == "__main__":
    unittest.main()
