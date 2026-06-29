import unittest

import numpy as np

from pilot_wave import DensityMatrixSimulator, PilotWaveSampler
from pilot_wave.circuit import Gate
from pilot_wave.noise import NoiseModel, with_noise
from pilot_wave.qaoa import qaoa_circuit, random_grid_ising
from pilot_wave.sampler import empirical_probabilities


class NoisyQaoaTests(unittest.TestCase):
    def build_noisy_qaoa(self, rows, cols, seed, noise_scale):
        rng = np.random.default_rng(seed)
        model = random_grid_ising(rows, cols, rng)
        circuit = qaoa_circuit(model, gammas=[0.31], betas=[0.27])
        return with_noise(circuit, NoiseModel.article(noise_scale=noise_scale))

    def test_noisy_qaoa_2x2_matches_density_matrix_distribution(self):
        circuit = self.build_noisy_qaoa(2, 2, seed=9, noise_scale=30.0)
        expected = DensityMatrixSimulator().probabilities(circuit)

        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(10))
        samples = sampler.sample_many(2000)
        empirical = empirical_probabilities(samples)

        all_bitstrings = set(empirical) | set(expected)
        max_error = max(abs(empirical.get(bits, 0.0) - expected.get(bits, 0.0)) for bits in all_bitstrings)
        total_variation = 0.5 * sum(
            abs(empirical.get(bits, 0.0) - expected.get(bits, 0.0)) for bits in all_bitstrings
        )

        self.assertLessEqual(max_error, 0.035)
        self.assertLessEqual(total_variation, 0.085)

    def test_noisy_qaoa_3x3_reuses_topology_and_matches_density_marginals(self):
        circuit = self.build_noisy_qaoa(3, 3, seed=7, noise_scale=25.0)
        operation_names = {operation.name for operation in circuit.operations}
        self.assertIn("depolarizing_1q", operation_names)
        self.assertIn("depolarizing_2q", operation_names)
        self.assertIn("amplitude_damping", operation_names)
        self.assertIn("phase_damping", operation_names)
        self.assertIn("readout_bit_flip", operation_names)

        expected = DensityMatrixSimulator().probabilities(circuit)
        expected_marginals = bit_marginals(expected, circuit.num_qubits)

        sampler = PilotWaveSampler(circuit, rng=np.random.default_rng(11))
        structural_gate_count = sum(isinstance(operation, Gate) for operation in circuit.operations)
        self.assertLess(structural_gate_count, len(circuit.operations))
        self.assertEqual(len(sampler.prepared.operation_topology), structural_gate_count)
        self.assertTrue(
            any(topology.diagonal and not topology.output_indices for topology in sampler.prepared.operation_topology)
        )

        prepared_id = id(sampler.prepared)
        first_batch = sampler.sample_many(200)
        second_batch = sampler.sample_many(200)
        self.assertEqual(id(sampler.prepared), prepared_id)

        samples = np.concatenate([first_batch, second_batch], axis=0)
        empirical_marginals = samples.mean(axis=0)
        max_marginal_error = float(np.max(np.abs(empirical_marginals - expected_marginals)))

        self.assertEqual(circuit.num_qubits, 9)
        self.assertLessEqual(max_marginal_error, 0.10)


def bit_marginals(probabilities, num_qubits):
    marginals = np.zeros(num_qubits, dtype=float)
    for bitstring, probability in probabilities.items():
        marginals += np.array(bitstring, dtype=float) * probability
    return marginals


if __name__ == "__main__":
    unittest.main()
