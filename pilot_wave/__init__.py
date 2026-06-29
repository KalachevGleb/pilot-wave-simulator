"""Reference implementation of the pilot-wave quantum circuit sampler.

See the paper "Pilot-Wave Simulator: Exact Classical Sampling from Ideal and
Noisy Quantum Circuits up to Hundreds of Qubits"
(https://arxiv.org/abs/2510.24218).

Quickstart — sample a Bell state and validate against the exact reference:

    >>> import numpy as np
    >>> from pilot_wave import Circuit, DensityMatrixSimulator, PilotWaveSampler
    >>> from pilot_wave.gates import H, cnot
    >>> bell = Circuit(2).gate(H, [0]).gate(cnot(), [0, 1])
    >>> sampler = PilotWaveSampler(bell, rng=np.random.default_rng(0))
    >>> samples = sampler.sample_many(1000)        # shape (1000, 2)
    >>> sorted(set(tuple(sample) for sample in samples.tolist()))
    [(0, 0), (1, 1)]
    >>> exact = DensityMatrixSimulator().probabilities(bell)

Noisy circuits are built with :func:`pilot_wave.noise.with_noise`, QAOA
circuits with :func:`pilot_wave.qaoa.qaoa_circuit`.
"""

from .circuit import Channel, Circuit, Gate
from .reference import DensityMatrixSimulator
from .sampler import PilotWaveSampler

__all__ = [
    "Channel",
    "Circuit",
    "DensityMatrixSimulator",
    "Gate",
    "PilotWaveSampler",
]
