"""The article noise model: channels and the noisy-circuit transform.

Every channel here is an LSM channel in the paper's sense: each Kraus operator
factorizes into one-qubit diagonal or antidiagonal matrices, which is exactly
what the pilot-wave noisy update supports without changing the tensor-network
topology. Channels are built as plain Kraus tuples; ``with_noise`` assembles
them into a noisy circuit with explicit ``kraus_factors``.

The default ``NoiseModel`` parameters are the ones used in the paper:
depolarizing error per gate, amplitude/phase damping from gate durations and
``T1``/``Tphi`` timescales, and a readout bit-flip per qubit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuit import Channel, Circuit, Gate
from .gates import I, X, Y, Z
from .matrix import tensor_product_local


def bit_flip(probability: float) -> tuple[np.ndarray, ...]:
    """Kraus operators of a bit-flip channel.

    Args:
        probability: Probability of an ``X`` flip, in ``[0, 1]``.

    Returns:
        Tuple ``(sqrt(1-p)*I, sqrt(p)*X)``.
    """
    p = _probability(probability)
    return (np.sqrt(1.0 - p) * I, np.sqrt(p) * X)


def depolarizing(probability: float) -> tuple[np.ndarray, ...]:
    """Kraus operators of a one-qubit depolarizing channel.

    Args:
        probability: Total error probability ``p``; each Pauli error occurs
            with probability ``p/3``.

    Returns:
        Tuple ``(sqrt(1-p)*I, sqrt(p/3)*X, sqrt(p/3)*Y, sqrt(p/3)*Z)``.
    """
    p = _probability(probability)
    return (
        np.sqrt(1.0 - p) * I,
        np.sqrt(p / 3.0) * X,
        np.sqrt(p / 3.0) * Y,
        np.sqrt(p / 3.0) * Z,
    )


def two_qubit_depolarizing(probability: float) -> tuple[np.ndarray, ...]:
    """Full ``4 x 4`` Kraus operators of a two-qubit depolarizing channel.

    Args:
        probability: Total error probability ``p``; each of the 15 nontrivial
            Pauli pairs occurs with probability ``p/15``.

    Returns:
        Tuple of 16 Kraus operators, tensor products of the factor pairs from
        ``two_qubit_depolarizing_factors``.
    """
    return tuple(tensor_product_local(branch) for branch in two_qubit_depolarizing_factors(probability))


def two_qubit_depolarizing_factors(probability: float) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """One-qubit factor pairs of the two-qubit depolarizing channel.

    This is the ``kraus_factors`` form consumed by the pilot-wave sampler:
    branch ``(A, B)`` applies ``A`` to the first channel qubit and ``B`` to
    the second.

    Args:
        probability: Total error probability ``p``.

    Returns:
        16 factor pairs: ``(sqrt(1-p)*I, I)`` plus ``(sqrt(p/15)*P, Q)`` for
        every Pauli pair ``(P, Q) != (I, I)``.
    """
    p = _probability(probability)
    paulis = (I, X, Y, Z)
    branches: list[tuple[np.ndarray, np.ndarray]] = [(np.sqrt(1.0 - p) * I, I)]
    for left in paulis:
        for right in paulis:
            if left is I and right is I:
                continue
            branches.append((np.sqrt(p / 15.0) * left, right))
    return tuple(branches)


def amplitude_damping(gamma: float) -> tuple[np.ndarray, ...]:
    """Kraus operators of an amplitude-damping (T1 relaxation) channel.

    Args:
        gamma: Decay probability of ``|1> -> |0>``, in ``[0, 1]``.

    Returns:
        Tuple ``(diag(1, sqrt(1-g)), sqrt(g)*|0><1|)``; the second operator is
        antidiagonal, as required by the LSM noise path.
    """
    g = _probability(gamma)
    return (
        np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g)]], dtype=np.complex128),
        np.array([[0.0, np.sqrt(g)], [0.0, 0.0]], dtype=np.complex128),
    )


def phase_damping(gamma: float) -> tuple[np.ndarray, ...]:
    """Kraus operators of a phase-damping (pure dephasing) channel.

    Args:
        gamma: Dephasing probability, in ``[0, 1]``.

    Returns:
        Tuple ``(diag(1, sqrt(1-g)), diag(0, sqrt(g)))``; both operators are
        diagonal.
    """
    g = _probability(gamma)
    return (
        np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g)]], dtype=np.complex128),
        np.array([[0.0, 0.0], [0.0, np.sqrt(g)]], dtype=np.complex128),
    )


@dataclass(frozen=True)
class NoiseModel:
    """Gate-local noise parameters of the article device model.

    After every gate, ``with_noise`` inserts depolarizing noise on the gate
    qubits plus amplitude/phase damping derived from the gate duration; one
    readout bit-flip channel per qubit is appended at the end of the circuit.

    Attributes:
        single_qubit_error: Depolarizing probability after a one-qubit gate.
        two_qubit_error: Depolarizing probability after a two-qubit gate.
        readout_error: Bit-flip probability at readout.
        single_qubit_gate_time_ns: One-qubit gate duration.
        two_qubit_gate_time_ns: Two-qubit gate duration.
        relaxation_time_ns: ``T1`` timescale for amplitude damping.
        dephasing_time_ns: ``Tphi`` timescale for phase damping.
        depolarizing_scale: Multiplier on the depolarizing probabilities.
        damping_scale: Multiplier on the damping rates.
        readout_scale: Multiplier on the readout error probability.
    """

    single_qubit_error: float = 0.005
    two_qubit_error: float = 0.01
    readout_error: float = 0.05
    single_qubit_gate_time_ns: float = 30.0
    two_qubit_gate_time_ns: float = 80.0
    relaxation_time_ns: float = 100_000.0
    dephasing_time_ns: float = 50_000.0
    depolarizing_scale: float = 1.0
    damping_scale: float = 1.0
    readout_scale: float = 1.0

    @classmethod
    def article(cls, noise_scale: float = 1.0) -> "NoiseModel":
        """Article parameters with one overall noise multiplier.

        Args:
            noise_scale: Common scale applied to depolarizing, damping, and
                readout noise; ``1.0`` is the device model from the paper,
                larger values amplify all noise (useful to make effects
                visible on small validation circuits).

        Returns:
            ``NoiseModel`` with the default article parameters and all three
            scale factors set to ``noise_scale``.
        """
        return cls(
            depolarizing_scale=float(noise_scale),
            damping_scale=float(noise_scale),
            readout_scale=float(noise_scale),
        )


def with_noise(circuit: Circuit, model: NoiseModel) -> Circuit:
    """Insert noise channels into an ideal circuit.

    After every gate, the gate qubits receive depolarizing noise (one- or
    two-qubit) and per-qubit amplitude/phase damping computed from the gate
    duration. After all gates, every circuit qubit receives a readout
    bit-flip channel. The input circuit is not modified.

    Args:
        circuit: Ideal circuit; its gates are copied by reference.
        model: Noise parameters.

    Returns:
        New ``Circuit`` with the same gates interleaved with noise channels,
        all carrying explicit ``kraus_factors`` for the pilot-wave sampler.

    Example:
        >>> from pilot_wave.gates import H
        >>> noisy = with_noise(Circuit(1).gate(H, [0]), NoiseModel.article())
        >>> [operation.name for operation in noisy.operations]
        ['gate', 'depolarizing_1q', 'amplitude_damping', 'phase_damping', 'readout_bit_flip']
    """
    noisy = Circuit(circuit.num_qubits)
    for operation in circuit.operations:
        noisy.append(operation)
        if not isinstance(operation, Gate):
            continue
        gate_time = (
            model.single_qubit_gate_time_ns
            if len(operation.qubits) == 1
            else model.two_qubit_gate_time_ns
        )
        _append_gate_noise(noisy, operation.qubits, gate_time, model)
    _append_readout_noise(noisy, model)
    return noisy


def _append_gate_noise(
    circuit: Circuit,
    qubits: tuple[int, ...],
    gate_time_ns: float,
    model: NoiseModel,
) -> None:
    """Append post-gate depolarizing and damping channels for one gate."""
    if len(qubits) == 1:
        p1 = _scaled_probability(model.single_qubit_error, model.depolarizing_scale)
        if p1:
            kraus = depolarizing(p1)
            circuit.append(
                Channel(
                    kraus,
                    qubits,
                    name="depolarizing_1q",
                    kraus_factors=tuple((matrix,) for matrix in kraus),
                )
            )
    elif len(qubits) == 2:
        p2 = _scaled_probability(model.two_qubit_error, model.depolarizing_scale)
        if p2:
            factors = two_qubit_depolarizing_factors(p2)
            circuit.append(
                Channel(
                    tuple(tensor_product_local(branch) for branch in factors),
                    qubits,
                    name="depolarizing_2q",
                    kraus_factors=factors,
                )
            )
    elif len(qubits) > 3 and model.depolarizing_scale > 0:
        raise NotImplementedError("Depolarizing noise for gates with > 2 qubits not implemented")

    gamma_t1 = _time_probability(gate_time_ns, model.relaxation_time_ns, model.damping_scale)
    gamma_phi = _time_probability(gate_time_ns, model.dephasing_time_ns, model.damping_scale)
    for qubit in qubits:
        if gamma_t1:
            kraus = amplitude_damping(gamma_t1)
            circuit.append(
                Channel(
                    kraus,
                    (qubit,),
                    name="amplitude_damping",
                    kraus_factors=tuple((matrix,) for matrix in kraus),
                )
            )
        if gamma_phi:
            kraus = phase_damping(gamma_phi)
            circuit.append(
                Channel(
                    kraus,
                    (qubit,),
                    name="phase_damping",
                    kraus_factors=tuple((matrix,) for matrix in kraus),
                )
            )


def _append_readout_noise(circuit: Circuit, model: NoiseModel) -> None:
    """Append one readout bit-flip channel per circuit qubit."""
    probability = _scaled_probability(model.readout_error, model.readout_scale)
    if not probability:
        return
    for qubit in range(circuit.num_qubits):
        kraus = bit_flip(probability)
        circuit.append(
            Channel(
                kraus,
                (qubit,),
                name="readout_bit_flip",
                kraus_factors=tuple((matrix,) for matrix in kraus),
            )
        )


def _time_probability(duration_ns: float, timescale_ns: float, scale: float) -> float:
    """Decay probability ``1 - exp(-scale * duration / timescale)``."""
    if timescale_ns <= 0.0 or duration_ns <= 0.0 or scale <= 0.0:
        return 0.0
    return _probability(1.0 - np.exp(-float(scale) * float(duration_ns) / float(timescale_ns)))


def _scaled_probability(probability: float, scale: float) -> float:
    """Scale a probability and clip the result to ``[0, 1]``."""
    if scale <= 0.0:
        return 0.0
    return _probability(min(1.0, float(scale) * _probability(probability)))


def _probability(value: float) -> float:
    """Validate that a value is a probability in ``[0, 1]``."""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {value}")
    return value
