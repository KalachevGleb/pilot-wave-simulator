"""Exact density-matrix simulator used as an independent correctness reference.

This simulator stores the full ``2**n x 2**n`` density matrix, so it is only
usable for small circuits (the tests run it up to 9 qubits). It supports
arbitrary Kraus channels, not just the LSM channels required by the
pilot-wave sampler, which makes it a genuinely independent reference.
"""

from __future__ import annotations

import numpy as np

from .bitops import bits_from_int
from .circuit import Channel, Circuit, Gate


class DensityMatrixSimulator:
    """Exact density-matrix evolution of a ``Circuit``.

    Example:
        >>> from pilot_wave import Circuit
        >>> from pilot_wave.gates import H, cnot
        >>> bell = Circuit(2).gate(H, [0]).gate(cnot(), [0, 1])
        >>> probabilities = DensityMatrixSimulator().probabilities(bell)
        >>> round(probabilities[(0, 0)], 6), round(probabilities[(1, 1)], 6)
        (0.5, 0.5)
    """

    def final_density_matrix(self, circuit: Circuit) -> np.ndarray:
        """Evolve ``|0...0><0...0|`` through all operations of the circuit.

        Args:
            circuit: Circuit whose gates and channels are applied in order.

        Returns:
            Final ``2**n x 2**n`` complex density matrix; basis indices are
            little-endian as in ``pilot_wave.bitops``.

        Raises:
            TypeError: If the circuit contains an unsupported operation type.
        """
        dim = 1 << circuit.num_qubits
        rho = np.zeros((dim, dim), dtype=np.complex128)
        rho[0, 0] = 1.0

        for operation in circuit.operations:
            if isinstance(operation, Gate):
                rho = apply_operator_density(
                    rho,
                    operation.matrix,
                    operation.qubits,
                    circuit.num_qubits,
                )
            elif isinstance(operation, Channel):
                updated = np.zeros_like(rho)
                for kraus in operation.kraus:
                    updated += apply_operator_density(
                        rho,
                        kraus,
                        operation.qubits,
                        circuit.num_qubits,
                    )
                rho = updated
            else:
                raise TypeError(f"unsupported operation type: {type(operation)!r}")
        return rho

    def probabilities(self, circuit: Circuit) -> dict[tuple[int, ...], float]:
        """Compute the exact output distribution of the circuit.

        The diagonal of the final density matrix is clipped to non-negative
        values and renormalized, which absorbs small numerical drift.

        Args:
            circuit: Circuit to simulate.

        Returns:
            Mapping from every length-``n`` bitstring tuple to its probability
            (all ``2**n`` bitstrings are present).

        Raises:
            ValueError: If the final density matrix has zero trace.
        """
        rho = self.final_density_matrix(circuit)
        diag = np.real_if_close(np.diag(rho)).real
        diag = np.maximum(diag, 0.0)
        total = float(np.sum(diag))
        if total == 0.0:
            raise ValueError("density matrix has zero trace")
        diag = diag / total
        return {
            tuple(int(bit) for bit in bits_from_int(index, circuit.num_qubits)): float(probability)
            for index, probability in enumerate(diag)
        }

    def sample(
        self,
        circuit: Circuit,
        shots: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Draw measurement samples from the exact output distribution.

        Args:
            circuit: Circuit to simulate.
            shots: Number of samples.
            rng: Optional NumPy random generator.

        Returns:
            ``uint8`` array of shape ``(shots, num_qubits)`` of sampled
            bitstrings.
        """
        rng = np.random.default_rng() if rng is None else rng
        probabilities = self.probabilities(circuit)
        bitstrings = list(probabilities)
        weights = np.array([probabilities[bitstring] for bitstring in bitstrings], dtype=float)
        choices = rng.choice(len(bitstrings), size=int(shots), p=weights)
        return np.array([bitstrings[choice] for choice in choices], dtype=np.uint8)


def apply_operator_density(
    rho: np.ndarray,
    matrix: np.ndarray,
    qubits: tuple[int, ...],
    num_qubits: int,
) -> np.ndarray:
    """Apply ``M rho M^dagger`` for a local operator ``M``.

    Args:
        rho: ``2**n x 2**n`` density matrix.
        matrix: ``2**k x 2**k`` operator in the little-endian local basis of
            ``qubits``.
        qubits: Global qubit indices the operator acts on.
        num_qubits: Total number of qubits ``n``.

    Returns:
        New density matrix; the input is not modified.
    """
    tensor = rho.reshape((2,) * (2 * num_qubits), order="F")
    tensor = _apply_matrix_to_axes(tensor, matrix, qubits)
    tensor = _apply_matrix_to_axes(
        tensor,
        matrix.conj(),
        tuple(num_qubits + qubit for qubit in qubits),
    )
    dim = 1 << num_qubits
    return tensor.reshape((dim, dim), order="F")


def _apply_matrix_to_axes(
    tensor: np.ndarray,
    matrix: np.ndarray,
    axes: tuple[int, ...],
) -> np.ndarray:
    """Contract a local matrix into the given axes of a state tensor.

    The density matrix is viewed as a rank-``2n`` tensor with one axis per
    ket qubit followed by one axis per bra qubit (Fortran order keeps axis
    ``q`` aligned with bit ``q``). ``matrix`` is applied to ``axes`` as a
    single ``2**k``-dimensional matrix-vector product.
    """
    dim = 1 << len(axes)
    rest_axes = tuple(axis for axis in range(tensor.ndim) if axis not in axes)
    permutation = axes + rest_axes
    inverse = np.argsort(permutation)
    front_shape = (2,) * len(axes)
    rest_shape = tuple(tensor.shape[axis] for axis in rest_axes)
    transposed = np.transpose(tensor, permutation).reshape((dim, -1), order="F")
    updated = matrix @ transposed
    return np.transpose(updated.reshape(front_shape + rest_shape, order="F"), inverse)
