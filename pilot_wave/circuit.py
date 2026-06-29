"""Minimal circuit intermediate representation: gates, channels, circuits.

A ``Circuit`` is an ordered list of operations applied to the initial state
``|0...0>``. There are two kinds of operations:

- ``Gate`` — a unitary (or, internally, an effective non-unitary) matrix on a
  tuple of qubits;
- ``Channel`` — a noise channel given by Kraus operators on a tuple of qubits.

Matrices use the little-endian local basis described in
``pilot_wave.bitops``: ``matrix[row, col] = <row|U|col>`` with the bit of
``qubits[k]`` packed at position ``k`` of the local index.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np

from .matrix import tensor_product_local


def _as_qubits(qubits: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Validate and normalize a qubit tuple (unique, non-negative ints)."""
    out = tuple(int(qubit) for qubit in qubits)
    if len(set(out)) != len(out):
        raise ValueError(f"qubits must be unique, got {out}")
    if any(qubit < 0 for qubit in out):
        raise ValueError(f"qubits must be non-negative, got {out}")
    return out


def _validate_square_matrix(matrix: np.ndarray, qubit_count: int) -> None:
    """Check that a matrix is ``2**qubit_count`` square."""
    expected = 1 << qubit_count
    if matrix.shape != (expected, expected):
        raise ValueError(
            f"matrix shape {matrix.shape} is incompatible with {qubit_count} qubits; "
            f"expected {(expected, expected)}"
        )


@dataclass(frozen=True)
class Gate:
    """A matrix applied to a tuple of qubits.

    Attributes:
        matrix: ``2**k x 2**k`` complex matrix in the little-endian local
            basis of ``qubits`` (coerced to ``complex128``).
        qubits: Global qubit indices, length ``k``; ``qubits[0]`` is the least
            significant bit of the local basis index.
        name: Optional label used in diagnostics and operation counts.

    Example:
        >>> from pilot_wave.gates import H
        >>> Gate(matrix=H, qubits=(0,), name="H").qubits
        (0,)
    """

    matrix: np.ndarray
    qubits: tuple[int, ...]
    name: str = "gate"

    def __post_init__(self) -> None:
        qubits = _as_qubits(self.qubits)
        matrix = np.asarray(self.matrix, dtype=np.complex128)
        _validate_square_matrix(matrix, len(qubits))
        object.__setattr__(self, "qubits", qubits)
        object.__setattr__(self, "matrix", matrix)


@dataclass(frozen=True)
class Channel:
    """A noise channel ``rho -> sum_k K_k rho K_k^dagger`` on a tuple of qubits.

    The pilot-wave sampler additionally requires every Kraus operator to be a
    tensor product of one-qubit diagonal or antidiagonal factors (an LSM
    channel in the paper's terminology). For one-qubit channels each Kraus
    operator is its own factor; multi-qubit channels must supply
    ``kraus_factors`` explicitly.

    Attributes:
        kraus: Kraus operators, each a ``2**k x 2**k`` matrix in the
            little-endian local basis of ``qubits``.
        qubits: Global qubit indices, length ``k``.
        name: Optional label used in diagnostics.
        kraus_factors: Optional per-branch factorization. Entry ``i`` is a
            tuple of ``k`` one-qubit matrices whose tensor product (in
            ``qubits`` order, little-endian) must equal ``kraus[i]``; this is
            validated at construction.

    Example:
        >>> from pilot_wave.noise import bit_flip
        >>> channel = Channel(kraus=bit_flip(0.1), qubits=(0,), name="flip")
        >>> len(channel.kraus)
        2
    """

    kraus: tuple[np.ndarray, ...]
    qubits: tuple[int, ...]
    name: str = "channel"
    kraus_factors: tuple[tuple[np.ndarray, ...], ...] | None = None

    def __post_init__(self) -> None:
        qubits = _as_qubits(self.qubits)
        kraus = tuple(np.asarray(matrix, dtype=np.complex128) for matrix in self.kraus)
        if not kraus:
            raise ValueError("channel must contain at least one Kraus operator")
        for matrix in kraus:
            _validate_square_matrix(matrix, len(qubits))
        factors = self.kraus_factors
        if factors is not None:
            factors = tuple(
                tuple(np.asarray(matrix, dtype=np.complex128) for matrix in branch)
                for branch in factors
            )
            if len(factors) != len(kraus):
                raise ValueError("kraus_factors must have the same length as kraus")
            for branch_index, branch in enumerate(factors):
                if len(branch) != len(qubits):
                    raise ValueError("each Kraus factorization must have one factor per channel qubit")
                for factor in branch:
                    _validate_square_matrix(factor, 1)
                # Branch weights are computed from the full Kraus matrices while
                # the sampler applies the local factors, so a mismatch would
                # silently bias noisy sampling.
                if not np.allclose(tensor_product_local(branch), kraus[branch_index], atol=1e-12):
                    raise ValueError(
                        f"kraus_factors[{branch_index}] does not factorize kraus[{branch_index}] "
                        f"for channel {self.name!r}"
                    )
        object.__setattr__(self, "qubits", qubits)
        object.__setattr__(self, "kraus", kraus)
        object.__setattr__(self, "kraus_factors", factors)


Operation: TypeAlias = Gate | Channel


@dataclass
class Circuit:
    """An ordered list of gates and channels on ``num_qubits`` qubits.

    The implied initial state is ``|0...0>``; measurement of all qubits in the
    computational basis is implied at the end (the simulators sample final
    bitstrings).

    Attributes:
        num_qubits: Number of qubits; all operation qubits must be smaller.
        operations: Operations in application order.

    Example:
        >>> from pilot_wave.gates import H, cnot
        >>> bell = Circuit(2).gate(H, [0], name="H").gate(cnot(), [0, 1], name="CNOT")
        >>> len(bell.operations)
        2
    """

    num_qubits: int
    operations: list[Operation] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.num_qubits = int(self.num_qubits)
        if self.num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        for operation in self.operations:
            self._validate_operation(operation)

    def append(self, operation: Operation) -> "Circuit":
        """Append a validated ``Gate`` or ``Channel`` and return ``self``."""
        self._validate_operation(operation)
        self.operations.append(operation)
        return self

    def gate(
        self,
        matrix: np.ndarray,
        qubits: tuple[int, ...] | list[int],
        name: str = "gate",
    ) -> "Circuit":
        """Append a gate; see ``Gate`` for the matrix convention.

        Args:
            matrix: ``2**k x 2**k`` matrix in the little-endian local basis.
            qubits: ``k`` distinct global qubit indices.
            name: Optional label.

        Returns:
            ``self``, so calls can be chained.
        """
        return self.append(Gate(matrix=matrix, qubits=tuple(qubits), name=name))

    def channel(
        self,
        kraus: tuple[np.ndarray, ...] | list[np.ndarray],
        qubits: tuple[int, ...] | list[int],
        name: str = "channel",
        kraus_factors: tuple[tuple[np.ndarray, ...], ...] | list[tuple[np.ndarray, ...]] | None = None,
    ) -> "Circuit":
        """Append a noise channel; see ``Channel`` for the requirements.

        Args:
            kraus: Kraus operators of the channel.
            qubits: Distinct global qubit indices.
            name: Optional label.
            kraus_factors: Optional one-qubit factorization per Kraus branch
                (required by the pilot-wave sampler for multi-qubit channels).

        Returns:
            ``self``, so calls can be chained.
        """
        return self.append(
            Channel(
                kraus=tuple(kraus),
                qubits=tuple(qubits),
                name=name,
                kraus_factors=None if kraus_factors is None else tuple(kraus_factors),
            )
        )

    def _validate_operation(self, operation: Operation) -> None:
        """Check that an operation only references qubits of this circuit."""
        for qubit in operation.qubits:
            if qubit >= self.num_qubits:
                raise ValueError(
                    f"operation {operation.name!r} references qubit {qubit}, "
                    f"but circuit has {self.num_qubits} qubits"
                )
