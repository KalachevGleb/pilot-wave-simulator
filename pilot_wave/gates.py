"""Standard gate matrices in the little-endian local basis.

All matrices are ``complex128`` and follow the convention from
``pilot_wave.bitops``: ``matrix[row, col] = <row|U|col>``, where local basis
indices pack the bit of ``qubits[k]`` at position ``k`` (qubit ``qubits[0]``
is the least significant bit).

Zero entries in these matrices are exact zeros; the sampler relies on that
for structure classification (see ``pilot_wave.matrix``).
"""

from __future__ import annotations

import numpy as np

#: Identity, Pauli, and Hadamard single-qubit gates.
I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)


def rx(theta: float) -> np.ndarray:
    """X rotation ``RX(theta) = exp(-i*theta/2 * X)``.

    Args:
        theta: Rotation angle in radians.

    Returns:
        ``2 x 2`` matrix ``cos(theta/2) * I - i*sin(theta/2) * X``.
    """
    return np.cos(theta / 2.0) * I - 1j * np.sin(theta / 2.0) * X


def rz(theta: float) -> np.ndarray:
    """Z rotation ``RZ(theta) = exp(-i*theta/2 * Z)``.

    Args:
        theta: Rotation angle in radians.

    Returns:
        ``2 x 2`` diagonal matrix ``diag(exp(-i*theta/2), exp(i*theta/2))``
        with exact off-diagonal zeros.
    """
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(np.complex128)


def rzz(theta: float) -> np.ndarray:
    """Two-qubit ZZ rotation ``RZZ(theta) = exp(-i*theta/2 * Z@Z)``.

    Args:
        theta: Rotation angle in radians.

    Returns:
        ``4 x 4`` diagonal matrix; the entry for local basis state ``|b1 b0>``
        is ``exp(-i*theta/2 * z0*z1)`` with ``z = 1 - 2*b``. Off-diagonal
        zeros are exact.
    """
    matrix = np.zeros((4, 4), dtype=np.complex128)
    for local in range(4):
        z0 = 1 if (local & 1) == 0 else -1
        z1 = 1 if ((local >> 1) & 1) == 0 else -1
        matrix[local, local] = np.exp(-0.5j * theta * z0 * z1)
    return matrix


def cnot() -> np.ndarray:
    """Controlled-NOT with control on ``qubits[0]`` and target on ``qubits[1]``.

    Returns:
        ``4 x 4`` permutation matrix in the little-endian local basis: the
        target bit (position ``1``) is flipped when the control bit
        (position ``0``) is set. Example: ``CNOT|01> = |11>`` where the right
        bit is the control.
    """
    matrix = np.zeros((4, 4), dtype=np.complex128)
    for col in range(4):
        control = col & 1
        target = (col >> 1) & 1
        if control:
            target ^= 1
        row = control | (target << 1)
        matrix[row, col] = 1.0
    return matrix
