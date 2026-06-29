"""Bitstring helpers and the bit-ordering convention used by the package.

A computational-basis state of ``n`` qubits is represented in two
interchangeable forms:

- a *bitstring*: a length-``n`` sequence of ``0``/``1`` values where position
  ``q`` holds the state of qubit ``q``;
- an *integer index*: little-endian packing ``index = sum_q bits[q] << q``,
  so qubit ``0`` is the least significant bit.

The same little-endian rule applies locally to the qubits of a gate or
channel: for an operation on ``qubits = (q0, q1, ...)``, the local index packs
the bit of ``q0`` at position ``0``, ``q1`` at position ``1``, and so on. Gate
and Kraus matrices are written in this local basis: ``matrix[row, col]`` is
the amplitude ``<row|U|col>`` with little-endian local indices.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def bits_from_int(index: int, num_qubits: int) -> np.ndarray:
    """Unpack a little-endian basis-state index into a bit array.

    Args:
        index: Basis-state index in ``[0, 2**num_qubits)``.
        num_qubits: Number of qubits/bits to produce.

    Returns:
        ``uint8`` array of length ``num_qubits``; entry ``q`` is the state of
        qubit ``q``.

    Example:
        >>> bits_from_int(6, 4)
        array([0, 1, 1, 0], dtype=uint8)
    """
    return np.array([(index >> qubit) & 1 for qubit in range(num_qubits)], dtype=np.uint8)


def int_from_bits(bits: Sequence[int]) -> int:
    """Pack a bitstring into its little-endian basis-state index.

    Inverse of ``bits_from_int``.

    Args:
        bits: Sequence of ``0``/``1`` values, one per qubit.

    Returns:
        Integer index ``sum_q bits[q] << q``.

    Example:
        >>> int_from_bits([0, 1, 1, 0])
        6
    """
    index = 0
    for qubit, bit in enumerate(bits):
        index |= (int(bit) & 1) << qubit
    return index


def local_index(bits: Sequence[int], qubits: Sequence[int]) -> int:
    """Extract the local basis index of an operation's qubits.

    Args:
        bits: Global bitstring, one ``0``/``1`` entry per qubit.
        qubits: Global qubit indices of the operation, in operation order.

    Returns:
        Little-endian local index: the bit of ``qubits[k]`` is packed at
        position ``k``.

    Example:
        >>> local_index([1, 0, 1], qubits=(2, 0))
        3
    """
    index = 0
    for local_pos, qubit in enumerate(qubits):
        index |= (int(bits[qubit]) & 1) << local_pos
    return index


def set_local_bits(bits: Sequence[int], qubits: Sequence[int], local: int) -> np.ndarray:
    """Write a local basis index back into a copy of a global bitstring.

    Inverse of ``local_index`` for the touched positions; all other positions
    are copied unchanged.

    Args:
        bits: Global bitstring to copy.
        qubits: Global qubit indices receiving the new bits.
        local: Little-endian local index; bit ``k`` goes to ``qubits[k]``.

    Returns:
        New ``uint8`` bitstring array; the input is not modified.

    Example:
        >>> set_local_bits([0, 0, 0], qubits=(2, 0), local=3)
        array([1, 0, 1], dtype=uint8)
    """
    out = np.array(bits, dtype=np.uint8, copy=True)
    for local_pos, qubit in enumerate(qubits):
        out[qubit] = (local >> local_pos) & 1
    return out


def normalize_bitstrings(bitstrings: Iterable[Sequence[int]], num_qubits: int) -> list[tuple[int, ...]]:
    """Validate bitstrings and convert them to tuples of ints.

    Args:
        bitstrings: Iterable of length-``num_qubits`` sequences of ``0``/``1``
            values.
        num_qubits: Expected bitstring length.

    Returns:
        List of validated bitstring tuples, in input order.

    Raises:
        ValueError: If a bitstring has the wrong length or contains values
            other than ``0`` and ``1``.
    """
    normalized = []
    for bitstring in bitstrings:
        bits = tuple(int(bit) for bit in bitstring)
        if len(bits) != num_qubits:
            raise ValueError(f"expected bitstring of length {num_qubits}, got {len(bits)}")
        if any(bit not in (0, 1) for bit in bits):
            raise ValueError(f"bitstrings must contain only 0/1 values, got {bits}")
        normalized.append(bits)
    return normalized
