"""Structure classification and small-matrix helpers for the sampler.

Gate/Kraus structure classification is deliberately exact, with no numerical
tolerance. A zero entry in a gate or local Kraus factor is a structural zero:
it is written as an exact 0 when the matrix is constructed, and every
transformation applied to these matrices (X-mask conjugation, diagonal
fusion) maps exact zeros to exact zeros. A tolerance here would be a bug:
genuinely nonzero entries (for example ``cos(theta/2)`` for ``theta`` close
to pi, or amplitudes of order ``2**-n``) could fall below it and break the
block structure of the Markov update.

All matrices use the little-endian local basis from ``pilot_wave.bitops``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np


def is_diagonal(matrix: np.ndarray) -> bool:
    """Return whether all off-diagonal entries are exact zeros.

    Args:
        matrix: Square matrix.

    Returns:
        ``True`` iff ``matrix[i, j] == 0`` for all ``i != j``.

    Example:
        >>> from pilot_wave.gates import Z, rx
        >>> is_diagonal(Z), is_diagonal(rx(3.141592653589793))
        (True, False)
    """
    return bool(np.all(matrix == np.diag(np.diag(matrix))))


def monomial_permutation(matrix: np.ndarray) -> list[int] | None:
    """Recognize a monomial matrix (one nonzero entry per row and column).

    A monomial gate maps every basis state to a single basis state (times a
    phase/weight), so the pilot-wave update through it is deterministic.

    Args:
        matrix: Square matrix.

    Returns:
        ``None`` if the matrix is not monomial. Otherwise a list ``perm`` with
        ``perm[col] = row`` of the unique nonzero entry in each column, i.e.
        the gate maps basis state ``|col>`` to ``|perm[col]>``.

    Example:
        >>> from pilot_wave.gates import X, H
        >>> monomial_permutation(X), monomial_permutation(H)
        ([1, 0], None)
    """
    dim = matrix.shape[0]
    row_for_col: list[int] = []
    used_rows = set()
    for col in range(dim):
        rows = np.flatnonzero(matrix[:, col] != 0)
        if len(rows) != 1:
            return None
        row = int(rows[0])
        row_for_col.append(row)
        used_rows.add(row)
    if len(used_rows) != dim:
        return None
    return row_for_col


def is_antidiagonal_single_qubit(matrix: np.ndarray) -> bool:
    """Return whether a ``2 x 2`` matrix has exact zeros on the diagonal.

    Antidiagonal one-qubit Kraus factors are handled by the sampler as ``X``
    times a diagonal factor (PropagateX in the paper).

    Args:
        matrix: Matrix of any shape; non-``2 x 2`` inputs return ``False``.

    Returns:
        ``True`` iff the matrix is ``2 x 2`` with ``matrix[0, 0] == 0`` and
        ``matrix[1, 1] == 0``.
    """
    if matrix.shape != (2, 2):
        return False
    return matrix[0, 0] == 0 and matrix[1, 1] == 0


def local_x_operator(qubits: Sequence[int], x_mask: Sequence[int]) -> np.ndarray:
    """Build the local operator ``X^mask`` restricted to an operation's qubits.

    Args:
        qubits: Global qubit indices of the operation, in operation order.
        x_mask: Global ``0``/``1`` mask, one entry per circuit qubit; ``1``
            means an ``X`` error is pending on that qubit.

    Returns:
        ``2**k x 2**k`` permutation matrix that flips the local bit of every
        operation qubit whose mask entry is ``1``.
    """
    dim = 1 << len(qubits)
    operator = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        row = col
        for local_pos, qubit in enumerate(qubits):
            if int(x_mask[qubit]):
                row ^= 1 << local_pos
        operator[row, col] = 1.0
    return operator


def conjugate_by_x_mask(matrix: np.ndarray, qubits: Sequence[int], x_mask: Sequence[int]) -> np.ndarray:
    """Conjugate an operation matrix by pending X errors: ``X^m M X^m``.

    This implements PropagateX from the paper: instead of inserting ``X``
    gates into the tensor network, every later operation is rewritten in the
    bit-flipped frame. Exact zeros of ``matrix`` stay exact zeros, because
    conjugation by a permutation only reorders entries.

    Args:
        matrix: Operation matrix in the little-endian local basis of
            ``qubits``.
        qubits: Global qubit indices of the operation.
        x_mask: Global pending-X mask, one ``0``/``1`` entry per circuit qubit.

    Returns:
        The conjugated matrix; equal to ``matrix`` when the mask is zero on
        all operation qubits.
    """
    operator = local_x_operator(qubits, x_mask)
    return operator @ matrix @ operator


def tensor_product_local(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Tensor product of one-qubit matrices in little-endian qubit order.

    Args:
        matrices: One ``2 x 2`` matrix per qubit; ``matrices[k]`` acts on the
            bit at local position ``k`` (i.e. on ``qubits[k]`` of the owning
            operation).

    Returns:
        ``2**k x 2**k`` matrix with entries
        ``prod_k matrices[k][row_k, col_k]`` where ``row_k``/``col_k`` are the
        ``k``-th bits of the row/column index.

    Example:
        >>> from pilot_wave.gates import I, X
        >>> import numpy as np
        >>> np.array_equal(tensor_product_local([X, I]), np.kron(I, X))
        True
    """
    dim = 1 << len(matrices)
    out = np.zeros((dim, dim), dtype=np.complex128)
    for row in range(dim):
        for col in range(dim):
            value = 1.0 + 0.0j
            for local_pos, matrix in enumerate(matrices):
                row_bit = (row >> local_pos) & 1
                col_bit = (col >> local_pos) & 1
                value *= matrix[row_bit, col_bit]
            out[row, col] = value
    return out


def connected_block(matrix: np.ndarray, local_state: int) -> list[int]:
    """Find the connected block of basis states containing ``local_state``.

    Treat the exact nonzero pattern of ``matrix`` as an undirected graph on
    basis states (``matrix[i, j] != 0`` connects ``i`` and ``j``) and return
    the connected component of ``local_state``. A unitary restricted to such
    a block is itself unitary, which is what makes the block-local pilot-wave
    Markov update exact (BlockDecompose in the paper).

    Args:
        matrix: Square matrix with structural (exact) zeros.
        local_state: Little-endian local basis index of the current state.

    Returns:
        Sorted list of local basis indices in the block; always contains
        ``local_state``.

    Example:
        >>> from pilot_wave.gates import H, cnot
        >>> connected_block(H, 0)
        [0, 1]
        >>> connected_block(cnot(), 0)
        [0]
    """
    dim = matrix.shape[0]
    adjacency: list[list[int]] = [[] for _ in range(dim)]
    rows, cols = np.nonzero(matrix)
    for row, col in zip(rows, cols, strict=True):
        row = int(row)
        col = int(col)
        if row != col:
            adjacency[row].append(col)
            adjacency[col].append(row)

    seen = {local_state}
    queue: deque[int] = deque([local_state])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return sorted(seen)
