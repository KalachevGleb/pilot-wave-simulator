from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Iterable, TypeVar

import numpy as np
from tqdm.auto import tqdm

from .bitops import local_index, set_local_bits
from .circuit import Channel, Circuit, Gate
from .gates import X
from .matrix import (
    connected_block,
    conjugate_by_x_mask,
    is_antidiagonal_single_qubit,
    is_diagonal,
    monomial_permutation,
    tensor_product_local,
)
from .tn import (
    CotengraOptimizer,
    ContractionBackend,
    PreparedTensorNetwork,
    ScheduleMethod,
    channel_column_weights,
    diagonal_gate_tensor,
    gate_tensor,
)


class PilotWaveSampler:
    """Reference pilot-wave sampler using tensor-network amplitude queries.

    The sampler follows the Markov update from the paper. It does not build or
    evolve a state vector. Amplitudes are computed by a prepared tensor-network
    oracle over the materialized prefix circuit.

    Implementation note:
        The expensive tensor-network topology and contraction schedules are
        prepared once in the constructor and reused by both scalar and batched
        sampling paths. Noise handling follows the LSM propagation rules from
        the paper where possible; the batching layout itself is an
        implementation detail of this reference code.

    Example:
        >>> import numpy as np
        >>> from pilot_wave import Circuit, PilotWaveSampler
        >>> from pilot_wave.gates import H, cnot
        >>> bell = Circuit(2).gate(H, [0]).gate(cnot(), [0, 1])
        >>> sampler = PilotWaveSampler(bell, rng=np.random.default_rng(0))
        >>> samples = sampler.sample_many(100)
        >>> samples.shape
        (100, 2)
    """

    def __init__(
        self,
        circuit: Circuit,
        rng: np.random.Generator | None = None,
        schedule: ScheduleMethod = "auto",
        cotengra_max_repeats: int = 16,
        cotengra_optimizer: CotengraOptimizer = "random-greedy",
        contraction_backend: ContractionBackend = "torch",
    ):
        """Prepare a reusable sampler for one circuit.

        Args:
            circuit: Circuit whose operations are sampled. Structural gates
                define the tensor-network topology; noise channels are handled
                by the pilot-wave noisy update and do not create schedule
                entries for supported LSM noise.
            rng: Optional NumPy random generator used for Markov transitions
                and Kraus branch sampling. A fresh default generator is created
                when omitted.
            schedule: Strategy used by ``PreparedTensorNetwork`` to build the
                full-circuit contraction schedule before sampling starts.
            cotengra_max_repeats: Number of cotengra optimizer repeats used
                when ``schedule`` asks cotengra to search for a path.
            cotengra_optimizer: Cotengra optimizer preset/name used to build
                the single reusable full-circuit schedule.
            contraction_backend: Batched contraction backend. ``"torch"`` is
                the default CPU backend because batched pair contractions are a
                runtime bottleneck; this parameter is an implementation detail,
                not part of the pilot-wave algorithm in the paper.

        Note:
            Gate/Kraus structure classification (diagonal, antidiagonal,
            monomial, connected blocks) is exact: zeros in these matrices are
            structural zeros by circuit construction. See ``pilot_wave.matrix``.
        """
        self.circuit = circuit
        self.prepared = PreparedTensorNetwork(
            circuit,
            prefix_lengths=amplitude_prefix_lengths(circuit),
            schedule=schedule,
            cotengra_max_repeats=cotengra_max_repeats,
            cotengra_optimizer=cotengra_optimizer,
            contraction_backend=contraction_backend,
        )
        self.rng = np.random.default_rng() if rng is None else rng

    def sample(self) -> tuple[int, ...]:
        """Draw one sample with the scalar reference path.

        Returns:
            Final measured bitstring as a tuple of ``0``/``1`` integers.
        """
        return self._sample_prepared()

    def sample_many(
        self,
        shots: int,
        memory_limit_bytes: int = 4 * 1024**3,
        progress: bool = False,
        progress_desc: str | None = None,
    ) -> np.ndarray:
        """Draw many samples with the batched reference path.

        Args:
            shots: Number of independent pilot-wave trajectories to generate.
            memory_limit_bytes: Approximate memory budget for microbatching
                amplitude requests inside the prepared tensor-network oracle.
            progress: Whether to show a per-operation progress bar.
            progress_desc: Optional label for the progress bar.

        Returns:
            Array of shape ``(shots, num_qubits)`` containing final measured
            bitstrings.
        """
        return self._sample_many_batched(
            int(shots),
            int(memory_limit_bytes),
            progress=bool(progress),
            progress_desc=progress_desc,
        )

    def _sample_many_batched(
        self,
        shots: int,
        memory_limit_bytes: int,
        progress: bool = False,
        progress_desc: str | None = None,
    ) -> np.ndarray:
        """Generate many PW trajectories together.

        Args:
            shots: Number of independent pilot-wave trajectories in the batch.
            memory_limit_bytes: Approximate memory budget passed to batched
                tensor-network amplitude queries. It controls microbatching of
                requested amplitudes, not the number of final samples.
            progress: Whether to display operation-level progress while the
                circuit is traversed.
            progress_desc: Optional progress-bar label.

        Returns:
            Array of final measured bitstrings with shape
            ``(shots, num_qubits)``.

        Implementation details:
            Each row of the batched arrays is one independent trajectory.
            ``state[sample_index]`` is the classical PW bitstring before
            propagated antidiagonal noise is applied. ``x_mask[sample_index]``
            stores propagated X-errors, so the physical bitstring is
            ``state XOR x_mask``. ``pending_diagonal[sample_index, qubit, bit]``
            stores sampled diagonal LSM factors waiting to be fused into the
            next structural gate touching that qubit. The tensor-network
            topology is never rebuilt here: ``materialized_tensors`` contains
            only per-trajectory tensor values for the already visited
            structural-gate prefix, using the schedules prepared in the
            constructor.
        """
        materialized_tensors: list[np.ndarray] = []

        # Start every trajectory in |0...0>. This is the classical
        # configuration in the PW Markov chain, not a state vector.
        state = np.zeros((shots, self.circuit.num_qubits), dtype=np.uint8)

        # Antidiagonal LSM noise is propagated forward as X masks, following
        # PropagateX in the paper appendix. This avoids inserting extra
        # non-diagonal tensors into the network.
        x_mask = np.zeros((shots, self.circuit.num_qubits), dtype=np.uint8)

        # Diagonal LSM factors are kept as one-qubit branch weights until the
        # next structural gate on that qubit. They will be fused into tensor
        # values without changing the tensor-network graph.
        pending_diagonal = np.ones(
            (shots, self.circuit.num_qubits, 2),
            dtype=np.complex128,
        )

        # This is intentionally progress over circuit operations, not only over
        # outer experiment loops.  A single PW batch can spend most of its time
        # inside ``sample_many`` while traversing gate-by-gate Markov updates
        # from Algorithm 1/2, so this is the level that makes long runs visible.
        operations = progress_iter(
            self.circuit.operations,
            enabled=progress,
            desc=progress_desc or f"PW sample_many[{shots}]",
            total=len(self.circuit.operations),
        )
        for operation in operations:
            if isinstance(operation, Gate):
                # Structural gates advance the prepared circuit prefix. They
                # can trigger PW Markov updates that require amplitude queries.
                self._append_gate_batch(
                    materialized_tensors,
                    operation,
                    state,
                    x_mask,
                    pending_diagonal,
                    memory_limit_bytes,
                )
            elif isinstance(operation, Channel):
                # Noise channels do not advance the structural TN prefix for
                # LSM noise. They only update x_mask / pending_diagonal.
                self._append_channel_batch(operation, state, x_mask, pending_diagonal)
            else:
                raise TypeError(f"unsupported operation type: {type(operation)!r}")

        # Apply any propagated X-errors to produce the final measured bitstrings.
        return np.bitwise_xor(state, x_mask)

    def _sample_prepared(self) -> tuple[int, ...]:
        """Draw one sample with the older scalar implementation.

        Returns:
            Final measured bitstring after applying the propagated X mask.

        Implementation details:
            This path mirrors the batched sampler but keeps one materialized
            prefix as ``Gate`` objects. It is useful as a simple correctness
            reference for the batched code, not as the performance path.
        """
        materialized: list[Gate] = []
        state = np.zeros(self.circuit.num_qubits, dtype=np.uint8)
        x_mask = np.zeros(self.circuit.num_qubits, dtype=np.uint8)
        pending_diagonal = [
            np.ones(2, dtype=np.complex128) for _ in range(self.circuit.num_qubits)
        ]

        for operation in self.circuit.operations:
            if isinstance(operation, Gate):
                self._append_gate(
                    self.prepared,
                    materialized,
                    operation,
                    state,
                    x_mask,
                    pending_diagonal,
                )
            elif isinstance(operation, Channel):
                self._append_channel(operation, state, x_mask, pending_diagonal)
            else:
                raise TypeError(f"unsupported operation type: {type(operation)!r}")

        return tuple(int(bit) for bit in np.bitwise_xor(state, x_mask))

    def _append_gate(
        self,
        prepared: PreparedTensorNetwork,
        materialized: list[Gate],
        gate: Gate,
        state: np.ndarray,
        x_mask: np.ndarray,
        pending_diagonal: list[np.ndarray],
    ) -> None:
        """Append one structural gate in the scalar path.

        Args:
            prepared: Prepared tensor-network oracle with reusable topology and
                contraction schedules.
            materialized: Scalar structural prefix already visited.
            gate: Next original circuit gate.
            state: Current classical PW bitstring before propagated X noise.
            x_mask: Propagated antidiagonal LSM noise represented as bit flips.
            pending_diagonal: Per-qubit diagonal LSM factors waiting to be
                fused into structural gates.
        """
        # Algorithm 2, PropagateX: antidiagonal LSM noise is tracked as an
        # X-mask. Every subsequent structural gate is conjugated by the mask;
        # this pushes the X errors forward without inserting new TN tensors.
        update_matrix = conjugate_by_x_mask(gate.matrix, gate.qubits, x_mask)

        # One-qubit diagonal noise accumulated since the previous structural
        # gate is fused into this gate's input legs. This preserves the tensor
        # network topology: only tensor values change.
        fused_matrix = fuse_pending_diagonal(update_matrix, gate.qubits, pending_diagonal)
        transformed = Gate(matrix=fused_matrix, qubits=gate.qubits, name=gate.name)
        materialized.append(transformed)
        self._update_state(
            prepared,
            materialized,
            Gate(matrix=update_matrix, qubits=gate.qubits, name=gate.name),
            state,
            pending_diagonal,
        )

    def _append_channel(
        self,
        channel: Channel,
        state: np.ndarray,
        x_mask: np.ndarray,
        pending_diagonal: list[np.ndarray],
    ) -> None:
        """Sample and apply one noise channel in the scalar path.

        Args:
            channel: Noise channel whose Kraus branch is sampled from the
                current physical classical state.
            state: Current classical PW bitstring before propagated X noise.
            x_mask: Propagated antidiagonal LSM noise represented as bit flips.
            pending_diagonal: Per-qubit diagonal LSM factors waiting to be
                fused into structural gates.

        Raises:
            ValueError: If all Kraus branch weights vanish for the current
                local classical state.
            NotImplementedError: If a selected local factor is not supported by
                the LSM propagation path.
        """
        actual_state = np.bitwise_xor(state, x_mask)
        local_state = local_index(actual_state, channel.qubits)
        weights = channel_column_weights(channel, local_state)
        total = float(np.sum(weights))
        if total <= 0.0:
            raise ValueError(f"all Kraus branch weights are zero for channel {channel.name!r}")
        kraus_index = int(self.rng.choice(len(channel.kraus), p=weights / total))

        # Eq. (15) and Algorithm 2: for LSM noise, after sampling a Kraus
        # branch from the current classical state, each local factor is either
        # diagonal or antidiagonal. Diagonal factors are fused; antidiagonal
        # factors become a diagonal factor plus an X-mask toggle.
        for qubit, factor in zip(
            channel.qubits,
            kraus_factors(channel, kraus_index),
            strict=True,
        ):
            self._append_lsm_factor(factor, qubit, x_mask, pending_diagonal, channel.name)

    def _append_lsm_factor(
        self,
        factor: np.ndarray,
        qubit: int,
        x_mask: np.ndarray,
        pending_diagonal: list[np.ndarray] | np.ndarray,
        channel_name: str,
    ) -> None:
        """Propagate one selected one-qubit LSM factor for one trajectory.

        Args:
            factor: One-qubit local Kraus factor selected for the current
                trajectory.
            qubit: Global qubit index touched by ``factor``.
            x_mask: Propagated antidiagonal noise mask for the current
                trajectory.
            pending_diagonal: Per-qubit diagonal factors waiting for fusion.
            channel_name: Channel name used only for diagnostic errors.

        Raises:
            NotImplementedError: If ``factor`` is neither diagonal nor
                antidiagonal after conjugation by the current X mask.

        Implementation details:
            ``factor`` is first conjugated by the trajectory's current X mask
            on this qubit. If the result is diagonal, it can be fused later. If
            it is antidiagonal, we write it as ``X`` times a diagonal matrix,
            toggle ``x_mask``, and keep only the diagonal part for future
            fusion.
        """
        matrix = conjugate_by_x_mask(factor, (qubit,), x_mask)
        if is_diagonal(matrix):
            pending_diagonal[qubit] *= np.diag(matrix)
            return

        if is_antidiagonal_single_qubit(matrix):
            diagonal = X @ matrix
            x_mask[qubit] ^= 1
            pending_diagonal[qubit] *= np.diag(diagonal)
            return

        raise NotImplementedError(
            f"channel {channel_name!r} selected a non-LSM factor; adding such "
            "noise would change the tensor-network topology"
        )

    def _append_gate_batch(
        self,
        materialized_tensors: list[np.ndarray],
        gate: Gate,
        state: np.ndarray,
        x_mask: np.ndarray,
        pending_diagonal: np.ndarray,
        memory_limit_bytes: int,
    ) -> None:
        """Append one structural gate to every trajectory and update PW states.

        Args:
            materialized_tensors: Batched tensor values for the structural
                prefix already visited. Appending to this list advances the
                structural prefix length by one.
            gate: Next original circuit gate.
            state: Per-trajectory PW classical bitstrings before applying
                ``x_mask``.
            x_mask: Per-trajectory propagated antidiagonal LSM noise.
            pending_diagonal: Per-trajectory one-qubit diagonal factors waiting
                to be fused into this or a later structural gate.
            memory_limit_bytes: Upper bound used by the amplitude oracle to
                split requested amplitudes into microbatches.

        Implementation details:
            ``gate_index`` is derived from the number of materialized
            structural gates, not from the position in ``circuit.operations``,
            because noise channels do not appear in the prepared topology.
            Different trajectories can have different propagated X masks, so
            this method first constructs one effective gate matrix per
            trajectory and then fuses pending diagonal factors into tensor
            values without changing the tensor-network graph.
        """
        # The structural gate index is the prefix length before appending.
        # Channels are absent from ``operation_topology``, so this count is over
        # gate tensors only.
        gate_index = len(materialized_tensors)
        topology = self.prepared.operation_topology[gate_index]

        # Apply PropagateX trajectory-by-trajectory: a different trajectory can
        # have a different accumulated X mask, so the effective matrix can
        # differ by trajectory.
        update_matrices = np.stack(
            [
                conjugate_by_x_mask(gate.matrix, gate.qubits, sample_x_mask)
                for sample_x_mask in x_mask
            ],
            axis=0,
        )

        # Fuse pending diagonal noise into this gate's input legs. This mutates
        # ``pending_diagonal`` for the gate qubits back to identity and changes
        # only tensor values, not graph shape.
        fused_matrices = np.stack(
            [
                fuse_pending_diagonal(
                    update_matrices[sample_index],
                    gate.qubits,
                    pending_diagonal[sample_index],
                )
                for sample_index in range(state.shape[0])
            ],
            axis=0,
        )

        # Convert matrices to the tensor representation expected by the
        # prepared topology. Diagonal gates are represented as m-leg tensors;
        # non-diagonal gates have output legs followed by input legs.
        if topology.diagonal:
            materialized_tensors.append(
                np.stack(
                    [
                        diagonal_gate_tensor(matrix, len(gate.qubits))
                        for matrix in fused_matrices
                    ],
                    axis=0,
                )
            )
        else:
            materialized_tensors.append(
                np.stack(
                    [
                        gate_tensor(matrix, len(gate.qubits))
                        for matrix in fused_matrices
                    ],
                    axis=0,
                )
            )

        # Update the PW classical state. For diagonal/monomial gates this is
        # deterministic. For genuinely branching gates this calls the batched
        # tensor-network amplitude oracle for all trajectory candidates at once.
        self._update_state_batch(
            materialized_tensors,
            update_matrices,
            gate.qubits,
            state,
            pending_diagonal,
            memory_limit_bytes,
        )

    def _append_channel_batch(
        self,
        channel: Channel,
        state: np.ndarray,
        x_mask: np.ndarray,
        pending_diagonal: np.ndarray,
    ) -> None:
        """Sample and apply one noise channel for every trajectory.

        Args:
            channel: Noise channel whose Kraus branch is sampled independently
                for each trajectory.
            state: Per-trajectory PW classical bitstrings before applying
                ``x_mask``.
            x_mask: Per-trajectory propagated antidiagonal LSM noise.
            pending_diagonal: Per-trajectory one-qubit diagonal factors waiting
                to be fused into structural gates.

        Raises:
            ValueError: If any trajectory has zero total Kraus branch weight.
            NotImplementedError: If a selected local factor is not supported by
                the LSM propagation path.

        Implementation details:
            Kraus branch sampling is vectorized over trajectories with an
            inverse-CDF draw. Applying selected local factors is still explicit
            because branch-dependent diagonal/antidiagonal classification is a
            separate implementation concern from the algorithm described in the
            paper.

        In the paper's noisy algorithm, a Kraus branch can be sampled from the
        current classical state for LSM channels without contracting the tensor
        network. For supported channels, every selected local factor is either
        diagonal or antidiagonal. Diagonal factors update ``pending_diagonal``;
        antidiagonal factors update ``x_mask`` plus a diagonal factor.
        """
        # Noise branch probabilities are conditioned on the physical classical
        # state, i.e. the PW state after already-propagated X-errors.
        actual_state = np.bitwise_xor(state, x_mask)

        # Convert each trajectory's channel qubits into a little-endian local
        # column index. This lets us table-lookup Kraus branch weights for all
        # trajectories.
        local_states = np.zeros((state.shape[0],), dtype=np.int64)
        for local_pos, qubit in enumerate(channel.qubits):
            local_states |= actual_state[:, qubit].astype(np.int64) << local_pos

        # Precompute weights for each possible local basis state. The table is
        # small because channels are local (one- or two-qubit in our noise model).
        weight_table = np.stack(
            [
                channel_column_weights(channel, local_state)
                for local_state in range(1 << len(channel.qubits))
            ],
            axis=0,
        )
        weights = weight_table[local_states]
        totals = np.sum(weights, axis=1)
        if np.any(totals <= 0.0):
            raise ValueError(f"some Kraus branch weights are zero for channel {channel.name!r}")

        # Draw one Kraus branch per trajectory using inverse-CDF sampling. This
        # part is vectorized over trajectories; factor application below is
        # still explicit because each branch can have different
        # diagonal/antidiagonal factors. Rounding can leave the last cumulative
        # value slightly below 1, so the index is clipped to the last branch.
        cumulative = np.cumsum(weights / totals[:, None], axis=1)
        kraus_indices = np.minimum(
            np.sum(self.rng.random(state.shape[0])[:, None] > cumulative, axis=1),
            len(channel.kraus) - 1,
        )

        # Apply the selected local factors. This is the place to vectorize next:
        # group trajectories by (kraus_index, x_mask[:, qubit]) and apply
        # masks/gathers.
        for sample_index in range(state.shape[0]):
            for qubit, factor in zip(
                channel.qubits,
                kraus_factors(channel, int(kraus_indices[sample_index])),
                strict=True,
            ):
                self._append_lsm_factor(
                    factor,
                    qubit,
                    x_mask[sample_index],
                    pending_diagonal[sample_index],
                    channel.name,
                )

    def _update_state_batch(
        self,
        materialized_tensors: Sequence[np.ndarray],
        update_matrices: np.ndarray,
        qubits: tuple[int, ...],
        state: np.ndarray,
        pending_diagonal: np.ndarray,
        memory_limit_bytes: int,
    ) -> None:
        """Apply the PW Markov update for one just-appended structural gate.

        Args:
            materialized_tensors: Batched tensor values for the structural
                prefix including the gate being updated.
            update_matrices: Per-trajectory effective gate matrices after X-mask
                propagation but before pending diagonal fusion. These matrices
                define the local connected blocks used by the Markov update.
            qubits: Global qubits touched by the structural gate.
            state: Per-trajectory classical PW bitstrings updated in place.
            pending_diagonal: Per-trajectory diagonal factors that may
                contribute to final output projections in amplitude queries.
            memory_limit_bytes: Approximate memory budget for microbatching the
                batched amplitude oracle.

        Implementation details:
            ``candidates`` stores requested global output bitstrings for all
            non-deterministic trajectories. ``candidate_sample_indices[row]``
            maps each candidate row to the trajectory whose tensor values and
            pending diagonals must be used. ``segments`` records per-trajectory
            slices in ``candidates`` so the returned probabilities can be
            normalized separately for each Markov transition. This batching
            layout is not part of the paper; it is the reference
            implementation's way to amortize tensor contractions.

        For every trajectory, the current local basis state belongs to a
        connected block of the gate matrix. The next state is sampled from that
        block using probabilities proportional to prefix amplitudes squared.
        This method collects all non-deterministic trajectory candidates and
        sends them to the batched amplitude oracle in one call.
        """
        candidates: list[tuple[int, ...]] = []
        candidate_sample_indices: list[int] = []
        segments: list[tuple[int, int, list[int]]] = []

        for sample_index, matrix in enumerate(update_matrices):
            # Diagonal gates do not move the classical PW bitstring.
            if is_diagonal(matrix):
                continue

            # Monomial gates deterministically permute basis states, so no
            # amplitude query is needed.
            permutation = monomial_permutation(matrix)
            if permutation is not None:
                local_before = local_index(state[sample_index], qubits)
                local_after = permutation[local_before]
                state[sample_index] = set_local_bits(
                    state[sample_index],
                    qubits,
                    local_after,
                )
                continue

            # General gate: restrict to the connected block containing the
            # current local state. This is the BlockDecompose step from the PW
            # Markov update and keeps the number of candidates small.
            local_before = local_index(state[sample_index], qubits)
            block = connected_block(matrix, local_before)
            if len(block) == 1:
                # Degenerate block: still deterministic.
                state[sample_index] = set_local_bits(
                    state[sample_index],
                    qubits,
                    block[0],
                )
                continue

            # Append every possible global candidate bitstring for this
            # trajectory. ``candidate_sample_indices`` maps each candidate row
            # back to the trajectory whose noisy tensors/pending diagonals must
            # be used by the amplitude oracle.
            start = len(candidates)
            for local_state in block:
                candidates.append(
                    tuple(
                        int(bit)
                        for bit in set_local_bits(
                            state[sample_index],
                            qubits,
                            local_state,
                        )
                    )
                )
                candidate_sample_indices.append(sample_index)

            # ``segments`` records which slice of ``candidates`` belongs to
            # this trajectory so probabilities can be normalized per trajectory
            # after the batched amplitude call.
            segments.append((sample_index, start, block))

        if not candidates:
            return

        # Compute all requested prefix amplitudes at once. Each row in
        # ``candidates`` is a requested output bitstring for the current prefix;
        # ``candidate_sample_indices`` selects which trajectory supplies tensor
        # values and pending diagonal factors.
        amplitudes = self.prepared.batched_amplitudes(
            materialized_tensors,
            len(materialized_tensors),
            np.asarray(candidates, dtype=np.uint8),
            np.asarray(candidate_sample_indices, dtype=np.int64),
            pending_diagonal,
            memory_limit_bytes=memory_limit_bytes,
        )
        probabilities = np.abs(amplitudes) ** 2

        # Finish the Markov update independently per trajectory by normalizing
        # only the probabilities for that trajectory's connected block.
        for sample_index, start, block in segments:
            stop = start + len(block)
            sample_probabilities = probabilities[start:stop]
            total = float(np.sum(sample_probabilities))
            # Do not compare this normalizer with any absolute tolerance. These
            # are absolute prefix probabilities for full-system bitstrings, so
            # the scale is typically O(2^-n). For a 100-qubit QAOA prefix a
            # valid two-outcome block can have total probability around 1e-30;
            # an absolute tolerance here would incorrectly freeze the PW
            # trajectory and make the circuit look almost uniform.
            if not np.isfinite(total) or total <= 0.0:
                continue
            choice = int(self.rng.choice(len(block), p=sample_probabilities / total))
            state[sample_index] = np.array(candidates[start + choice], dtype=np.uint8)

    def _update_state(
        self,
        prepared: PreparedTensorNetwork,
        materialized: Sequence[Gate],
        gate: Gate,
        state: np.ndarray,
        pending_diagonal: list[np.ndarray],
    ) -> None:
        """Apply the PW Markov update in the scalar path.

        Args:
            prepared: Prepared tensor-network oracle with reusable topology and
                contraction schedules.
            materialized: Scalar structural prefix including the just-appended
                gate.
            gate: Effective structural gate after X-mask propagation.
            state: Current classical PW bitstring updated in place.
            pending_diagonal: Per-qubit diagonal factors that may contribute to
                final output projections in amplitude queries.
        """
        if is_diagonal(gate.matrix):
            return

        permutation = monomial_permutation(gate.matrix)
        if permutation is not None:
            local_before = local_index(state, gate.qubits)
            local_after = permutation[local_before]
            state[:] = set_local_bits(state, gate.qubits, local_after)
            return

        local_before = local_index(state, gate.qubits)
        block = connected_block(gate.matrix, local_before)
        if len(block) == 1:
            state[:] = set_local_bits(state, gate.qubits, block[0])
            return

        candidates = [
            tuple(int(bit) for bit in set_local_bits(state, gate.qubits, local_state))
            for local_state in block
        ]
        amplitudes = prepared.amplitudes(
            materialized,
            len(materialized),
            candidates,
            final_diagonal=pending_diagonal,
        )
        probabilities = np.abs(amplitudes) ** 2
        total = float(np.sum(probabilities))
        # Same reasoning as in the batched path: this is a full-bitstring
        # prefix-probability normalizer, not a matrix element to classify by an
        # absolute numerical tolerance.
        if not np.isfinite(total) or total <= 0.0:
            return
        choice = int(self.rng.choice(len(candidates), p=probabilities / total))
        state[:] = np.array(candidates[choice], dtype=np.uint8)


def empirical_probabilities(samples: np.ndarray) -> dict[tuple[int, ...], float]:
    """Estimate bitstring probabilities from sampled bitstrings.

    Args:
        samples: Array of sampled bitstrings with shape ``(shots, num_qubits)``.

    Returns:
        Mapping from bitstring tuples to empirical probabilities.
    """
    counts = Counter(tuple(int(bit) for bit in sample) for sample in samples)
    total = float(len(samples))
    return {bitstring: count / total for bitstring, count in counts.items()}


T = TypeVar("T")


def progress_iter(
    iterable: Iterable[T],
    enabled: bool,
    desc: str,
    total: int,
) -> Iterable[T]:
    """Wrap an iterable with a tqdm progress bar when requested.

    Args:
        iterable: Source iterable to traverse.
        enabled: Whether progress reporting is enabled.
        desc: Progress-bar description.
        total: Total number of expected items.

    Returns:
        ``iterable`` unchanged when progress is disabled, otherwise a ``tqdm``
        wrapper over the same iterable.
    """
    if not enabled:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit="op")


def amplitude_prefix_lengths(circuit: Circuit) -> tuple[int, ...]:
    """Find structural prefixes that can require amplitude queries.

    Args:
        circuit: Circuit whose structural gates are inspected. Noise channels
            are skipped because they are handled by the noisy PW update.

    Returns:
        Tuple of one-based structural-gate prefix lengths. A prefix is included
        only for gates that can create a non-deterministic PW transition.

    Implementation details:
        This is a scheduling optimization: the prepared tensor-network object
        only needs prefix schedules at gates where the Markov update may query
        amplitudes. Diagonal and monomial gates are deterministic in the PW
        update and therefore do not need amplitude prefixes.
    """
    prefixes: list[int] = []
    gate_index = 0
    for operation in circuit.operations:
        if not isinstance(operation, Gate):
            continue
        gate_index += 1
        if is_diagonal(operation.matrix):
            continue
        if monomial_permutation(operation.matrix) is not None:
            continue
        prefixes.append(gate_index)
    return tuple(prefixes)


def kraus_factors(channel: Channel, kraus_index: int) -> tuple[np.ndarray, ...]:
    """Return local factors for a sampled Kraus branch.

    Args:
        channel: Noise channel containing full Kraus operators and, for
            multi-qubit LSM channels, an explicit local factorization.
        kraus_index: Index of the selected Kraus branch.

    Returns:
        Tuple of one-qubit local factors, ordered like ``channel.qubits``.

    Raises:
        NotImplementedError: If the channel is multi-qubit and does not provide
            a local Kraus factorization compatible with the LSM path.
    """
    if channel.kraus_factors is not None:
        return channel.kraus_factors[kraus_index]
    if len(channel.qubits) == 1:
        return (channel.kraus[kraus_index],)
    raise NotImplementedError(
        f"channel {channel.name!r} has no local Kraus factorization; "
        "reference PW noise path supports factorized LSM channels only"
    )


def fuse_pending_diagonal(
    matrix: np.ndarray,
    qubits: tuple[int, ...],
    pending_diagonal: list[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """Fuse pending diagonal factors into one trajectory's gate matrix.

    Args:
        matrix: Effective structural gate matrix after X-mask propagation.
        qubits: Global qubits touched by ``matrix``.
        pending_diagonal: Per-qubit diagonal factors waiting for fusion. Entries
            for ``qubits`` are reset to identity in place.

    Returns:
        Gate matrix with pending input-side diagonal factors multiplied in.

    Implementation details:
        Fusing changes only tensor values for the current structural gate. It
        deliberately avoids adding extra tensors or edges to the tensor network,
        which is the key noisy-LSM schedule reuse property used by the paper.
    """
    factors = tuple(np.diag(pending_diagonal[qubit]) for qubit in qubits)
    diagonal = tensor_product_local(factors)
    for qubit in qubits:
        pending_diagonal[qubit] = np.ones(2, dtype=np.complex128)
    return matrix @ diagonal
