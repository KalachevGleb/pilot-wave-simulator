"""Tensor-network amplitude oracle with precomputed contraction schedules.

The pilot-wave sampler asks one question of the circuit: "what is the
amplitude of bitstring ``x`` after the first ``k`` structural gates?". This
module answers it by contracting the tensor network of the circuit prefix.

The expensive part — finding a good contraction order — is done once, in
``PreparedTensorNetwork``: cotengra optimizes a schedule for the full
structural circuit, and the schedule of every needed prefix is induced from
that single SSA tree. At sampling time only tensor values change (noise
fusion, X-mask conjugation, output projections); the network graph and the
schedules are reused for every amplitude query.

Hyperedges: a diagonal gate attaches to the existing wire hyperedge of its
qubits instead of cutting it, so one hyperedge label can be shared by more
than two tensors. The pair-contraction helpers below sum over an index only
when exactly two active tensors carry it.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from collections.abc import Sequence
from typing import Literal

import cotengra as ctg
import numpy as np

from .bitops import normalize_bitstrings
from .circuit import Channel, Circuit, Gate
from .matrix import is_diagonal


ScheduleMethod = Literal["auto", "cotengra", "greedy"]
CotengraOptimizer = Literal["random-greedy", "hyper"]
ContractionBackend = Literal["numpy", "torch"]


@dataclass(frozen=True)
class OperationTopology:
    """Wire indices of one structural gate in the tensor network.

    Attributes:
        input_indices: Hyperedge labels of the gate's input legs, one per gate
            qubit (in gate-qubit order).
        output_indices: Hyperedge labels of the output legs; empty for
            diagonal gates, which are attached to their input hyperedges and
            do not advance the wire frontier.
        diagonal: Whether the gate is represented as a diagonal (m-leg)
            tensor.
    """

    input_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    diagonal: bool


@dataclass(frozen=True)
class TensorSpec:
    """Shape and hyperedge labels of one tensor leaf, used for scheduling.

    Attributes:
        shape: Tensor shape; always ``(2,) * len(indices)``.
        indices: Hyperedge labels, one per tensor leg.
    """

    shape: tuple[int, ...]
    indices: tuple[int, ...]


class PreparedTensorNetwork:
    """Exact amplitude oracle backed by a precomputed contraction schedule.

    This class precomputes the wire topology for the supplied circuit and
    pairwise contraction plans for requested prefixes. It deliberately does not
    use a state vector.

    Article connection: the expensive scheduling step is performed for the
    structural tensor network of the original circuit. Prefix schedules are
    induced from that full SSA tree by deleting inactive leaves; no prefix calls
    the optimizer again. Output bitstring projectors are then fused directly
    into frontier hyperedges, so they also do not participate in path search.
    """

    def __init__(
        self,
        circuit: Circuit,
        prefix_lengths: Sequence[int] | None = None,
        schedule: ScheduleMethod = "auto",
        cotengra_max_repeats: int = 16,
        cotengra_optimizer: CotengraOptimizer = "random-greedy",
        contraction_backend: ContractionBackend = "torch",
    ):
        self.num_qubits = circuit.num_qubits
        self.contraction_backend = resolve_contraction_backend(contraction_backend)
        # Article connection: contraction schedules are built for the tensor
        # network of the original circuit. Noise channels are sampled and fused
        # by the sampler, so they are intentionally absent from this topology.
        self.operation_qubits = tuple(
            operation.qubits for operation in circuit.operations if isinstance(operation, Gate)
        )
        self.operation_is_diagonal = tuple(
            is_diagonal(operation.matrix) for operation in circuit.operations if isinstance(operation, Gate)
        )
        self.operation_topology: list[OperationTopology] = []
        self.frontier_indices: list[tuple[int, ...]] = []
        self.initial_indices = tuple(range(circuit.num_qubits))

        frontier = list(self.initial_indices)
        self.frontier_indices.append(tuple(frontier))
        next_index = circuit.num_qubits

        for qubits, diagonal in zip(self.operation_qubits, self.operation_is_diagonal, strict=True):
            input_indices = tuple(frontier[qubit] for qubit in qubits)
            if diagonal:
                # Diagonal gates are represented as m-leg tensors on the
                # existing frontier legs, as described in the noise appendix.
                # They do not create output legs and therefore do not alter the
                # wire frontier or the graph shape.
                output_indices = ()
            else:
                output_indices = tuple(range(next_index, next_index + len(qubits)))
                next_index += len(qubits)
                for qubit, output_index in zip(qubits, output_indices, strict=True):
                    frontier[qubit] = output_index
            self.operation_topology.append(
                OperationTopology(
                    input_indices=input_indices,
                    output_indices=output_indices,
                    diagonal=diagonal,
                )
            )
            self.frontier_indices.append(tuple(frontier))
        self.active_operation_indices_by_prefix = self._build_active_operation_indices_by_prefix()
        if prefix_lengths is None:
            prefix_lengths = range(len(self.frontier_indices))
        self.leaf_specs = self._leaf_specs()
        self.full_ssa_path = self._compile_full_ssa_path(
            schedule,
            cotengra_max_repeats,
            cotengra_optimizer,
        )
        self.contraction_plans = {
            int(prefix_length): self._induce_prefix_plan(int(prefix_length))
            for prefix_length in sorted(set(prefix_lengths))
        }

    def amplitudes(
        self,
        operations: Sequence[Gate],
        prefix_length: int,
        bitstrings: Sequence[Sequence[int]],
        final_diagonal: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute exact output amplitudes of a structural-circuit prefix.

        This is the scalar (non-batched) oracle: it contracts the network once
        per requested bitstring using the prepared prefix schedule.

        Args:
            operations: Materialized structural gates of the prefix, in order.
                Their matrices may differ from the original circuit (noise
                fusion, X-mask conjugation), but their qubits and
                diagonal/non-diagonal structure must match the prepared
                topology.
            prefix_length: Number of structural gates in the prefix; must
                equal ``len(operations)`` and be one of the prepared prefixes.
            bitstrings: Output bitstrings to evaluate, each of length
                ``num_qubits``.
            final_diagonal: Optional per-qubit length-2 weight vectors fused
                into the output projection (pending diagonal LSM noise);
                defaults to all-ones.

        Returns:
            ``complex128`` array with one amplitude
            ``<bitstring|prefix|0...0>`` per requested bitstring.

        Example:
            >>> from pilot_wave import Circuit
            >>> from pilot_wave.gates import H
            >>> circuit = Circuit(1).gate(H, [0])
            >>> prepared = PreparedTensorNetwork(circuit)
            >>> amplitudes = prepared.amplitudes(circuit.operations, 1, [(0,), (1,)])
            >>> np.round(np.abs(amplitudes) ** 2, 6).tolist()
            [0.5, 0.5]
        """
        if prefix_length != len(operations):
            raise ValueError(
                f"prefix_length={prefix_length} must match number of materialized operations "
                f"{len(operations)}"
            )
        if prefix_length > len(self.operation_topology):
            raise ValueError("prefix length exceeds prepared circuit topology")

        if final_diagonal is None:
            final_diagonal = tuple(np.ones(2, dtype=np.complex128) for _ in range(self.num_qubits))
        if len(final_diagonal) != self.num_qubits:
            raise ValueError("final_diagonal must contain one length-2 vector per qubit")

        normalized_bitstrings = normalize_bitstrings(bitstrings, self.num_qubits)
        return np.array(
            [
                self._amplitude_one(operations, prefix_length, bitstring, final_diagonal)
                for bitstring in normalized_bitstrings
            ],
            dtype=np.complex128,
        )

    def batched_amplitudes(
        self,
        tensors: Sequence[np.ndarray],
        prefix_length: int,
        bitstrings: np.ndarray,
        sample_indices: np.ndarray,
        final_diagonal: np.ndarray,
        memory_limit_bytes: int = 4 * 1024**3,
    ) -> np.ndarray:
        """Evaluate many amplitudes with one batched contraction interface.

        Args:
            tensors: Structural-gate tensors for the current prefix. Each
                tensor has a leading sample axis because noise/X propagation can
                make tensor values different for different PW trajectories.
            prefix_length: Number of structural gates already materialized.
                This selects the induced contraction plan prepared in
                ``__init__``.
            bitstrings: Requested output bitstrings for the prefix. Rows are
                amplitude requests, not final output samples.
            sample_indices: For every request row, the index of the trajectory
                whose tensor values and pending diagonal weights should be used.
            final_diagonal: Per-trajectory pending one-qubit diagonal LSM
                factors that have not yet been fused into a later structural
                gate.
            memory_limit_bytes: Approximate memory budget used to split
                amplitude requests into microbatches.

        Returns:
            Complex amplitudes, one per row of ``bitstrings``.

        Implementation details:
            The contraction schedule is still the induced prefix schedule
            prepared in ``__init__``. Runtime only changes tensor values and
            slices the request axis into microbatches; it never calls cotengra
            again and never changes the tensor-network graph.
        """
        if prefix_length != len(tensors):
            raise ValueError("prefix_length must match the number of materialized tensors")
        if prefix_length not in self.contraction_plans:
            raise ValueError(f"prefix {prefix_length} was not prepared in the constructor")

        bitstrings = np.asarray(bitstrings, dtype=np.uint8)
        sample_indices = np.asarray(sample_indices, dtype=np.int64)
        final_diagonal = np.asarray(final_diagonal, dtype=np.complex128)
        if bitstrings.ndim != 2 or bitstrings.shape[1] != self.num_qubits:
            raise ValueError("bitstrings must have shape (requests, num_qubits)")
        if sample_indices.shape != (bitstrings.shape[0],):
            raise ValueError("sample_indices must have one entry per requested bitstring")
        if final_diagonal.ndim != 3 or final_diagonal.shape[1:] != (self.num_qubits, 2):
            raise ValueError("final_diagonal must have shape (samples, num_qubits, 2)")

        request_count = bitstrings.shape[0]
        if request_count == 0:
            return np.empty((0,), dtype=np.complex128)

        # Estimate memory per request row from the prepared contraction plan.
        # The factor 4 is deliberately conservative: pair contraction needs
        # left/right/output temporaries plus backend overhead.
        max_elements = max(1, self.estimate_max_intermediate_elements(prefix_length))
        bytes_per_request = max_elements * np.dtype(np.complex128).itemsize * 4
        microbatch = max(1, min(request_count, int(memory_limit_bytes) // bytes_per_request))

        out = np.empty((request_count,), dtype=np.complex128)
        for start in range(0, request_count, microbatch):
            stop = min(request_count, start + microbatch)

            # Build leaves for only this request microbatch. This is where
            # output projectors and pending diagonal factors are fused into
            # existing hyperedges, rather than adding new scheduled tensors.
            items = self._materialize_batched_leaf_items(
                tensors,
                prefix_length,
                bitstrings[start:stop],
                sample_indices[start:stop],
                final_diagonal,
            )

            # Execute the already-induced SSA plan. No cotengra optimizer is
            # called here; runtime only changes tensor values and slices.
            result = execute_batched_ssa_plan(
                items,
                self.contraction_plans[prefix_length],
                backend=self.contraction_backend,
            )
            out[start:stop] = np.asarray(result, dtype=np.complex128).reshape((stop - start,))
        return out

    def _amplitude_one(
        self,
        operations: Sequence[Gate],
        prefix_length: int,
        bitstring: tuple[int, ...],
        final_diagonal: Sequence[np.ndarray],
    ) -> complex:
        """Contract one scalar-path amplitude for one output bitstring."""
        if prefix_length not in self.contraction_plans:
            raise ValueError(f"prefix {prefix_length} was not prepared in the constructor")
        items = self._materialize_leaf_items(
            operations,
            prefix_length,
            bitstring,
            final_diagonal,
        )
        result = execute_ssa_plan(items, self.contraction_plans[prefix_length])
        return complex(np.asarray(result).reshape(()))

    def _leaf_specs(self) -> list[TensorSpec]:
        """Specs of all leaves: one ``|0>`` per qubit, then one per gate."""
        specs: list[TensorSpec] = []

        for qubit in range(self.num_qubits):
            specs.append(TensorSpec(shape=(2,), indices=(self.initial_indices[qubit],)))

        for operation_index in range(len(self.operation_topology)):
            qubit_count = len(self.operation_qubits[operation_index])
            topology = self.operation_topology[operation_index]
            if topology.diagonal:
                specs.append(
                    TensorSpec(
                        shape=(2,) * qubit_count,
                        indices=topology.input_indices,
                    )
                )
            else:
                specs.append(
                    TensorSpec(
                        shape=(2,) * (2 * qubit_count),
                        indices=topology.output_indices + topology.input_indices,
                    )
                )

        return specs

    def _compile_full_ssa_path(
        self,
        schedule: ScheduleMethod,
        cotengra_max_repeats: int,
        cotengra_optimizer: CotengraOptimizer,
    ) -> tuple[tuple[int, int], ...]:
        """Find one SSA contraction path for the full structural circuit."""
        if len(self.leaf_specs) <= 1:
            return ()

        if schedule == "auto":
            schedule = "cotengra"

        if schedule == "cotengra":
            scheduling_specs = slice_specs_on_frontier(self.leaf_specs, self.frontier_indices[-1])
            inputs = [spec.indices for spec in scheduling_specs]
            output = ()
            size_dict = {
                index: 2
                for spec in scheduling_specs
                for index in spec.indices
            }
            if cotengra_optimizer == "random-greedy":
                # Random-greedy is a cotengra path finder that avoids
                # process-pool use. That matters for this reference
                # implementation: no MPI/GPU or multiprocessing is part of the
                # algorithm, and process pools are restricted in some sandboxes.
                optimizer = ctg.RandomGreedyOptimizer(
                    max_repeats=int(cotengra_max_repeats),
                    parallel=False,
                    seed=0,
                )
            elif cotengra_optimizer == "hyper":
                # HyperOptimizer can use KaHyPar when installed. It often finds
                # better trees, but path search is slower than random-greedy and
                # should be accounted for separately in benchmarks.
                optimizer = ctg.HyperOptimizer(
                    methods=("greedy", "kahypar"),
                    max_repeats=int(cotengra_max_repeats),
                    parallel=False,
                    progbar=False,
                    minimize="combo",
                    on_trial_error="ignore",
                )
            else:
                raise ValueError(f"unknown cotengra optimizer: {cotengra_optimizer!r}")
            tree = optimizer.search(inputs, output, size_dict)
            return tuple(tuple(pair) for pair in tree.get_ssa_path())

        if schedule == "greedy":
            scheduling_specs = slice_specs_on_frontier(self.leaf_specs, self.frontier_indices[-1])
            return compile_greedy_ssa_path(scheduling_specs)

        raise ValueError(f"unknown schedule method: {schedule!r}")

    def _induce_prefix_plan(self, prefix_length: int) -> list[tuple[int, int, int]]:
        """Derive the contraction plan of a prefix from the full SSA tree."""
        # SSA induction from the full tree: inactive future structural gates are
        # deleted, and active representatives are propagated through ancestors
        # until they meet another active representative. This is the concrete
        # implementation of "build one schedule, reuse induced subnet schedules".
        active_leaf_count = self.num_qubits + prefix_length
        active_representative: dict[int, int | None] = {
            leaf_id: leaf_id if leaf_id < active_leaf_count else None
            for leaf_id in range(len(self.leaf_specs))
        }
        induced: list[tuple[int, int, int]] = []
        next_node = len(self.leaf_specs)

        for left, right in self.full_ssa_path:
            left_rep = active_representative[left]
            right_rep = active_representative[right]
            if left_rep is not None and right_rep is not None:
                induced.append((left_rep, right_rep, next_node))
                active_representative[next_node] = next_node
            elif left_rep is not None:
                active_representative[next_node] = left_rep
            elif right_rep is not None:
                active_representative[next_node] = right_rep
            else:
                active_representative[next_node] = None
            next_node += 1

        return induced

    def _build_active_operation_indices_by_prefix(self) -> tuple[frozenset[int], ...]:
        """Precompute hyperedge indices carried by operation leaves per prefix."""
        active_indices: set[int] = set()
        by_prefix: list[frozenset[int]] = [frozenset()]
        for topology in self.operation_topology:
            active_indices.update(topology.input_indices)
            active_indices.update(topology.output_indices)
            by_prefix.append(frozenset(active_indices))
        return tuple(by_prefix)

    def _materialize_leaf_items(
        self,
        operations: Sequence[Gate],
        prefix_length: int,
        bitstring: tuple[int, ...],
        final_diagonal: Sequence[np.ndarray],
    ) -> dict[int, tuple[np.ndarray, tuple[int, ...]]]:
        items: dict[int, tuple[np.ndarray, tuple[int, ...]]] = {}
        already_projected_frontier_indices: set[int] = set()
        active_operation_indices = self.active_operation_indices_by_prefix[prefix_length]

        for qubit in range(self.num_qubits):
            frontier_index = self.frontier_indices[prefix_length][qubit]
            if (
                frontier_index == self.initial_indices[qubit]
                and frontier_index not in active_operation_indices
            ):
                # This qubit has not been touched by the structural prefix.
                # Projecting the initial |0> leaf onto the requested output bit
                # is therefore a scalar: final_diagonal[0] for bit 0 and zero
                # for bit 1. Materializing a length-2 tensor and slicing it
                # would create many useless scalar leaves in early QAOA prefixes.
                # If an active diagonal gate also carries this initial hyperedge,
                # the shortcut is invalid: the projector must slice every leaf on
                # that hyperedge together.
                bit = int(bitstring[qubit])
                branch_weight = complex(np.asarray(final_diagonal[qubit], dtype=np.complex128)[bit])
                scalar = branch_weight if bit == 0 else 0.0
                items[qubit] = (np.asarray(scalar, dtype=np.complex128), ())
                already_projected_frontier_indices.add(frontier_index)
            else:
                items[qubit] = (
                    np.array([1.0, 0.0], dtype=np.complex128),
                    (self.initial_indices[qubit],),
                )

        for operation_index, operation in enumerate(operations):
            topology = self.operation_topology[operation_index]
            leaf_id = self.num_qubits + operation_index
            if topology.diagonal:
                tensor = diagonal_gate_tensor(operation.matrix, len(operation.qubits))
                indices = topology.input_indices
            else:
                tensor = gate_tensor(operation.matrix, len(operation.qubits))
                indices = topology.output_indices + topology.input_indices
            items[leaf_id] = (tensor, indices)

        # The output projector for a requested basis state is a product of
        # one-leg tensors. Following the plan discussed in the paper, we do not
        # add those tensors to the scheduled network. Instead, every frontier
        # hyperedge is sliced to the requested bit value. Pending diagonal LSM
        # noise is a scalar on the selected branch and is multiplied once.
        for qubit, frontier_index in enumerate(self.frontier_indices[prefix_length]):
            if frontier_index in already_projected_frontier_indices:
                continue
            bit = int(bitstring[qubit])
            branch_weight = complex(np.asarray(final_diagonal[qubit], dtype=np.complex128)[bit])
            fuse_projector_into_hyperedge(items, frontier_index, bit, branch_weight)

        return items

    def _materialize_batched_leaf_items(
        self,
        tensors: Sequence[np.ndarray],
        prefix_length: int,
        bitstrings: np.ndarray,
        sample_indices: np.ndarray,
        final_diagonal: np.ndarray,
    ) -> dict[int, tuple[np.ndarray, tuple[int, ...]]]:
        """Create batched tensor leaves for one amplitude-request microbatch.

        Args:
            tensors: Structural-gate tensors with a leading sample axis.
            prefix_length: Structural prefix length used to choose frontier
                indices.
            bitstrings: Requested output bitstrings for this microbatch.
            sample_indices: For each request row, the trajectory index whose
                structural tensors and pending diagonal factors are gathered.
            final_diagonal: Per-trajectory pending diagonal factors.

        Returns:
            Executor input mapping ``leaf_id`` to
            ``(tensor, tensor_index_labels)``. Every tensor has a leading
            batch/request axis that is not part of the tensor-network index
            labels.

        Implementation details:
            Candidate rows from the same PW trajectory can request different
            output bitstrings during one Markov update. ``sample_indices`` is
            what keeps those candidate rows tied to the correct noisy tensor
            values while still contracting all requests as one batch.
        """
        batch = bitstrings.shape[0]
        items: dict[int, tuple[np.ndarray, tuple[int, ...]]] = {}
        already_projected_frontier_indices: set[int] = set()
        active_operation_indices = self.active_operation_indices_by_prefix[prefix_length]

        # Initial |0> tensors are identical for all requests. Reusing the same
        # array object for non-projected qubits is safe because the executor
        # treats leaves as immutable and replaces dictionary entries after
        # contractions/slices.
        initial = np.zeros((batch, 2), dtype=np.complex128)
        initial[:, 0] = 1.0
        for qubit in range(self.num_qubits):
            frontier_index = self.frontier_indices[prefix_length][qubit]
            if (
                frontier_index == self.initial_indices[qubit]
                and frontier_index not in active_operation_indices
            ):
                # If the frontier is still the initial wire, the output
                # projector can be applied immediately. For bit 0 the initial
                # |0> leaf contributes only the pending diagonal branch weight;
                # for bit 1 it contributes zero. This avoids allocating and
                # slicing one (batch, 2) tensor per untouched qubit. The
                # shortcut is skipped when active diagonal gate leaves still use
                # this hyperedge, because the projector must slice them too.
                bits = bitstrings[:, qubit]
                branch_weights = final_diagonal[sample_indices, qubit, bits]
                projected = np.where(bits == 0, branch_weights, 0.0).astype(np.complex128, copy=False)
                items[qubit] = (projected, ())
                already_projected_frontier_indices.add(frontier_index)
            else:
                items[qubit] = (initial, (self.initial_indices[qubit],))

        # Gather trajectory-specific structural gate tensors for every request
        # row. If two candidate bitstrings belong to the same PW trajectory,
        # both rows use the same trajectory tensor values.
        for operation_index, tensor in enumerate(tensors):
            topology = self.operation_topology[operation_index]
            leaf_id = self.num_qubits + operation_index
            gathered = np.asarray(tensor, dtype=np.complex128)[sample_indices]
            indices = (
                topology.input_indices
                if topology.diagonal
                else topology.output_indices + topology.input_indices
            )
            items[leaf_id] = (gathered, indices)

        # Fuse the requested output bitstring and final pending diagonal LSM
        # factors into the frontier legs. This implements measurement of the
        # prefix state without changing the scheduled graph.
        for qubit, frontier_index in enumerate(self.frontier_indices[prefix_length]):
            if frontier_index in already_projected_frontier_indices:
                continue
            bits = bitstrings[:, qubit]
            weights = final_diagonal[sample_indices, qubit, bits]
            fuse_projector_into_batched_hyperedge(items, frontier_index, bits, weights)

        return items

    def estimate_max_intermediate_elements(self, prefix_length: int) -> int:
        """Largest intermediate tensor size (in elements) of a prefix plan.

        Used by ``batched_amplitudes`` to convert a memory budget into a
        microbatch size: peak memory per request row scales with the largest
        intermediate produced while executing the induced prefix schedule.

        Args:
            prefix_length: One of the prefixes prepared in the constructor.

        Returns:
            Maximum element count over all leaves and intermediates (at least
            one).
        """
        active_leaf_count = self.num_qubits + prefix_length
        specs = {
            leaf_id: spec
            for leaf_id, spec in enumerate(slice_specs_on_frontier(self.leaf_specs, self.frontier_indices[prefix_length]))
            if leaf_id < active_leaf_count
        }
        max_elements = max((1 << len(spec.indices) for spec in specs.values()), default=1)
        for left, right, out in self.contraction_plans[prefix_length]:
            counts = _index_counts(tuple(specs.values()))
            merged = _merge_specs(specs.pop(left), specs.pop(right), counts)
            specs[out] = merged
            max_elements = max(max_elements, 1 << len(merged.indices))
        return max_elements


def gate_tensor(matrix: np.ndarray, qubit_count: int) -> np.ndarray:
    """Reshape a gate matrix into a ``2k``-leg tensor.

    Args:
        matrix: ``2**k x 2**k`` matrix in the little-endian local basis.
        qubit_count: Number of gate qubits ``k``.

    Returns:
        Tensor of shape ``(2,) * 2k``; the first ``k`` axes are output bits
        and the last ``k`` axes are input bits, both in gate-qubit order, so
        ``tensor[row_bits + col_bits] == matrix[row, col]``.
    """
    tensor = np.zeros((2,) * (2 * qubit_count), dtype=np.complex128)
    for local_row in range(1 << qubit_count):
        row_bits = tuple((local_row >> local_pos) & 1 for local_pos in range(qubit_count))
        for local_col in range(1 << qubit_count):
            col_bits = tuple((local_col >> local_pos) & 1 for local_pos in range(qubit_count))
            tensor[row_bits + col_bits] = matrix[local_row, local_col]
    return tensor


def diagonal_gate_tensor(matrix: np.ndarray, qubit_count: int) -> np.ndarray:
    """Reshape the diagonal of a gate matrix into a ``k``-leg tensor.

    Diagonal gates are attached to existing wire hyperedges instead of
    creating input/output leg pairs (this is the gate-fusion trick from the
    paper's noise appendix).

    Args:
        matrix: ``2**k x 2**k`` diagonal matrix in the little-endian local
            basis.
        qubit_count: Number of gate qubits ``k``.

    Returns:
        Tensor of shape ``(2,) * k`` with ``tensor[bits] == matrix[i, i]``
        for the basis index ``i`` packing ``bits``.
    """
    tensor = np.zeros((2,) * qubit_count, dtype=np.complex128)
    for local in range(1 << qubit_count):
        bits = tuple((local >> local_pos) & 1 for local_pos in range(qubit_count))
        tensor[bits] = matrix[local, local]
    return tensor


def slice_specs_on_frontier(
    specs: Sequence[TensorSpec],
    frontier_indices: Sequence[int],
) -> list[TensorSpec]:
    """Remove frontier hyperedges from tensor specs for scheduling.

    Output projectors are fused into frontier hyperedges at runtime (the
    frontier legs are sliced to the requested bits), so the scheduling
    problem must not treat frontier indices as contractable edges.

    Args:
        specs: Tensor specs of all leaves.
        frontier_indices: Hyperedge labels of the current wire frontier.

    Returns:
        New specs with frontier indices (and their legs) removed.
    """
    frontier = set(frontier_indices)
    return [
        TensorSpec(
            shape=(2,) * sum(index not in frontier for index in spec.indices),
            indices=tuple(index for index in spec.indices if index not in frontier),
        )
        for spec in specs
    ]


def compile_greedy_ssa_path(specs: Sequence[TensorSpec]) -> tuple[tuple[int, int], ...]:
    """Build an SSA contraction path with a simple greedy pair heuristic.

    This is the dependency-free fallback for ``schedule="greedy"``; the
    default path finder is cotengra. Pairs are chosen to prefer connected
    tensors with the smallest index union/output.

    Args:
        specs: Tensor specs of the leaves, indexed by SSA id ``0..len-1``.

    Returns:
        Tuple of ``(left_id, right_id)`` pairs in SSA numbering: the result
        of pair ``t`` gets id ``len(specs) + t``.
    """
    active = [(node_id, spec) for node_id, spec in enumerate(specs)]
    path: list[tuple[int, int]] = []
    next_node = len(specs)
    while len(active) > 1:
        counts = _index_counts([spec for _, spec in active])
        pair = _choose_pair([spec for _, spec in active], counts)
        left, right = pair
        left_node, left_spec = active[left]
        right_node, right_spec = active[right]
        path.append((left_node, right_node))
        merged = _merge_specs(left_spec, right_spec, counts)
        active[left] = (next_node, merged)
        del active[right]
        next_node += 1
    return tuple(path)


def execute_ssa_plan(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    plan: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """Contract a network of scalar-path leaves along a prepared SSA plan.

    Args:
        items: Mapping from leaf id to ``(tensor, hyperedge_labels)``.
        plan: Triples ``(left_id, right_id, output_id)``; each step contracts
            two active tensors and stores the result under ``output_id``.

    Returns:
        The final scalar tensor (zero remaining indices).

    Raises:
        ValueError: If the plan does not reduce the network to one closed
            tensor.
    """
    items, plan = drop_identity_scalar_leaves(items, plan)
    active = dict(items)
    for left, right, out in plan:
        counts = _item_index_counts(tuple(active.values()))
        merged = contract_pair(active.pop(left), active.pop(right), counts)
        active[out] = merged
    if len(active) != 1:
        raise ValueError("contraction plan did not reduce network to one tensor")
    tensor, indices = next(iter(active.values()))
    if indices:
        raise ValueError(f"final tensor still has open indices: {indices}")
    return tensor


def execute_batched_ssa_plan(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    plan: Sequence[tuple[int, int, int]],
    backend: ContractionBackend = "torch",
) -> np.ndarray:
    """Execute a prepared SSA contraction plan for batched leaves.

    ``items`` tensors all have a leading batch/request axis. ``plan`` contains
    triples ``(left_id, right_id, output_id)`` induced from the full-circuit
    cotengra tree. The default production backend is PyTorch; NumPy is kept as
    an explicit comparison/debug backend.
    """
    items, plan = drop_identity_scalar_leaves(items, plan)
    if backend == "torch":
        return execute_torch_batched_ssa_plan(items, plan)
    if backend != "numpy":
        raise ValueError(f"unknown contraction backend: {backend!r}")
    active = dict(items)
    for left, right, out in plan:
        counts = _item_index_counts(tuple(active.values()))
        merged = contract_batched_pair(active.pop(left), active.pop(right), counts)
        active[out] = merged
    if len(active) != 1:
        raise ValueError("contraction plan did not reduce network to one tensor")
    tensor, indices = next(iter(active.values()))
    if indices:
        raise ValueError(f"final tensor still has open indices: {indices}")
    return tensor


def execute_torch_batched_ssa_plan(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    plan: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """Run the batched SSA plan using torch tensors.

    Conversion happens once per microbatch. The index bookkeeping is identical
    to the NumPy executor; only pair contractions use ``torch.einsum``.
    """
    torch = import_torch()

    # Ensure contiguous host tensors before wrapping them. This avoids PyTorch
    # inheriting unusual strides from slicing/gathering in materialization.
    active = {
        leaf_id: (torch.as_tensor(np.ascontiguousarray(tensor)), indices)
        for leaf_id, (tensor, indices) in items.items()
    }

    # SSA execution: remove two active tensors, contract them, insert the new
    # intermediate under the output node id from the prepared plan.
    for left, right, out in plan:
        counts = _item_index_counts(tuple(active.values()))
        merged = contract_torch_batched_pair(active.pop(left), active.pop(right), counts)
        active[out] = merged
    if len(active) != 1:
        raise ValueError("contraction plan did not reduce network to one tensor")
    tensor, indices = next(iter(active.values()))
    if indices:
        raise ValueError(f"final tensor still has open indices: {indices}")
    return tensor.detach().cpu().numpy()


def drop_identity_scalar_leaves(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    plan: Sequence[tuple[int, int, int]],
) -> tuple[dict[int, tuple[np.ndarray, tuple[int, ...]]], list[tuple[int, int, int]]]:
    """Remove scalar identity leaves from an induced contraction plan.

    Args:
        items: Materialized tensor leaves after output projectors have been
            fused into frontier hyperedges.
        plan: Induced SSA contraction plan for the current prefix.

    Returns:
        Pair ``(items, plan)`` with leaves equal to scalar one removed and their
        representatives propagated through the SSA tree.

    Implementation details:
        Early QAOA prefixes contain many qubits that have not been touched yet.
        After projecting the requested output bitstring, those untouched
        ``|0>`` leaves become scalar ``1`` factors. They are not part of the
        meaningful tensor network for that prefix, but a mechanically induced
        full-tree plan still contains them. Dropping them here keeps the
        one-schedule/induced-subnetwork property while avoiding hundreds of
        tiny scalar ``einsum`` calls at the beginning of sampling.
    """

    if not plan:
        return items, list(plan)

    active_representative: dict[int, int | None] = {}
    kept_items: dict[int, tuple[np.ndarray, tuple[int, ...]]] = {}
    first_identity_leaf: int | None = None

    for leaf_id, item in items.items():
        if is_identity_scalar_leaf(item):
            active_representative[leaf_id] = None
            if first_identity_leaf is None:
                first_identity_leaf = leaf_id
        else:
            active_representative[leaf_id] = leaf_id
            kept_items[leaf_id] = item

    if not kept_items:
        # Prefix zero with the all-zero output request is a product of scalar
        # identity leaves. Keep one identity leaf so the executor still returns
        # an explicit scalar or batched scalar result with the right shape.
        if first_identity_leaf is None:
            return items, list(plan)
        return {first_identity_leaf: items[first_identity_leaf]}, []

    simplified_plan: list[tuple[int, int, int]] = []
    for left, right, out in plan:
        left_rep = active_representative[left]
        right_rep = active_representative[right]
        if left_rep is not None and right_rep is not None:
            simplified_plan.append((left_rep, right_rep, out))
            active_representative[out] = out
        elif left_rep is not None:
            active_representative[out] = left_rep
        elif right_rep is not None:
            active_representative[out] = right_rep
        else:
            active_representative[out] = None

    return kept_items, simplified_plan


def is_identity_scalar_leaf(item: tuple[np.ndarray, tuple[int, ...]]) -> bool:
    """Return whether an item is a scalar factor equal to one.

    Args:
        item: Tensor leaf represented as ``(tensor, tensor_index_labels)``.

    Returns:
        ``True`` when the leaf has no tensor-network indices and all scalar
        batch entries are exactly one.
    """

    tensor, indices = item
    if indices:
        return False
    return bool(np.all(np.asarray(tensor) == 1.0))


def fuse_projector_into_hyperedge(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    index: int,
    bit: int,
    branch_weight: complex,
) -> None:
    """Project one frontier hyperedge onto a requested output bit, in place.

    Every leaf containing the hyperedge is sliced to ``bit`` along that leg;
    the scalar ``branch_weight`` (pending diagonal LSM noise on the selected
    branch) is multiplied into exactly one of them.

    Args:
        items: Mapping from leaf id to ``(tensor, hyperedge_labels)``,
            updated in place.
        index: Frontier hyperedge label to project.
        bit: Requested output bit value for this hyperedge.
        branch_weight: Scalar weight of the selected branch.

    Raises:
        ValueError: If no leaf carries the hyperedge.
    """
    matched = False
    branch_weight_applied = False
    for leaf_id, (tensor, indices) in tuple(items.items()):
        if index not in indices:
            continue
        matched = True
        axis = indices.index(index)
        sliced = np.take(tensor, bit, axis=axis)
        if not branch_weight_applied:
            sliced = branch_weight * sliced
            branch_weight_applied = True
        items[leaf_id] = (
            sliced,
            tuple(axis_index for axis_index in indices if axis_index != index),
        )
    if not matched:
        raise ValueError(f"frontier index {index} was not present in active tensor leaves")


def fuse_projector_into_batched_hyperedge(
    items: dict[int, tuple[np.ndarray, tuple[int, ...]]],
    index: int,
    bits: np.ndarray,
    branch_weights: np.ndarray,
) -> None:
    """Slice one frontier hyperedge differently for each request row.

    This is the batched equivalent of applying output projectors. If multiple
    leaves share the same hyperedge, every occurrence is sliced to the requested
    bit, but the scalar pending-diagonal branch weight is multiplied only once.
    """
    matched = False
    branch_weight_applied = False
    for leaf_id, (tensor, indices) in tuple(items.items()):
        if index not in indices:
            continue
        matched = True
        axis = indices.index(index)
        sliced = batched_take(tensor, axis, bits)
        if not branch_weight_applied:
            sliced = multiply_batch_weights(sliced, branch_weights)
            branch_weight_applied = True
        items[leaf_id] = (
            sliced,
            tuple(axis_index for axis_index in indices if axis_index != index),
        )
    if not matched:
        raise ValueError(f"frontier index {index} was not present in active tensor leaves")


def batched_take(tensor: np.ndarray, axis: int, choices: np.ndarray) -> np.ndarray:
    """Take one element along a tensor-network axis for every batch row."""

    # Tensor axis labels do not include the leading batch axis, hence ``axis+1``.
    moved = np.moveaxis(tensor, axis + 1, 1)
    return moved[np.arange(tensor.shape[0]), choices]


def multiply_batch_weights(tensor: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Multiply a batched tensor by one scalar weight per batch row."""

    return tensor * weights.reshape((weights.shape[0],) + (1,) * (tensor.ndim - 1))


def contract_pair(
    left: tuple[np.ndarray, tuple[int, ...]],
    right: tuple[np.ndarray, tuple[int, ...]],
    counts: Counter[int],
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Contract two tensors over their shared hyperedges.

    A shared index is summed over only when exactly the two tensors carry it
    (``counts[index] == 2``); hyperedges shared with other tensors are kept
    open on the left operand.

    Args:
        left: Pair ``(tensor, hyperedge_labels)``.
        right: Pair ``(tensor, hyperedge_labels)``.
        counts: Occurrence count of every hyperedge among all active tensors.

    Returns:
        Pair ``(tensor, hyperedge_labels)`` of the contraction result.
    """
    left_tensor, left_indices = left
    right_tensor, right_indices = right
    if not left_indices and not right_indices:
        return np.asarray(left_tensor) * np.asarray(right_tensor), ()
    if not left_indices:
        return np.asarray(left_tensor) * np.asarray(right_tensor), right_indices
    if not right_indices:
        return np.asarray(right_tensor) * np.asarray(left_tensor), left_indices
    right_set = set(right_indices)
    shared = tuple(index for index in left_indices if index in right_set)
    contracted = {index for index in shared if counts[index] == 2}
    kept_shared = {index for index in shared if counts[index] > 2}
    out_indices = tuple(index for index in left_indices if index not in contracted) + tuple(
        index for index in right_indices if index not in contracted and index not in kept_shared
    )
    out = pair_einsum(left_tensor, left_indices, right_tensor, right_indices, out_indices)
    return out, out_indices


def contract_batched_pair(
    left: tuple[np.ndarray, tuple[int, ...]],
    right: tuple[np.ndarray, tuple[int, ...]],
    counts: Counter[int],
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Contract two NumPy batched tensors and return the new index labels."""

    left_tensor, left_indices = left
    right_tensor, right_indices = right
    if not left_indices and not right_indices:
        return np.asarray(left_tensor) * np.asarray(right_tensor), ()
    if not left_indices:
        return multiply_batch_weights(np.asarray(right_tensor), np.asarray(left_tensor)), right_indices
    if not right_indices:
        return multiply_batch_weights(np.asarray(left_tensor), np.asarray(right_tensor)), left_indices
    right_set = set(right_indices)
    shared = tuple(index for index in left_indices if index in right_set)
    contracted = {index for index in shared if counts[index] == 2}
    kept_shared = {index for index in shared if counts[index] > 2}
    out_indices = tuple(index for index in left_indices if index not in contracted) + tuple(
        index for index in right_indices if index not in contracted and index not in kept_shared
    )
    out = batched_pair_einsum(left_tensor, left_indices, right_tensor, right_indices, out_indices)
    return out, out_indices


def contract_torch_batched_pair(
    left: tuple[object, tuple[int, ...]],
    right: tuple[object, tuple[int, ...]],
    counts: Counter[int],
) -> tuple[object, tuple[int, ...]]:
    """Contract two torch batched tensors and return the new index labels."""

    left_tensor, left_indices = left
    right_tensor, right_indices = right
    if not left_indices and not right_indices:
        return left_tensor * right_tensor, ()
    if not left_indices:
        return multiply_torch_batch_weights(right_tensor, left_tensor), right_indices
    if not right_indices:
        return multiply_torch_batch_weights(left_tensor, right_tensor), left_indices
    right_set = set(right_indices)
    shared = tuple(index for index in left_indices if index in right_set)
    contracted = {index for index in shared if counts[index] == 2}
    kept_shared = {index for index in shared if counts[index] > 2}
    out_indices = tuple(index for index in left_indices if index not in contracted) + tuple(
        index for index in right_indices if index not in contracted and index not in kept_shared
    )
    out = torch_batched_pair_einsum(left_tensor, left_indices, right_tensor, right_indices, out_indices)
    return out, out_indices


def multiply_torch_batch_weights(tensor: object, weights: object) -> object:
    """Multiply a torch batched tensor by one scalar weight per batch row."""

    return tensor * weights.reshape((weights.shape[0],) + (1,) * (tensor.ndim - 1))


def pair_einsum(
    left_tensor: np.ndarray,
    left_indices: tuple[int, ...],
    right_tensor: np.ndarray,
    right_indices: tuple[int, ...],
    out_indices: tuple[int, ...],
) -> np.ndarray:
    """Evaluate one pair contraction with ``np.einsum`` sublist syntax.

    Hyperedge labels are remapped to dense einsum axis labels; the caller
    decides which indices survive via ``out_indices``.
    """
    unique = tuple(dict.fromkeys(left_indices + right_indices + out_indices))
    labels = {index: label for label, index in enumerate(unique)}
    return np.einsum(
        left_tensor,
        [labels[index] for index in left_indices],
        right_tensor,
        [labels[index] for index in right_indices],
        [labels[index] for index in out_indices],
        optimize=False,
    )


def batched_pair_einsum(
    left_tensor: np.ndarray,
    left_indices: tuple[int, ...],
    right_tensor: np.ndarray,
    right_indices: tuple[int, ...],
    out_indices: tuple[int, ...],
) -> np.ndarray:
    """NumPy batched pair contraction.

    Index label 0 is reserved for the batch/request axis. Tensor-network labels
    are shifted by one so they cannot collide with the batch axis.
    """
    unique = tuple(dict.fromkeys(left_indices + right_indices + out_indices))
    labels = {index: label + 1 for label, index in enumerate(unique)}
    batch_label = 0
    return np.einsum(
        left_tensor,
        [batch_label] + [labels[index] for index in left_indices],
        right_tensor,
        [batch_label] + [labels[index] for index in right_indices],
        [batch_label] + [labels[index] for index in out_indices],
        optimize=False,
    )


def torch_batched_pair_einsum(
    left_tensor: object,
    left_indices: tuple[int, ...],
    right_tensor: object,
    right_indices: tuple[int, ...],
    out_indices: tuple[int, ...],
) -> object:
    """Torch batched pair contraction using the built-in einsum sublist API.

    This mirrors ``batched_pair_einsum`` exactly: label 0 is the batch/request
    axis and all tensor-network labels are shifted by one.
    """
    torch = import_torch()
    unique = tuple(dict.fromkeys(left_indices + right_indices + out_indices))
    labels = {index: label + 1 for label, index in enumerate(unique)}
    batch_label = 0
    return torch.einsum(
        left_tensor,
        [batch_label] + [labels[index] for index in left_indices],
        right_tensor,
        [batch_label] + [labels[index] for index in right_indices],
        [batch_label] + [labels[index] for index in out_indices],
    )


def resolve_contraction_backend(backend: ContractionBackend) -> Literal["numpy", "torch"]:
    """Validate a backend name and check that its dependency is importable."""
    if backend == "numpy":
        return "numpy"
    if backend == "torch":
        import_torch()
        return "torch"
    raise ValueError(f"unknown contraction backend: {backend!r}")


def import_torch():
    """Import PyTorch lazily with a clear error when it is missing."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch contraction backend requested, but PyTorch is not installed"
        ) from exc
    return torch


def _choose_pair(specs: Sequence[TensorSpec], counts: Counter[int]) -> tuple[int, int]:
    """Pick the greedy contraction pair: connected first, then smallest."""
    best: tuple[tuple[int, int, int], tuple[int, int]] | None = None
    for left in range(len(specs) - 1):
        left_indices = specs[left].indices
        left_set = set(left_indices)
        for right in range(left + 1, len(specs)):
            right_indices = specs[right].indices
            shared = left_set.intersection(right_indices)
            output_indices = _merged_indices(left_indices, right_indices, shared, counts)
            union_size = len(set(left_indices).union(right_indices))
            output_size = len(output_indices)
            disconnected = 0 if shared else 1
            score = (disconnected, union_size, output_size)
            if best is None or score < best[0]:
                best = (score, (left, right))
    if best is None:
        raise ValueError("cannot choose contraction pair from fewer than two tensors")
    return best[1]


def _merge_specs(left: TensorSpec, right: TensorSpec, counts: Counter[int]) -> TensorSpec:
    """Spec of the tensor produced by contracting two specs (no data)."""
    right_set = set(right.indices)
    shared = {index for index in left.indices if index in right_set}
    output_indices = _merged_indices(left.indices, right.indices, shared, counts)
    return TensorSpec(shape=(2,) * len(output_indices), indices=output_indices)


def _merged_indices(
    left_indices: tuple[int, ...],
    right_indices: tuple[int, ...],
    shared: set[int],
    counts: Counter[int],
) -> tuple[int, ...]:
    """Surviving hyperedges after a pair contraction (hyperedge-aware)."""
    contracted = {index for index in shared if counts[index] == 2}
    kept_shared = {index for index in shared if counts[index] > 2}
    return tuple(index for index in left_indices if index not in contracted) + tuple(
        index for index in right_indices if index not in contracted and index not in kept_shared
    )


def _index_counts(specs: Sequence[TensorSpec]) -> Counter[int]:
    """Count how many specs carry each hyperedge."""
    counts: Counter[int] = Counter()
    for spec in specs:
        counts.update(spec.indices)
    return counts


def _item_index_counts(items: Sequence[tuple[np.ndarray, tuple[int, ...]]]) -> Counter[int]:
    """Count how many materialized tensors carry each hyperedge."""
    counts: Counter[int] = Counter()
    for _, indices in items:
        counts.update(indices)
    return counts


def channel_column_weights(channel: Channel, local_state: int) -> np.ndarray:
    """Kraus-branch selection weights for a classical basis state.

    For a basis state ``|s>``, branch ``k`` of the channel is selected with
    probability proportional to ``<s|K_k^dagger K_k|s>``, which is the squared
    norm of column ``s`` of ``K_k`` (Eq. (15) in the paper). For a
    trace-preserving channel the weights sum to one.

    Args:
        channel: Noise channel.
        local_state: Little-endian local basis index of the channel qubits.

    Returns:
        Float array with one non-negative weight per Kraus branch.
    """
    return np.array(
        [float(np.sum(np.abs(kraus[:, local_state]) ** 2)) for kraus in channel.kraus],
        dtype=float,
    )
