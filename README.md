# Pilot-Wave Simulator — Reference Implementation

[![Tests](https://github.com/KalachevGleb/pilot-wave-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/KalachevGleb/pilot-wave-simulator/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![status](https://img.shields.io/badge/status-reference-blueviolet.svg)](https://arxiv.org/abs/2510.24218)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reference implementation of the algorithm from the paper
[*Pilot-Wave Simulator: Exact Classical Sampling from Ideal and Noisy Quantum
Circuits up to Hundreds of Qubits*](https://arxiv.org/abs/2510.24218),
together with scaled-down versions of the paper experiments.

The code is intentionally readability-first: it follows the structure of the
algorithms in the paper, contains no heavy optimizations, and is meant for
understanding the method and reproducing the experiments in a lightweight form.
The paper-scale runs used much larger shot counts and grids; the defaults here
run on a laptop.

## Project Structure

- `pilot_wave/` — the reference package:
  - `circuit.py` — minimal circuit IR: `Circuit`, `Gate`, `Channel`;
  - `sampler.py` — the pilot-wave Markov sampler (Algorithms 1–2 in the paper);
  - `tn.py` — tensor-network amplitude oracle: one cotengra schedule for the
    full structural circuit, prefix schedules induced from it, batched
    contractions (PyTorch by default);
  - `noise.py` — the article noise model (depolarizing, amplitude/phase
    damping, readout bit-flip) and the noisy-circuit transform;
  - `reference.py` — exact density-matrix simulator used as an independent
    correctness reference on small circuits;
  - `qaoa.py`, `gates.py`, `matrix.py`, `bitops.py` — circuit-building and
    classification helpers.
- `tests/` — correctness checks against the density-matrix reference.
- `examples/qaoa_transfer/` — transfer-parameter QAOA sampling (ideal/noisy
  energy–probability panels).
- `examples/hastings_fig3/` — Fig. 3 comparison: QAOA vs. the classical
  Hastings algorithm, Uniform, and an SA baseline.
- `notebooks/` — notebook versions of the experiments:
  - `qaoa_reproduction.ipynb` — Fig. 2-style QAOA sampling observables;
  - `qaoa_transfer_example.ipynb` — notebook version of the transfer example;
  - `hastings_fig3.ipynb` — notebook version of the Fig. 3 comparison;
  - `qaoa_validation.ipynb` — explanatory density-matrix validation on small
    grids;
  - `performance_test.ipynb` — timing and batch-amortization measurements.
- `scripts/qaoa_performance_validation.py` — CLI runner producing timing and
  validation CSVs;
  `scripts/bench_contraction_backend.py` — NumPy-vs-PyTorch backend timing.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[examples,test]"
```

The core package needs only `numpy`, `cotengra`, `torch`, and `tqdm`; the
`examples` extra adds plotting/data dependencies for the notebooks and example
scripts.

## Tests

```bash
python -m pytest
```

The tests compare:

- density-matrix Kraus simulation against known probabilities;
- tensor-network amplitude contraction against exact amplitudes;
- pilot-wave samples against the density-matrix output distribution for small
  ideal and noisy circuits (including a noisy QAOA grid).

Because sampling tests are statistical, tolerances are deliberately loose
enough for stable local runs.

## Implementation notes

1. The tensor network and its cotengra contraction schedule are built once per
   circuit, for the full structural circuit (noise channels are not part of the
   network).
2. All prefix/subnetwork schedules are induced from that one schedule; the
   optimizer is never rerun during sampling.
3. Amplitude queries are batched across pilot-wave trajectories; noisy local submonomial (LSM)
   factors are fused into existing tensors and X-type noise is propagated as
   bit masks, so the network topology never changes.
4. Gate/Kraus structure classification (diagonal/antidiagonal/monomial/blocks)
   is exact: zeros in these matrices are structural zeros by construction, and
   no numerical tolerance is applied (see `pilot_wave/matrix.py`).

## Reproducing the experiments

Shot counts and grid sizes below are scaled down relative to the paper;
paper-scale settings are quoted in each notebook. The full-size notebook runs
can take from several hours to a full day.

**Fig. 2-style QAOA sampling observables** (energy histograms, pseudo-Boltzmann
fits, probability scaling):

```bash
jupyter notebook notebooks/qaoa_reproduction.ipynb
```

**Transfer-parameter QAOA example** (ideal/noisy panels):

```bash
python examples/qaoa_transfer/qaoa_transfer_example.py --side 4 --shots 100000 --depths 1 2 --modes ideal noisy
# or
jupyter notebook notebooks/qaoa_transfer_example.ipynb
```

**Fig. 3 Hastings/QAOA comparison** (data via CLI, plots in the notebook):

```bash
python examples/hastings_fig3/hastings_fig3.py
jupyter notebook notebooks/hastings_fig3.ipynb
```

**Density-matrix validation on small grids:**

```bash
jupyter notebook notebooks/qaoa_validation.ipynb
```

**Performance / batch amortization:**

```bash
python scripts/qaoa_performance_validation.py all --runtime-max-m 10 --runtime-shots 32
jupyter notebook notebooks/performance_test.ipynb
```

All outputs (CSV tables and figures) are written under `results/`.

## License

MIT, see [LICENSE](LICENSE).
