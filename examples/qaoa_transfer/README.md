# QAOA Transfer-Parameter Example

QAOA sampling on a random normally weighted square-grid Ising instance with
fixed transferred angles, in ideal and noisy modes. This reproduces the
energy/probability scatter panels from the paper at a reduced scale.

The example uses:

- `pilot_wave.qaoa.qaoa_circuit` for the QAOA circuit;
- `PilotWaveSampler.sample_many` for ideal and noisy sampling;
- `NoiseModel.article(noise_scale=1.0)` for the noisy mode;
- the transfer-parameter table in `examples/transfer.csv`;
- the plotted energy convention `s @ J @ s`.

Quick smoke run:

```bash
python examples/qaoa_transfer/qaoa_transfer_example.py \
  --side 3 \
  --shots 1000 \
  --depths 1 2 \
  --modes ideal noisy \
  --schedule greedy
```

Default run (a `4 x 4` grid, `p = 1, 2`, 100k shots per run — takes on the
order of hours on a laptop):

```bash
python examples/qaoa_transfer/qaoa_transfer_example.py --modes ideal noisy
```

Outputs are written to `results/qaoa_transfer/`, including one combined
side-by-side plot and separate CSV files for `ideal` and `noisy`.

The script prints the current `mode/p` before each run and shows a progress bar
over circuit operations inside `PilotWaveSampler.sample_many`. Use
`--no-progress` to disable it for timing runs.

The notebook version (`notebooks/qaoa_transfer_example.ipynb`) runs the same
experiment with explicit loops and inline plots.
