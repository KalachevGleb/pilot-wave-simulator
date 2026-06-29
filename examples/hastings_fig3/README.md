# Hastings / QAOA Fig. 3 Example

Best-of-batch comparison of QAOA sampling against the classical Hastings
local-update algorithm, matching the article Fig. 3 observable:

- build one normally weighted square-grid Ising instance;
- run Uniform, Hastings `p=1/2`, ideal QAOA `p=1/2`, and noisy QAOA `p=1/2`;
- for every trial, keep the lowest energy among a batch of samples;
- plot the histogram of those best-of-batch energies with an SA reference line
  in the notebook.

The default grid is `10 x 10` (`N=100`) as in the article. The default
`trial_count=4000` and `batch_size=100` reproduce the figure protocol but can
take a long time (up to a day) on a laptop.

Quick smoke run:

```bash
python examples/hastings_fig3/hastings_fig3.py \
  --side 3 \
  --trial-count 2 \
  --batch-size 8 \
  --trial-chunk-size 1 \
  --depths 1 \
  --schedule greedy \
  --sa-reads 4 \
  --sa-sweeps 20
```

Article-shaped run:

```bash
python examples/hastings_fig3/hastings_fig3.py
```

The CLI writes data tables to `results/hastings_fig3/`:

- `hastings_fig3_best_energies.csv`;
- `hastings_fig3_summary.csv`.

Graph rendering is intentionally kept in `notebooks/hastings_fig3.ipynb`,
so non-Jupyter runs do not select a Matplotlib backend or write figures.

The script prints each stage and shows progress over trial chunks. It prepares
one `PilotWaveSampler` per QAOA `mode/depth`, draws all
`trial_count * batch_size` QAOA bitstrings for that run in one `sample_many`
call, and only then reshapes the result into best-of-batch trials. By default
it also shows the operation-level progress bar inside QAOA sampling. Use
`--no-inner-progress` to disable it.
