# High-fidelity retention search

Run from the repository root:

```sh
python3 src/experiments/retention_evolution/search.py
```

This runs independent, reproducible CMA-ES searches for `base` and `err2`.
No extra dependency is required. `cma_es.py` implements full covariance CMA-ES
with weighted recombination, evolution paths, rank-one/rank-mu covariance
adaptation and cumulative step-size adaptation. The search uses bounded log
coordinates, rounding fan-in and CA3 top-K to integers. Bounds violations
receive a penalty; covariance updates use the original sampled coordinates.

The five searched parameters are CA3 fan-in (1–50), CA3 top-K (1–20),
CA3 beta (5–400), CA1 beta (5–200), and alpha (0.001–0.8). The shared reference
configuration is evaluated first and retained unless a candidate improves it.
The autoencoder remains frozen and shared across candidates and rules within
each seed. Its weights are trained once per seed, outside the search.

## Objective

Store each unique, held-out sparse pattern once in sequence. At storage loads
20, 30, …, 200, pause learning and probe all patterns stored so far.
The primary score is the **total number of recalls with quality ≥0.95**
over these checkpoints and three fixed search seeds. Quality follows the
project convention `(cosine - 0.2)/0.8`; 0.95 means cosine ≥0.96.
This measures high-fidelity retention at several loads, not mean similarity.
A memory retained at several loads earns credit repeatedly for persistence.

The tie-breaker is 0.25 times the mean of `clip((quality - 0.90)/0.05, 0, 1)`.
Its entire range is less than one strict success. Flattening every score
below 0.90 earns no credit; even a perfect tie-breaker cannot beat one extra
strict success. The default count is equally weighted per recall event,
so later checkpoints contribute more evaluated memories.

The winner is selected using only search seeds. Baseline and winner are then
evaluated on three disjoint test seeds with fully trained encoders. No test
score is used for parameter selection. AE training, validation and storage
patterns are disjoint. This is an empirical capacity at a chosen threshold
and horizon, not a theoretical bound or exact binary reconstruction rate.

## Options and artifacts

```sh
# Small pipeline check; undertrained encoder, not scientific evidence:
python3 src/experiments/retention_evolution/search.py --quick --output /tmp/retention-smoke
# Longer search:
python3 src/experiments/retention_evolution/search.py --generations 80 --population 12 --threshold .95
```

Use `--seeds`, `--test-seeds`, `--patterns`, `--rules`, `--optimizer-seed`,
and `--output` to configure experiments. The default is 40 generations × 10
candidates per rule, evaluated sequentially on CPU. Training and test seeds
must be disjoint. Higher horizons and more seeds increase runtime.

Each rule's output contains candidate history, best parameters, a progress
plot, and held-out comparison metrics. `baseline/` and `optimized/` contain
full quality matrices and the same capacity/recency plots as the original
accuracy experiment. `best_parameters.json` uses the existing preprint
parameter names. Configuration and histories are saved every generation;
automatic resume is not implemented. The short four-generation run in
`src/results/retention_evolution_pilot` is a pilot, not a converged search.

## Parallel execution and live dashboard

Defaults now use 18 worker processes and population 18. Each worker uses one
CPU thread. Workers persist across generations; encoders are initialized once
per worker. Set `--workers 1` for serial execution, or tune `--workers 18
--population 36` for two batches per generation.

Open `<output>/<rule>/live.html` in a browser while running. It refreshes every
five seconds, showing generation best, generation mean and best-so-far scores.
The fittest incumbent's capacity heatmap and age-aligned recall curves refresh
on improvement (and after generation zero). These use search seeds; held-out
seeds are reserved for the final evaluation. Plots update after a completed
generation. `live_scores.png` and `live_best/accuracy_capacity.png` are also
available directly. The default full command is:

```sh
python3 src/experiments/retention_evolution/search.py --workers 18 --population 18
```

The accuracy panels now have square axes (including square heatmap cells).
The dashboard also includes `parameter_evolution.png`: generation-winner
parameters and population means, colored by position within each parameter's
logarithmic search bounds. This allows parameters with different units to
share a color scale. Actual winner values are saved in
`generation_winner_parameters.json`; all candidate values remain in history.
