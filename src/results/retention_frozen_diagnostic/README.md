# Exploratory frozen-weight diagnostic

This post-hoc diagnostic compares stored and nonstored inputs from the same five-active, 50-dimensional stimulus distribution. It is not an OOD experiment or a prespecified validation endpoint. No parameters, thresholds, training procedures or historical arrays were changed, and no diagnostic outcomes were used for selection or retuning.

From the repository root, reproduce without training or search:

```sh
PYTHONPATH=src MPLCONFIGDIR=runs/matplotlib OPENBLAS_NUM_THREADS=1 .venv/kamvenv/bin/python -m experiments.retention_frozen_diagnostic --output runs/retention_diagnostic_reproduction
```

The default input is the archived final selected/error-driven state in `src/results/retention_validation/`. The retained `exploratory_original.json` supplies the original exploratory results only for comparison after new calculations. It does not supply probe outputs or influence parameters. `source_snapshot.py` preserves the implementation used here.

All 30 test networks are included: CA1 sizes 50/100/200, ten independent pretraining roots 83001–83010 per size. Each network uses all 200 stored and 250 disjoint validation inputs, with associative plasticity frozen. Validation inputs were never stored or used for encoder weight updates; they were previously used to evaluate the fixed final pretraining epoch. The original 2,000/250/200 splits are checked for disjointness. Root seeds share stimulus sets across sizes, so sizes are not independent replications of one another.

`source_data.csv` reports every network and split. `summary.json` includes equal-network means, SEM, descriptive pointwise t intervals and paired stored-minus-nonstored differences. Each `ca1_*/seed_*/arrays.npz` saves per-pattern inputs, outputs, CA3 activity, cosine, projection and final memory weights. Cosine and the fraction at least 0.96 are calculated within network; fractions use 200 and 250 denominators, respectively. Network means, rather than pooled patterns, are the replication unit.

`audit.json` records 13,500 scalar core-model probes, unchanged weights, scaled-permutation projections, five CA3 responses exactly 0.5 for every probe, comparison with an independent float64 NumPy forward calculation, independent recomputation from raw saved arrays, original-diagnostic agreement, input/source SHA256 hashes and library versions. The maximum NumPy/core output discrepancy is about 2.23e-6; all threshold fractions match the original exploratory diagnostic. All historical experiment sources and data remain unchanged.

High nonstored reconstruction supports generalisation of the learned mapping within this stimulus distribution. Stored-input threshold counts therefore cannot be interpreted directly as episodic-memory capacity or selective preservation of individual associations. Stored-input means are higher, especially at sizes 100 and 200; the diagnostic does not decompose the performance gain over the reference regime.
