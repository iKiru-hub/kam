# Reproducing the post hoc manuscript controls

These controls test the effect of CA1 ensemble assignment, distinguish reconstruction from storage of individual associations, and compare position decoding against the information in the query. They were performed after the original analyses and did not select or retune model parameters.

## Binary assignment controls

From the repository root:

```sh
PYTHONPATH=src python -m experiments.binary.paper_controls \
  --input src/results/binary_replication --output runs/binary_assignment
```

The analysis replays one matched control, one shuffled assignment and five graded substitutions on each archived binary network, starting every condition from the same paired initial weights. Positive score margins verify exact immediate ensemble retrieval. The archived results in `binary_assignment/` include per-network summaries, the seeded shuffle shifts and minimum margins, pointwise uncertainties, and figure artwork. `python reproduce.py figures` also regenerates these files.

## Graded controls

From the repository root, using the Python environment described in the main README:

```sh
PYTHONPATH=src python article/reproducibility/posthoc_controls.py controls --out runs/manuscript_controls
PYTHONPATH=src python article/reproducibility/posthoc_controls.py legacy --out runs/manuscript_controls
```

The `controls` phase regenerates the structured input draws to count exact overlap with autoencoder training and applies the published position decoder and masks directly to the query. The `legacy` phase retrains the three original graded test networks, verifies their archived recall matrices, and probes the final frozen weights with 2,000 additional unique inputs per network. These inputs exclude every training, validation and storage vector in that network. They come from the same five-active stimulus distribution.

The implementation of these two phases is preserved from the independently inspected scientific-audit diagnostics. The command-line interface adds an explicit output directory; calculations and seeds are unchanged. The source and archived output hashes are recorded in [controls/manifest.json](controls/manifest.json).

The `controls/` archive contains:

- `additional_controls.json`: structured split overlaps, direct-query baseline means, and paired model-minus-baseline estimates across 20 networks.
- `legacy_retention_diagnostic.json`: per-network reconstruction summaries and exact agreement with the historical recall matrices.
- `legacy_<rule>_<seed>_<split>.npz`: inputs, reconstructed outputs and per-pattern cosine for the stored, validation and novel probes under both rules and all three networks.

These controls write to the selected output directory and read the reference simulations and figures. The final selected error-driven regime has a separate scalar-core diagnostic under `src/results/retention_frozen_diagnostic/`, implemented by `src/experiments/retention_frozen_diagnostic.py`.

Recreate the final selected-rule diagnostic from the shared-parameter archive with:

```sh
PYTHONPATH=src python -m experiments.retention_frozen_diagnostic --output runs/frozen_retention
```

The current manuscript sources and PDF are in `article/main/`. Use the root README for the full simulation, figure and paper commands.
