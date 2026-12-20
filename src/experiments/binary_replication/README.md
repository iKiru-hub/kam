# Independent binary pretraining replication

This assay implements Addition A of `notes/followup_validation_plan.md`. It uses ten independently pretrained networks at the original 260-EC / 260-CA3 / 512-CA1 architecture. The optional binary population-size extension was excluded before final evaluation. The historical binary archive is preserved.

## Reproduce

From the repository root with its Python dependencies installed:

```sh
# Full experiment, summaries, figure and independent archive audit:
python reproduce.py simulate binary-replication --results runs/followup-reproduction
# Development pilot: full pretraining budget, 200 storage events, separate seed:
PYTHONPATH=src python -m experiments.binary_replication.run --pilot
# Rebuild the delivered summary and figure from saved arrays:
PYTHONPATH=src python -m experiments.binary_replication.report \
  --output src/results/binary_replication --figure-output runs/binary-replication-figure
# Independently replay the archived checkpoints and recompute summaries:
PYTHONPATH=src python -m experiments.binary_replication.audit
# Protocol tests shared with the graded validation:
PYTHONPATH=src python -m unittest experiments.test_followup_validation -v
```

The fixed design is `config.json`. A run can resume completed seeds only if configuration and simulation-source hashes match. Changed simulation sources or designs require a fresh output directory. Output from all ten final seeds is included; poor valid mappings are not filtered. A numerical failure would be saved as `failure.json` and stop the run, rather than silently reducing the replication budget.

## Pretraining and controls

The archived historical checkpoint records architecture, learned gains, training-track metadata and step 12,000. Its notebook refers to three training stages, but the stage scripts, configurations and histories needed to reconstruct them are absent. `historical_pretraining.json` records that inspection. This experiment is an explicit new replication protocol, not an exact reconstruction of the original training history.

Each root seed 81001–81010 generates disjoint sets of 8,192 training, 1,024 validation and 1,000 storage inputs using the current replay sampler: uniform track position, eight spatial units sampled without replacement with Gaussian position-dependent weights, and an independent uniform forty-of-160 sensory pattern. Whole input vectors are unique across splits; familiar positions can occur in every split.

The existing binary core trainer optimizes a bias-free encoder and decoder through graded sparsemoid activity with MSE/Adam, learning rate 0.001, batches of 128 and 192 epochs (12,288 updates). Encoder/output gains start at 5/1 and are learned through trainable logarithms. The final epoch is retained without early stopping; validation is evaluated afterwards. Associative memory is exactly zero during pretraining. The pilot used independent seed 81999 and is archived under `development_history/pilot/`.

Only after pretraining are the new projection and random associative memory constructed. Each CA3 row samples 48 distinct EC inputs. Initial memory uses independent Bernoulli draws with coactivity probability `(48/260)*(64/512) = 6/260`. Independent streams control data, pretraining, projection, memory, random instructions and two null controls.

Both storage conditions share the same frozen pretrained weights and learned gains, projection, original memory and ordered inputs within root seed. Random instructions have exactly 64 active CA1 neurons, matching the encoder's hard top-64 instruction. Storage uses the unchanged core rule, learning rate 0.8 and unit salience, with no reset between events. All stored patterns are probed after every event with plasticity frozen. The replication varies independently instantiated networks, not encoder initialization alone.

The probe uses the core batched forward path. Hard rank gaps at or below 0.001 and decoder preactivations close to zero are resolved with scalar core calls to preserve hard decisions near float32 ties. The pilot checks every probe against the scalar path; full runs check declared loads. The independent audit replays every storage update and all probes at saved loads 1, 100 and 1,000. This changes neither the plasticity equation nor its parameters.

## Archive and measurements

The delivered archive is `src/results/binary_replication/`.

- `config.json`, `provenance.json`, `historical_pretraining.json`: locked design, source/library metadata and recoverable historical information.
- `seed_<seed>/autoencoder.pt`: final pretrained state, loss curve and validation MSE, with zero associative memory.
- `seed_<seed>/initial.pt`: exact paired initial state after creating the projection and random memory.
- `seed_<seed>/inputs.npz`: all input splits, positions, assigned instructions, direct graded and binary reconstructions, loss curve, projection and initial memory.
- `seed_<seed>/arrays.npz`: full `cosine`, `alignment` and `exact` arrays with axes **condition, storage load, memory**; conditions are random and encoder. Future cosine/alignment entries are NaN; future exact flags are false. It also contains immediate outputs, null outputs/cosines, scalar fallback counts and associative states at declared loads.
- `complete.json` per network and `completion.json`: included networks, validation diagnostics, learned gains, timings and artifact hashes.
- `summary.json`, `source_data.csv`, `load_curves.csv`: independent-network estimates, individual values, paired intervals and load curves.
- `binary_replication.pdf/.png/.svg`: supplementary artwork.
- `audit.json`: independent core replay and summary checks, with raw artifact hashes.
- `protected_reference_sha256.json`: hashes verifying that the earlier experiment archives were preserved.

Direct graded reconstruction is a pretraining diagnostic, recorded with continuous and thresholded output. Direct hard-instruction reconstruction uses the same output threshold as recall. This distinguishes discretization error from errors in recovering the assigned instruction. Exact retrieval frequency, instruction alignment, immediate reconstruction and later interference are separate measurements.

Averages are formed within each network before estimating uncertainty across the ten root seeds. The 1,000 storage events and repeated retention probes are not independent networks. Age `a` averages the `1000-a` available probes within network before pooling network estimates. Figure bands are SEM; paired intervals use Student t with nine degrees of freedom.

## Outcome

All ten networks retrieved every immediate instruction exactly under both conditions. Mean immediate reconstruction was 0.270 for random and 0.787 for encoder-derived instructions, a paired difference of 0.518 (95% interval 0.516–0.519). Random reconstruction was close to its output-count-matched null. Direct graded reconstruction was near cosine one, while direct hard-instruction reconstruction was 0.787, identifying a loss introduced before associative recall. Further storage reduced alignment and encoder-instructed reconstruction. The new training protocol and its absolute scores remain distinct from the historical experiment; binary population-size dependence remains untested.
