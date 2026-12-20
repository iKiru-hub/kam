# Fixed-parameter CA1 population-size robustness

This is the completed graded addition specified in `notes/manuscript_strengthening_plan.md`. It compares instruction-driven (`base`) and error-driven (`err2`) plasticity at CA1 sizes 50/100/200, with target counts 5/10/20. EC and CA3 remain at 50 units. The nominal CA1 target fraction is 10%; sparsemoid does not enforce an exact nonzero count. No size-specific or rule-specific optimization is performed.

## Run and verify

From the repository root with its Python dependencies installed:

```sh
# Independent pilot, reduced training and storage horizon:
PYTHONPATH=src python -m experiments.population_size.run --pilot
# Full experiment into a separate directory:
python reproduce.py simulate population-size --results runs/size-replication
# Replot the completed archive, without training:
PYTHONPATH=src python -m experiments.population_size.run --plot-only \
  --output src/results/population_size --figure-output runs/size-figure
# Protocol tests, including actual core-equation limiting cases:
PYTHONPATH=src python -m unittest discover -s src/experiments/population_size -v
# Independent validation of all saved pretrained states and final recalls:
PYTHONPATH=src python -m experiments.population_size.audit
```

The fixed design is `config.json`. It records the ten root seeds, sizes, streams, training budget, parameters and summary convention before simulation. A shape/timing pilot used seed 63999, 16 epochs and 20 storage patterns at all three sizes. The full run used seeds 63001–63010, 256 epochs and 200 storage patterns. Full training and evaluation took about 2.1, 2.7 and 4.0 seconds per network at sizes 50, 100 and 200 on the recorded host, excluding aggregate plotting. These timings are descriptive and hardware dependent.

The implementation resumes completed network artifacts only when configuration and simulation-source hashes match. To change the design or implementation, choose a fresh output directory. `--config PATH` accepts another explicit configuration; the published summary uses exactly the supplied ten-replicate design. Student t intervals are emitted for ten-network summaries; other budgets retain their mean and SEM without using a cutoff for the wrong degrees of freedom.

## Controls and measurements

Each root seed generates unique, disjoint 2,000/250/200 training, validation and storage splits, with five active EC units per pattern. Data and the EC–CA3 projection are reused across sizes. Separate deterministic streams control data, pretraining and projection. The memory stream is recorded but consumes no draws because the graded reference memory starts at zero; there are no random instructions in this assay. Each size has its own bias-free encoder–decoder, trained with the existing MSE/Adam trainer and the final-epoch selection procedure. Minibatches are shuffled; no early stopping is applied.

Within size and seed, both rules start from the identical frozen encoder–decoder, projection and zero memory. The shared reference associative settings are 29 EC inputs per CA3 neuron, CA3 target count 3, CA3 gain 170.6, CA1 recall gain 41.8 and learning rate 0.092. Only the update rule differs. Encoder/output gains are both 25, and the encoder rank count scales with CA1 size. The shared training helper now accepts `autoencoder.latent_active` separately from the input active count, preserving all existing defaults.

After storing each pattern once, frozen probes assess all patterns stored so far. The batched probe uses the same sparsemoid and sigmoid pathways as the core model. Tests check its agreement with scalar probes at zero and learned weights for all three rectangular architectures. Every checkpoint checks that all model weights remain unchanged by probing.

Direct reconstruction uses the original graded instruction and the same decoder output processing. Immediate recall is the diagonal of the recall matrix; later recall is its lower triangle. Primary curves average reconstruction cosine over stored memories at each load within network, then across networks. The paired scalar summary gives each of the 200 loads equal weight; pooling all pattern–checkpoint observations would instead overweight late loads. Threshold counts at cosine 0.96 are secondary. They are counts of high directional similarity, not percentages of correctly reconstructed units.

## Saved artifacts

The completed archive is `src/results/population_size/`, separate from the historical experiments.

- `config.json`, `provenance.json`, `timing.json`: design, runtime/library versions, simulation-source hashes and per-network timings.
- `ca1_<size>/seed_<seed>/autoencoder.pt`: frozen encoder and decoder state dictionary.
- `ca1_<size>/seed_<seed>/arrays.npz`: `cosine`, `alignment` and `mse` have axes **rule, storage load, memory**; future memories are NaN. Rules are ordered `base`, `err2`. `direct_cosine` and `direct_mse` have one value per storage pattern; `direct_output` and `instructions` preserve the baseline. The archive also contains all three input splits, projection, zero initial memory, final memories for both rules and validation MSE.
- `source_data.csv`: one row per size, seed, rule and load, after averaging repeated memory probes within network.
- `summary.json`: direct, immediate, final and load-averaged reconstruction, alignment, MSE, high-fidelity counts, and paired differences with network-level uncertainty.
- `population_size_robustness.pdf`, `.png`, `.svg`: supplementary figure. Bands are SEM across ten networks; panel F uses paired Student t intervals and individual network differences.
- `audit.json`: independent replay/summary checks and SHA-256 hashes of all raw arrays and pretrained states.

The audit checks data/projection pairing across sizes, split uniqueness, target counts, matrix shapes, NaN placement, zero initial memories, direct decoding from saved pretrained weights, first-event recall through the scalar core model, final recalls from saved associative weights, alignment/MSE and independently reduced paired means/intervals. Thirty networks yield sixty rule conditions and 1,206,000 stored-pattern/checkpoint observations, which are repeated observations within networks.

## Interpretation

All three sizes show an early instruction-driven advantage and a later error-driven advantage. The mean paired differences across all loads are 0.0146, 0.0381 and 0.0447 (95% intervals 0.0051–0.0241, 0.0228–0.0534 and 0.0320–0.0573). Eight of ten differences are positive at size 50, and all ten at each larger size. Direct reconstruction stays near cosine one. High-fidelity counts remain far below those of the separately optimized regimes shown in the manuscript retention heatmaps.

The tested relationship is therefore load dependent. The sweep changes plastic connection count, code space and encoder–decoder parameter count together; it does not isolate a pure neuron-count effect. It does not test binary exact-retrieval robustness or establish a capacity law. Matched numerical parameters also do not isolate the residual's effect, since the update rules differ in presynaptic gating and potentiation/depression structure. The analytical comparison and its limits are in Appendix B of the manuscript.
