# Development selection and independent validation of a shared retention regime

This assay implements Addition B of `notes/followup_validation_plan.md`. It preserves the completed reference size sweep and separately optimized historical regimes. One new common associative parameter vector is selected at CA1 size 50 and transferred unchanged to sizes 50/100/200.

## Reproduce

```sh
# Full search, held-out evaluation, summary, figure and archive replay:
python reproduce.py simulate retention-validation --results runs/followup-reproduction
# Independent timing/shape pilot:
PYTHONPATH=src python -m experiments.retention_validation.run --stage pilot --output runs/retention-validation-pilot
# Explicit stages if preferred:
PYTHONPATH=src python -m experiments.retention_validation.run --stage search --output runs/retention-validation
PYTHONPATH=src python -m experiments.retention_validation.run --stage evaluate --output runs/retention-validation
# Replot the delivered arrays:
PYTHONPATH=src python -m experiments.retention_validation.report \
  --output src/results/retention_validation --figure-output runs/retention-validation-figure
# Independently audit selection, replay and summaries:
PYTHONPATH=src python -m experiments.retention_validation.audit
PYTHONPATH=src python -m unittest experiments.test_followup_validation -v
```

The locked design is `config.json`. Development seeds 82001–82005, test seeds 83001–83010 and pilot seed 82999 are disjoint and exclude the inspected reference-sweep seeds. Each size/root seed has disjoint 2,000/250/200 training/validation/storage patterns. Encoder training, gains, nominal CA1 fraction and plasticity equations are unchanged. Each encoder is trained once, then frozen across candidates or test conditions. Input splits are shared across sizes within root seed.

## Selection

At CA1 size 50, 40 generations of 18 CMA-ES candidates use the same five development networks under both rules. The reference incumbent is also evaluated, giving 721 candidate evaluations. The five bounded parameters are EC inputs per CA3 neuron (1–50), CA3 target count (1–20), CA3 gain (5–400), CA1 recall gain (5–200) and learning rate (0.001–0.8). Proposals use logarithmic coordinates, rounding count parameters and penalizing latent bound violations in optimizer ranking. Incumbent replacement uses strictly greater unpenalized objective.

The symmetric objective is `C + 0.25 T`. `C` counts all cosine ≥0.96 recalls across both rules, five development networks and checkpoints 20,30,…,200. `T` averages `clip(((cosine-0.2)/0.8-0.90)/0.05, 0, 1)` over exactly those probes. One strict success outweighs the full tie-breaker range. This affine quality is a scoring convention, not a universal chance correction. Per-rule outcomes remain visible alongside the aggregate; a symmetric objective does not imply equal benefit.

The final selected vector is one EC afferent per CA3 neuron, CA3 target count one, CA3 gain approximately 400, CA1 recall gain 13.884257902361531 and learning rate 0.8. The original reference remains 29,3,170.6,41.8,0.092. Selection produced 7,986 strict development recalls (133 instruction-driven, 7,853 error-driven), versus 138 for reference. It is the best found within the declared budget, not a proven global optimum.

`selected.json` is written and hashed before `test_opened.json` is created and before test pretraining. The saved design/history hashes and file chronology enforce this separation. Ten new test networks at each size compare reference/base, reference/err2, selected/base and selected/err2. The same pretrained network, inputs and zero memory are shared across these conditions. A common derived projection seed pairs rules within configuration; changing fan-in changes the projection between regimes.

## Development history

The shape/timing pilot retained the full 256-epoch training budget and checked all three sizes. A protocol test found that `exp(log(bound))` could fall just below a lower bound through roundoff. Exact numerical clipping was added before final selection and the pilot repeated; the declared bounds and experimental design did not change. Both pilots, their data/checkpoints/configurations, and a hash-verified snapshot of the first implementation are retained under `development_history/`. No final outcomes were used in this correction. The full search budget was retained after timing.

## Archive

The delivered archive is `src/results/retention_validation/`.

- `config.json`, `provenance.json`: declared design, versions and simulation-source hashes.
- `history.json`, `progress.json`, `selected.json`, `test_opened.json`: candidate results and the frozen selection/test link.
- `development/ca1_50/seed_<seed>/`: five development encoders and full reference/selected evaluation arrays.
- `test/ca1_<size>/seed_<seed>/`: ten independent test encoders per size, inputs and full four-condition measurements.
- Each network has `autoencoder.pt`, `inputs.npz`, `pretraining.json`, `arrays.npz` and `evaluation.json`. Arrays include cosine, alignment and MSE with axes **condition, storage load, memory**, plus actual projections and initial/final/intermediate associative states. Future measurements are NaN. Conditions are reference/base, reference/err2, selected/base, selected/err2.
- `summary.json`, `source_data.csv`: direct/immediate/continuous reconstruction, MSE, final and checkpoint threshold counts, all individual values and both requested paired comparisons.
- `retention_validation.pdf/.png/.svg`: reference and selected curves for strict counts, continuous cosine and MSE across all three sizes.
- `audit.json`: complete selection-history checks, independent replay, network-level summary/interval checks, numerical sensitivity and raw artifact hashes.
- `protected_reference_sha256.json`: preservation hashes for earlier archives.

The primary count averages the 19 checkpoint counts within network, then estimates uncertainty across networks. It is not a percentage of correct units. Continuous load-average summaries give equal weight to all 200 within-load mean scores. Paired comparisons subtract selected minus reference within rule, and error minus instruction within regime. The ten-network intervals are Student t intervals with nine degrees of freedom and are pointwise, not simultaneous bounds.

The audit replays all storage updates and every graded probe at the 19 objective checkpoints plus the first event through scalar core calls. All saved weights match exactly. Scalar/batch cosine differences are below 6e-6. One float32 threshold-edge decision differs among 292,740 comparisons: selected error-driven, size 100, seed 83006, load 70. Its group checkpoint-mean effect is 0.005263 memories. The declared batched float32 measurements are retained and this sensitivity is documented in the supplementary Methods; no threshold or final settings were changed.

## Outcome and limits

The selected regime transfers large strict-retention gains for error-driven learning: mean checkpoint counts increase from 1.17 to 85.27 at size 50, 3.36 to 69.46 at size 100, and 7.24 to 73.65 at size 200. Instruction-driven gains are small; its mean reconstruction cosine decreases at every size and MSE changes with size. At size 200, its final-count paired interval spans zero. All ten test networks are retained.

The experiment therefore validates an additional shared regime while preserving the original reference trade-off. It neither finds each rule's optimum nor isolates a residual-specific mechanism, since their update structures differ as well. Absolute retention depends on CA1 size despite using the same vector. No size, threshold, horizon, encoder setting or plasticity equation was adapted after opening the final test outcomes.
