# Held-out CA1 ablation

Tests whether spatially stable and cue-sensitive units make different contributions to the fixed downstream decoder of the graded reference track model after cue-swap training with the instruction-driven rule. Synapses remain frozen during the intervention.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.ca1_ablation.run pilot
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.ca1_ablation.run full
```

Install the project's Python requirements plus SciPy. Outputs default to `media/ca1_ablation/revised/`; use `--out` for a fresh destination. The initial two-seed feasibility pilot and protocol are preserved under `media/ca1_ablation/initial_pilot/`. It had low exact-position decoding in one seed, a failed aggregate activity match in one seed, and ceiling cue accuracy. The revised protocol was locked before a fresh pilot (51996–51997). All 20 analysis seeds (51001–51020) are separate from both pilots.

Calibration and test each use 16 fresh laps per context, with matched draws across cue assignments and disjoint streams between splits. Complete laps are checked for exact overlap with each other and training/validation. Individual EC rows can recur in this familiar track distribution. Frozen weights and unmodified fixed-decoder outputs are checked against the core model.

Mean-centred cross-context tuning similarity and mean-normalized absolute context modulation rank cells toward stable or sensitive tuning. Among cells with average calibration activity at least 0.02, a pair is admissible when its stable cell has higher spatial similarity and lower normalized cue modulation than its sensitive partner. The experiment selects eight disjoint pairs to maximize rank separation under aggregate activity and tuning constraints. An earlier version used opposite halves of the ranking and stopped at a calibration-only matching failure on 51001, before evaluating any analysis-seed ablation scores. The earlier pilot and protocol are preserved under `media/ca1_ablation/matching_feasibility/`. The final calibration rule was rechecked on the two revised pilot seeds. Pair gaps are capped at 25%, and group gaps at 10% on calibration. Each intervention replaces the selected cells' activity by their calibration means. The 64 mixed controls choose one member per matched pair, with complementary draws.

The primary position endpoint is circular error in track bins after matching the decoder's spatial output to mean EC templates from calibration. The primary cue endpoint is correct-minus-other cosine margin under the decoder's existing cue templates, averaged equally across the four context × site strata on confirmed cue presentations. Exact accuracy is secondary for both tasks. These endpoints distinguish near misses and changes in cue evidence that do not cross the classification boundary.

The revised pilot requires intact mean circular error no higher than 10 bins (uniform guess gives 12.5), cue margin at least 0.20, aggregate activity gap no higher than 10% on calibration and 15% on test, and calibration group differences of at least 0.20 for tuning stability and 0.05 for relative cue modulation. Full analysis requires a passing pilot and matching source/configuration hashes. It keeps all 20 seeds, flags any failed checks, and tests two paired directions declared before the fresh pilot: whether stable ablation causes more spatial error, and whether sensitive ablation causes a larger cue-margin loss. One-sided paired tests use Holm correction across the two directions and results include pointwise two-sided 95% t intervals. The pilot has no inferential p-values.

The analysis saves per-seed arrays/metrics, a result table, and PNG/PDF plots. The test can identify selective functional contributions under these conditions but cannot show that the plasticity rule created the tuning differences.

## Exploratory dose-response plot

Run `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m experiments.ca1_ablation.plot_dose` after the full analysis to regenerate the [dose-response plot and its data](../../../media/ca1_ablation/revised/dose). This leaves the locked experiment intact. The nine doses span 0–100% of each eight-cell group in 12.5-point steps. Partial doses average over 48 nested subset draws per network. Mixed interventions average paired complementary allocations, balancing position-stable and cue-sensitive membership even for odd numbers of cells. The figure shows pointwise 95% network-level intervals, displayed within the possible range of each metric. The summary CSV preserves the untruncated intervals. The dotted lines show intact scores.
