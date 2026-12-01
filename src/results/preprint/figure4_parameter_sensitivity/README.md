# Figure 4 parameter sensitivity

One-at-a-time sweeps of alpha and beta_CA1 around the same reference vector
for both rules: fan-in 29, K_CA3 3, beta_CA3 170.6, beta_CA1 41.8, alpha 0.092.
Factors: 0.1, 0.25, 0.5, 1, 2, 4, 8. All points are actually evaluated;
no clipping or rule-specific optimization is applied.

Ten seeds (55001–55010), each with one shared frozen encoder, identical
chronological training laps (20 × 50 positions), CA3 wiring, and probe masks
for both rules and every parameter value. The CA1 population has 50 units
with K_CA1=5. Learning is frozen during probes. Six masks per modality remove
21 of 25 input units (84%). The target is the last stored lap; these are
same-track recall evaluations, not generalization to novel tracks.

Scores reuse the established preprint evaluator:
- Clean position accuracy: nearest-template MEC position decoding; chance .02.
- LEC-degraded recall score: mean of cue accuracy and MEC output–target cosine,
  averaged over masks. It is a composite, not an accuracy or percentage.
- Composite recall score: equal-weight mean of clean score, MEC-degraded score,
  and LEC-degraded score. Clean score averages full-output cosine, position
  accuracy, and cue accuracy. MEC-degraded score averages position and cue
  accuracy. These components have different chance baselines.

Bands are ±1 SEM over seeds after averaging masks within seed. The two rules
are paired, so overlapping bands are not a test of rule differences. This is
an exploratory sensitivity analysis, not a search for optima or an interaction
analysis. Source values and per-seed checkpoints are retained. The shared
reference candidate is evaluated once per rule/seed and reused in both sweeps.

Reproduce with:
`MPLCONFIGDIR=/tmp/kam-mpl .venv/kamvenv/bin/python src/experiments/figure4_parameter_sensitivity.py`

The displayed sensitivity figure now uses clean full-output cosine similarity
(`clean_fidelity`): row-wise cosine between recalled and target full EC vectors
(MEC + LEC), averaged over the 50 positions of the last stored lap. The raw
CSV retains all original metrics. No simulations were rerun for this change.
