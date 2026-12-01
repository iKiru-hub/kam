# Capacity and recency experiment

From the repository root:

```sh
python3 src/experiments/accuracy_capacity.py
```

The output is `src/results/preprint/accuracy_capacity/accuracy_capacity.png`
(also SVG). Each model has the reference's session-by-pattern heatmap and
age-aligned curves for patterns 0, 5, …, 30. Curves are means across seeds;
shading is ±1 SEM. Purple above the diagonal means not yet learned.

The default compares `base` and `err2` using the existing core MTL model and
shared reference parameters from `preprint_common.py`. Each seed trains a
frozen autoencoder on 2,000 unique sparse binary patterns and validates on 250
others. The 200 memory patterns are disjoint from both sets. The encoder,
decoder, memory patterns and CA3 wiring are paired across plasticity rules.
Every new memory is written once. After each write, learning is paused and
all memories seen so far are probed. The memory is never reset between writes.

Recall quality follows the existing `cosine_criterion`: `(cosine - 0.2)/0.8`.
It is a similarity score, not the fraction of correctly classified trials.
The figure displays 0–1, while negative values remain intact in saved data.
This recreates the reference's protocol and layout; identical curves are not
expected for different models or parameters.

Artifacts include raw cosine and quality matrices (rule × seed × session ×
pattern), memory inputs, AE validation MSE, seeds, the full configuration,
and a tidy CSV. Future entries are NaN. `summary.json` reports, per seed:

- Maximum and final number of memories at or above the quality threshold.
- Largest learned prefix whose mean quality meets the threshold (0 if none).
- Final mean quality of the newest ten minus the oldest ten memories.

These are operational capacity measures at the chosen threshold, not a
theoretical capacity bound. Defaults use 0.8 and three seeds; more seeds are
appropriate for a precise comparison. A positive newest-minus-oldest score
indicates recency. The current three-seed run gives 0.325 for `base` and 0.407
for `err2`, averaged over seeds.

Useful options:

```sh
python3 src/experiments/accuracy_capacity.py --quick --output /tmp/accuracy-smoke
python3 src/experiments/accuracy_capacity.py --parameter-mode evolved --output src/results/preprint/accuracy_capacity_evolved
python3 src/experiments/accuracy_capacity.py --patterns 400 --seeds 51001 51002 51003 51004 51005 --threshold 0.7
```

`--rules` also accepts the other plasticity equations in `core.models.MTL`.
Evolved mode loads rule-specific saved parameters when available, following
the existing preprint helper's fallback behavior. Reference mode isolates
the update equation by keeping numerical parameters shared across rules.
