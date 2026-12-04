Repository: https://github.com/iKiru-hub/kam (SSH: git@github.com:iKiru-hub/kam.git).

# Rapid CA1 plasticity and downstream readout

The four publication figures are in `figures/figure1plots` through `figures/figure4plots`. The paper is in `article/output/readout_compatible_ca1_preprint.pdf`.

## Start with the saved experiments

From the repository root, install the Python dependencies in a virtual environment. Figure assembly also uses the system executable `rsvg-convert` from librsvg to export assembled SVGs as PNG and PDF.

```sh
python3 -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install -r requirements.txt
python reproduce.py evaluate
python reproduce.py figures
```

`evaluate` prints numerical summaries for all four figures and writes `runs/evaluate/summary.json`. Position accuracy is keyed by the number of spatial units removed (out of 25). `figures` writes SVG, PDF and PNG files to `runs/figures/`. All four figures are assembled programmatically. For Figures 1 and 2, eight data panels are regenerated in `panels/` and combined with editable vector schematics by `src/experiments/binary/compose_figures.py`. Custom result directories use the same composition pipeline, so the finished figures reflect those results. Font availability and renderer versions can affect layout. For an interactive walkthrough, open `src/notebooks/manuscript.ipynb` in a notebook kernel with these dependencies.

## Rerun the simulations

```sh
python reproduce.py simulate binary
python reproduce.py simulate cue-exchange
python reproduce.py simulate exchange-events
python reproduce.py simulate track-map
python reproduce.py simulate dropout
python reproduce.py simulate sensitivity
python reproduce.py simulate retention --workers 4
python reproduce.py evaluate --results runs/results
python reproduce.py figures --results runs/results --out runs/rebuilt
```

Alternatively, `python reproduce.py simulate all --workers 4` runs the full sequence from a fresh results directory. Use `--results PATH` to choose another destination. The binary simulation loads the pretrained encoder and decoder. It regenerates the projection, initial memory, four familiarization laps and test inputs from the recorded seeds. After simulation, it checks the starting weights, familiarized memory and every panel tensor for exact agreement with the supplied reference. Its output directory must be new. The sensitivity sweep reuses completed per-seed checkpoints. The full retention search evaluates 40 generations per rule and can take substantially longer than figure generation.

| Experiment | Figure or analysis | Folder within the selected results directory |
|---|---|---|
| binary | Figures 1–2, field induction, replay and subsequent writes | binary |
| cue-exchange | Figure 3C/E and appendix permutation control | preprint/figure_2 |
| exchange-events | Figure 3D | preprint/remapping_dynamics |
| track-map | Figure 3B, 500-cell illustration | preprint/figure3_circular_heatmap |
| dropout | Figure 4C–E | preprint/figure_3 |
| sensitivity | Figure 4F | preprint/figure4_parameter_sensitivity |
| retention | Figure 4B, parameter selection and held-out evaluation | retention_evolution |

## Repository layout

- `src/core/` contains the graded model and its training utilities. The separate binary implementation for Figures 1–2 is in `src/core/binary/`.
- `src/experiments/` contains the simulations, evaluations and plotting code. The binary assays and panel exporters are grouped in `binary/`.
- `src/notebooks/` contains the manuscript walkthrough. `src/results/` holds the reference weights, configurations and simulation outputs.
- `figures/` contains the publication artwork and editable SVG sources. `article/` contains the manuscript and build instructions.
- `unused/` preserves the original collaborator handoff, historical workflows, notebooks, intermediate plots and superseded results. The active workflow runs independently of this archive.
