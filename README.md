Repository: https://github.com/iKiru-hub/kam (SSH: git@github.com:iKiru-hub/kam.git).

# One-shot CA3–CA1 binding supports reconstruction through a fixed readout in a hippocampal model

The [paper](article/main/main.pdf) is built from `article/main/`. The checkout and the companion bundle `ca1-reproduction-2026-12-19.tar.gz` contain the same active sources and saved data needed by the commands below. To verify an extracted bundle, run `shasum -a 256 -c SHA256SUMS` from its root.

## Start with the saved experiments

From the project root, install the pinned Python dependencies in a virtual environment. The reference environment is Python 3.14 on macOS ARM64. Figure assembly uses `rsvg-convert` from librsvg. The manuscript build uses `latexmk` with pdfLaTeX and BibTeX.

```sh
python3 -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install -r article/reproducibility/requirements-release.txt
python reproduce.py evaluate
python reproduce.py figures
python reproduce.py paper
```

`evaluate` writes `runs/evaluate/summary.json` with main-figure statistics and the independent binary and shared-parameter results. Position accuracy is keyed by the number of spatial units removed out of 25. `figures` regenerates the main figures, supplementary figures and supporting tables in `runs/figures/` from saved arrays and frozen states. For Figures 1 and 2, eight data panels are regenerated in `panels/` and combined with editable vector schematics. `paper` builds `runs/paper/main.pdf` with the archived artwork used in the manuscript. Font availability and renderer versions can affect layout.

## Rerun the simulations

```sh
python reproduce.py simulate binary
python reproduce.py simulate cue-exchange
python reproduce.py simulate exchange-events
python reproduce.py simulate track-map
python reproduce.py simulate dropout
python reproduce.py simulate sensitivity
python reproduce.py simulate retention --workers 4
python reproduce.py simulate binary-replication
python reproduce.py simulate population-size
python reproduce.py simulate retention-validation
python reproduce.py simulate ca1-ablation
python reproduce.py evaluate --results runs/results
python reproduce.py figures --results runs/results --out runs/rebuilt
python article/reproducibility/verify_results.py --figures runs/rebuilt
```

Alternatively, `python reproduce.py simulate all --workers 4` runs the full sequence from a fresh results directory. Use `--results PATH` to choose another destination. The binary simulation loads the pretrained encoder and decoder. It regenerates the projection, initial memory, four familiarization laps and test inputs from the recorded seeds. After simulation, it checks the starting weights, familiarized memory and every panel tensor for exact agreement with the supplied reference. Its output directory must be new. The sensitivity sweep reuses completed per-seed checkpoints. The full retention search evaluates 40 generations per rule and can take substantially longer than figure generation.

`verify_results.py` compares the regenerated arrays, parameter searches and figure tables against the archive. Its exact comparisons target the reference environment above.

| Experiment | Figure or analysis | Folder within the selected results directory |
|---|---|---|
| binary | Figures 1–2, field induction, replay and subsequent writes | binary |
| cue-exchange | Figure 3C/E and appendix permutation control | preprint/figure_2 |
| exchange-events | Figure 3D | preprint/remapping_dynamics |
| track-map | Figure 3B, 500-cell illustration | preprint/figure3_circular_heatmap |
| dropout | Figure 4C–E | preprint/figure_3 |
| sensitivity | Figure 4F | preprint/figure4_parameter_sensitivity |
| retention | Figure 4B, parameter selection and held-out evaluation | retention_evolution |
| binary-replication | Independent pretraining, exact retrieval and sequential recall | binary_replication |
| population-size | Graded storage at CA1 sizes 50, 100 and 200 | population_size |
| retention-validation | Shared parameter search and held-out replay audit | retention_validation |
| ca1-ablation | Held-out matched CA1 intervention and dose-response | ca1_ablation |

The [post-hoc controls](article/reproducibility/README.md) include commands for the binary reassignment, direct input baseline, split-overlap checks and frozen retention probes.

## Repository layout

- `src/core/` contains the graded model and its training utilities. The separate binary implementation for Figures 1–2 is in `src/core/binary/`.
- `src/experiments/` contains the simulations, evaluations and plotting code. The binary assays and panel exporters are grouped in `binary/`.
- `src/notebooks/` contains the manuscript walkthrough. `src/results/` holds the reference weights, configurations and simulation outputs.
- `figures/` contains the publication artwork and editable SVG sources. `article/` contains the manuscript and build instructions.
- `unused/` preserves the original collaborator handoff, historical workflows, notebooks, intermediate plots and superseded results. The active workflow runs independently of this archive.
