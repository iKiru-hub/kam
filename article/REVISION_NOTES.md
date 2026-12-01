# Literature revision (1 December 2026)

The manuscript now cites 33 works, adding 17 relevant studies to the previous 16-reference version. Seven entries were added to the bibliography and ten existing entries are now cited. This targeted review uses original experimental and computational studies, including work published in 2026.

- Semedo et al. (2019) motivates measuring an explicit downstream mapping alongside local population activity.
- Cai et al. (2016) and Robinson et al. (2020) connect CA1 ensemble allocation and selective reactivation to memory behaviour.
- Ziv et al. (2013), Climer et al. (2025), Rule et al. (2020), and Gallego et al. (2020) establish the relationship between changing representations, stable population structure, and decoder performance.
- Devalle et al. (2025) provides a close precedent for interpreting sequential storage as a source of representational change. The manuscript states that simulation time is measured in writes and has no calibration to days.
- Wu and Maass (2025), Spens and Burgess (2024), and Zheng et al. (2022) locate the reconstruction and error-driven learning assays within existing models. The revision identifies which pathway is fixed and which signal drives each comparison.
- Francioni et al. (2026) supplies evidence for neuron-specific dendritic teaching signals in retrosplenial cortex. Its relationship to the imposed CA1 residual is presented as a mechanistic question.
- Li et al. (2024), Bilash et al. (2023), and Jain et al. (2024) support the circuit and molecular mechanisms abstracted by the feedforward update.
- Hargreaves et al. (2005), Deshmukh and Knierim (2011), and Leutgeb et al. (2005) contextualize the input-channel simplification and the joint tuning-similarity and modulation measurements.

The 17-page PDF was rebuilt and visually checked. Figure placement and reference spacing were adjusted to avoid short overflow pages. The new claims are cited at their point of use in the Introduction and Discussion. Bibliographic metadata and supporting passages were checked against publisher pages, archived original articles, and PubMed records. Numerical results and model parameters are unchanged in this literature revision.

# Four-figure manuscript (30 November 2026)

The current manuscript builds from `article/maintex/main.tex`. Run the following from the repository root.

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error article/maintex/main.tex
cp article/maintex/main.pdf article/output/readout_compatible_ca1_preprint.pdf
```

The manuscript uses the four assembled PDFs in the top-level figure directories. The repository README documents the figure and simulation commands. The appendix retains the coordinate-relabeling control from the earlier manuscript. The September notes below describe a superseded figure set and build workflow.

# Readability and evidence revision (28 September 2026)

- Rewrote the abstract (approximately 230 words), Introduction, and Discussion
  to distinguish readout compatibility from information preservation, latent
  stability, recurrent completion, and a biological mechanism for compatibility.
- Added explicit positioning relative to Schapiro et al. (2017), Chandra et al.
  (2025), and Rule and O'Leary (2022), and incorporated Dorian et al. (2026).
  Checked these claims against primary publications or author-maintained sources.
  Corrected Chandra's final volume and page range.
- Clarified the remapping confound: scheduled-context probes change the query
  as well as the learning history. The two boundary summaries use separate
  random substreams, not identical trajectories.
- Corrected the search's nominal 85% dropout to its implemented 21/25 (84%),
  and specified clipping of the largest CA3 activity multiplier to 49.
- Documented the different two-cue and ten-cue template sparsities, the nominal
  independent-guess chance level, and permutation equivariance during learning.
- Found stale embedded sensitivity/load panels in the legacy Figure3.svg.
  Replaced them with current saved results as the new Figure 4; Figure 3 now
  contains degradation panels A-D only. Updated all manuscript references.
  Added a composition script and improved cell/legend legibility.
- Rechecked reported load means/SEMs and sensitivity extrema against saved
  numerical outputs. No simulations or scientific data were changed.

## Reproduction

Regenerate the cue-pair panel with plot_preprint_capacity in
src/experiments/preprint_multiple_cues.py, using the existing
results/preprint/multiple_cues/condition_data.csv, then run:

    MPLCONFIGDIR=/tmp/kam-mpl python3 src/experiments/compose_preprint_figures.py
    latexmk -cd -pdf -synctex=1 -interaction=nonstopmode -halt-on-error article/maintex/main.tex

The composition script retains only A-D from the legacy Figure3.svg and
recreates Figure 4 from current sensitivity arrays and the current load panel.
The legacy composite itself must not be exported as the manuscript figure.

## Items that prose revision cannot resolve

- Supply the verified author list/affiliations and a permanent code/data archive.
- Separate fixed-context learning effects from fixed-weight context switches
  before attributing the transition discontinuity specifically to plasticity.
- Add sparsity/dimensionality-matched key controls for claims about sparse wiring.
- Control total writes, vocabulary exposure, and template sparsity for stronger
  capacity comparisons; use an independent query/target task for broader
  cue-to-episode retrieval claims.
