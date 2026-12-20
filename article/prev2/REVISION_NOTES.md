## Notation alignment (2 December 2026)

The Methods now consistently use $\mathbf{x}_{\mathrm{EC}}$ for input, $\mathbf{x}_{\mathrm{ET}}=\mathbf{x}_{\mathrm{CA3}}$ for the CA3 eligibility trace, $\mathbf{x}_{\mathrm{IS}}$ for the CA1 instructive signal, and $\mathbf{x}_{\mathrm{CA1}}$ for the pre-write or recalled CA1 response. Both plasticity rules use $\Delta W_{ij}$; the error residual is $\epsilon_i=x_{\mathrm{IS},i}-x_{\mathrm{CA1},i}$. This is a notation change only: the binary update is algebraically identical to the former $W(t+1)$ form, and the graded equations still correspond to the same branches of the model. Figures 1, 2 and 4 and their SVG generators were aligned with these names. The manuscript PDF and figure exports were rebuilt and visually checked.

## Methods, narrative and figure revision (1 December 2026)

- Rewrote the abstract around the question of whether an accurately reactivated ensemble is readable downstream, followed by the experiments, findings and scope. Numerical estimates remain in Results.
- Expanded Methods with explicit pathway notation, binary initialization and checkpoint dependence, smooth-sparsity definitions, training/validation sample counts, checkpoint selection, paired probe and mask construction, search bounds and transforms, scoring, metric definitions and replication units.
- Replaced Figure 1 A–D with editable model schematics. Figure 1 now introduces instruction-gated plasticity and the retrieval circuit. Removed the old experimental-image inset and duplicated encoder diagram. Figure 2 A now explains encoder-guided writing and the instruction-free recall phase.
- Added `src/experiments/binary/compose_figures.py`; the reproduction command now assembles Figures 1 and 2 from regenerated data panels, including when using custom results. No archived result arrays or scientific model equations were changed.
- Fixed Figure 4B by reserving more left margin and removing the imported schematic's opaque canvas, which previously painted over its ylabel. Matched the CA3-key notation to Methods.
- Regenerated final SVG, PDF and PNG artwork, kept Figure 1 and its caption together, removed the obsolete Figure 2 crop, and updated reproduction documentation.

### Final assessment

The manuscript supports a coherent computational proof of concept: it separates CA1 retrieval fidelity from reconstruction through a fixed readout, uses a content-preserving permutation control, and examines interference, context changes and partial-input recall. The expanded methods make the experimental comparisons and their limits explicit. Its contribution is a quantified constraint on rapid storage under a fixed decoder; compatibility between a jointly trained encoder and decoder is expected by construction and is not itself a newly discovered learning mechanism.

The main scientific limitations remain one pretrained network in the binary experiment; no biological mechanism for creating encoder–decoder correspondence or directly computing the error residual; and an exchange assay that combines changed queries with intervening learning. Separately optimized retention regimes also change multiple parameters and have only three held-out seeds. These limits are now stated rather than disguised by broad claims. Independent binary pretraining replicates and a fixed-weight cue-exchange control would strengthen generality and causal interpretation. The historical binary pretraining is an archived input to reproduction, not a fully regenerated training history.

This version is suitable for coauthor review and submission preparation as a scoped computational study. A frozen environment and clean-checkout reproduction of a versioned release still need verification before claiming a complete reproducibility package. No new biological validation or additional simulation replicates were performed in this polishing pass.

Validation: full figure-generation command completed; all eight binary data panels were regenerated from archived tensors; the numerical summary retained the reported results; edited Python modules compiled; final SVG IDs and references resolved; the LaTeX build and visual page review were checked. The updated manuscript is 19 pages. The pre-existing numerical audit remains documented below.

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
