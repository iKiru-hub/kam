BTSP COLLABORATOR PACKAGE — FINAL FIGURE 1 AND FIGURE 2
Snapshot: 30 November 2026

START WITH
  Manuscript/manuscript.pdf             Current 9-page Overleaf export.
  AI_REPRODUCTION_GUIDE.txt              Short panel map and reproduction steps.
  Code/Reproduce_Manuscript_Panels.ipynb  Runnable notebook for the eight plots.

CONTENTS
Manuscript/ contains the current PDF, complete Overleaf source and its original
downloaded ZIP. Import Overleaf_source.zip as a project using main.tex. Both full
figures use 95% width, with their long captions continued on the next page.

Illustrator/ contains the current editable Figue_1.ai and Figue_2.ai (original
filename spelling preserved). Plotted panels are embedded in these documents.

Figures/ contains the assembled Figure 1/2 PDFs used in the manuscript, previews,
and the final individual PNG/SVG/PDF panel exports. The assembled PDFs retain
vector artwork; raster images were exported at 300 dpi.

Data/ contains the final shared autoencoder, the exact starting state and familiar
CA3-to-CA1 matrix, the final plotted arrays, configurations and source provenance.
No full checkpoint history is needed to reproduce these panels.

Code/ contains the unchanged core model and Figure 1 exporter, the final Figure 2
exporter adapted only for portable file loading, a minimal replot command/notebook,
and an optional simulation rerun. Requirements and the validation environment are
recorded. Reference_notebooks/ preserves the three current original notebooks with
their saved outputs and the original experiment routines. Those reference copies
still refer to the broader research folder; use the new notebook/scripts to run
this self-contained package. The source notebooks include additional analyses
that were not selected for the final manuscript figures.

QUICK USE (FROM THIS FOLDER)
  python -m pip install -r Code/requirements.txt
  python Code/reproduce_panels.py

The eight plots are saved in Reproduced_panels/. For simulations from the saved
trained model, run Code/recompute_panel_data.py; see the AI guide for details.
Illustrator diagrams are already provided; the code regenerates only the plotted
panels. Original manuscript-matched figure exports remain in Figures/.

WHAT WAS REMOVED
The large intermediate checkpoint sequences, unused experiment results, legacy
KAMemory project, older Illustrator backups and broad historical exports have
been removed from this sharing package. The original working research folders
outside this package have not been changed. The model is not retrained by the
lean reproduction path; it uses the exact final trained model and saved starting
conditions. Full training/familiarization histories are intentionally omitted.

MANUSCRIPT STATUS
This is the current source snapshot. It retains the existing Overleaf error
"Missing number, treated as zero" at appendix.tex line 24 and an unresolved
albesa_gonzalez_2025 bibliography entry. Overleaf nevertheless produced the included
9-page PDF. There are also draft sections/placeholders. These were not revised
as part of packaging. Manuscript/ is the authoritative manuscript snapshot.

INTEGRITY
  python verify_package.py

MANIFEST.json lists SHA-256 hashes for the supplied files. Validation/ records
the checked simulation and regenerated image comparisons. PDF/SVG metadata may
vary when regenerated, and font/rendering differences can occur across platforms.
The source project was:
https://www.overleaf.com/project/6af55ee230de24d9c4e1b2d5
