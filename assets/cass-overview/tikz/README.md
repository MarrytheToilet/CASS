# CASS · Figure 1

Run XeLaTeX in this folder. The default diagram is the graph used in the paper. The two other commands produce alternate views of panel (c). All geometry, labels, math, heatmaps and paths are native TikZ. The three documents have the same 229 mm by 93 mm bounding box as the original. Set the figure width to `\textwidth` when including the PDF.

```sh
xelatex -jobname=graph overview.tex
xelatex -jobname=paths '\def\showpaths{1}\input{overview.tex}'
xelatex -jobname=matrix '\def\showmatrix{1}\input{overview.tex}'
```

Headings use Comic Sans MS, labels use Georgia and formulas use TeX Gyre Pagella Math. The source includes fallbacks for machines without these fonts.

Panel (a) shows measured cosine similarities for the 32 tasks before and after projection. Panel (b) shows one of four leave-one-out checks on the capital-initial task (seed 20). The vector and matrix icons illustrate sparse coding. The five pink blocks below mark the actual shortlisted skills in library order. Panel (c) holds the last skill fixed while testing alternative first steps and the last skill alone. The solid arrows trace the selected path. The identical LLM stacks with snowflakes denote two calls to the same frozen model. The blue and pink arrows above the stacks show which skill steers each call.

The optional paths and matrix views of (c) show the recorded path scores. In the matrix, dots mark single skills. Other cells represent ordered pairs.

Edit `overview.tex` for the shared frame and panel (a), `encoding.tex` for (b), and `graph.tex`, `paths.tex`, or `matrix.tex` for (c). The last two versions share `pathrows.tex`. The serving example is in `inference.tex`. The numerical inputs in `measurements.tex` are included so no model or external graphics are needed.
