# Paper (IEEE conference format, IEEEtran)

Target: arXiv (2026-12-08), then IJCNN 2027. Check the IJCNN page limit before trimming.

- `main.tex` inputs one file per section from `sections/`. Each section file holds the
  outline questions as `%` comments and a red `\TODO{}` marker. Mandar writes all text.
- `tables/` is generated: `make tables` runs `scripts/paper_tables.py` on
  `results/m4/summary.json`. Do not type numbers into the text by hand; take them from the
  generated tables or from results files.
- `figures/`: plots as PDF.
- `refs.bib`: entries marked RECALLED must be checked against the source before citing.
- Build: `make` (TeX Live with latexmk) or upload the folder to Overleaf.
  `make check-todo` lists placeholders left. `make arxiv` packs the arXiv upload.
