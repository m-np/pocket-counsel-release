# Build: make (anonymous review PDF for ARR), make preprint (named PDF for arXiv), make pages
# (where the main text ends; limit 8). Needs TeX Live; acl.sty and acl_natbib.bst are in this folder
# (acl-org/acl-style-files, commit d5adc82).
main.pdf: main.tex refs.bib sections/*.tex tables/*.tex
	latexmk -pdf -interaction=nonstopmode main.tex

preprint.pdf: main.tex refs.bib sections/*.tex tables/*.tex
	latexmk -pdf -interaction=nonstopmode -jobname=preprint -pdflatex='pdflatex %O "\def\preprintmode{}\input{%S}"' main.tex

preprint: preprint.pdf

# The PDF shipped at the root of the public repo (scripts/export_public.py refuses a stale one).
release-pdf: preprint.pdf
	cp preprint.pdf ../pocket-counsel.pdf

pages: main.pdf
	@python3 -I -c "import re;a=open('main.aux').read();print('main text ends on page',re.search(r'newlabel\{endofmain\}\{\{[^}]*\}\{(\d+)\}',a).group(1),'(limit 8)')"

tables:
	cd .. && python3 -I scripts/paper_tables.py results/ext/summary.json paper/tables --t42 results/t42/summary.json --seeds results/m3/runs.jsonl --frontier results/frontier/summary.json --taxonomy results/errors/summary.json --abl results/abl/summary.json --hybrid results/hybrid/summary.json --baselines results/baselines/summary.json --reliability results/reliability/summary.json
	cd .. && python3 -I scripts/paper_appendix.py paper/tables
	cd .. && python3 -I scripts/paper_figures.py results/ext/summary.json results/t42/summary.json paper/figures --frontier results/frontier/summary.json

check-todo:
	@! grep -n -e '\\TODO{' -e '^\\nocite' main.tex sections/*.tex || (echo "TODO markers or draft nocite left"; exit 1)

# arXiv upload: named preprint, comments stripped (arXiv publishes the source), main.bbl included.
arxiv: preprint.pdf
	python3 -I ../scripts/paper_arxiv.py . arxiv_src
	cd arxiv_src && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && ! grep -E '^!|undefined' main.log
	rm -f arxiv.tar.gz && tar czf arxiv.tar.gz -C arxiv_src main.tex main.bbl refs.bib acl.sty acl_natbib.bst sections tables figures

clean:
	latexmk -C && latexmk -C -jobname=preprint && rm -rf main.bbl preprint.bbl arxiv.tar.gz arxiv_src

.PHONY: tables check-todo arxiv clean preprint pages release-pdf
