# Paper

ACL-style summary paper for the CS410 project. Source: `main.tex`; bibliography: `refs.bib`.

Build (TeX Live; `pdflatex`, `bibtex` and `latexmk` in `/Library/TeX/texbin` on macOS):

```sh
cd paper
PATH=/Library/TeX/texbin:$PATH latexmk -pdf main.tex   # -> main.pdf
latexmk -c                                             # remove auxiliary files
```

Style files `acl.sty` and `acl_natbib.bst` are unmodified copies from
https://github.com/acl-org/acl-style-files at commit `d5adc823ff0f80f98c80405ca0ab66c68e684409`.
Numbers not yet measured are marked with `\todo{...}` (rendered in red).
