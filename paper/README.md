# Hachimitsu Mahjong Technical Paper (LaTeX Source & PDF)

This directory contains the publication-grade English LaTeX manuscript and compiled PDF documenting the complete evolution of `Hachimitsu Mahjong` from initial commit (`2026-11-26`) to the cross-platform dual-engine `v0.2.0+` release (`2026-12-19`).

## Contents

- `main.tex`: Complete English LaTeX source (`article`, compatible with `pdflatex`, `xelatex`, and `tectonic`; 10 sections + Appendix A, 5 native vector TikZ/PGFPlots figures, 2 formal algorithms, 11 `booktabs`/`tabularx` tables).
- `references.bib`: 24 verified BibTeX references cited throughout the paper.
- `main.pdf`: Compiled PDF output.
- `build.ps1` / `Makefile`: Build scripts for Windows, Linux, and macOS.

## Building

```bash
# Using Tectonic (single-command multi-pass + BibTeX)
cd paper && tectonic main.tex

# Or using standard TeX Live / MiKTeX (pdflatex + bibtex)
cd paper && make
```

```powershell
# Windows PowerShell
.\paper\build.ps1
```
