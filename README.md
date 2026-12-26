# Simple bipartite cycles strongly separate sparse spiked Wishart models above the spectral transition

Zenodo: [doi:10.5281/zenodo.24716662](https://doi.org/10.5281/zenodo.24716662) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
We prove that the ordered sum $C_\ell$ of simple bipartite $2\ell$-cycles strongly separates the binomial sparse-Rademacher spiked Wishart model from standard Gaussian noise whenever $n / N \to \gamma \in (0, \infty)$, $k \to \infty$ with $k \le n$, and $\beta > \sqrt{\gamma}$. Choosing $\ell = \max\{2, \lfloor \sqrt{\log \min(k, N)} \rfloor\}$ achieves strong separation at degree $2\ell = O(\sqrt{\log n})$ (in particular $O(\log n)$), with an unconditional finite-sample planted-variance bound controlling all overlap contractions and random support fluctuations. We also establish an exact support-variance identity proving relative variance at least $\ell^2(1 - k/n)/k$ and proving impossibility of strong separation when $k$ stays bounded.

## Repository Contents
- `main.tex` / [`main.pdf`](main.pdf) — Complete manuscript with full proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_bipartite_cycle_snr.pdf`, `fig2_planted_variance_decomposition.pdf`, `fig3_finite_sample_and_audit.pdf`).
- `explore.py` — Exact rational common-noise edge expansion and conditional-Wick verification across small models and cycle patterns.
- `independent_audit.py` — Independent symbolic columnwise Isserlis/Wick audit across all 44886 pattern pairs ($\ell = 2, 3, 4$, 209760 contractions), 540 parameter grid cases, and 102 exact binomial support-variance tests.

## Reproducibility
```bash
python explore.py
python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
