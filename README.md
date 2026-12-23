# Spectral and Holographic Regularization — Reproducibility Code

Author: Dávid Nagy

This repository supports the critical narrative review *Spectral and Holographic Regularization: A Comparative Review of Mathematical and Physical Cutoffs in Quantum Field Theory and Quantum Cosmology*.

The code reproduces illustrative evaluations of standard/published analytical expressions, with independent numerical and algebraic checks:
- sharp spectral sums, Barnes G and zeta identities, proper-time and smooth logarithmic traces;
- subtraction-coordinate and seed-offset dependence;
- mass deformation on a fixed nonconstant scalar sector;
- normalized sphere Weyl-anomaly response, classical Euclidean AdS3 action, and radial-cell/circumference check;
- elementary RMS moment of the published 2022 electromagnetic FLRW state, the scaling from the 2023 preprint's entropy-saturation assumption, and the conditional HBMB sign test.

No observational or experimental data, fitted parameters, or new numerical cosmological WDW solution are included.

## Reproduce

Tested with Python 3.12.16 and the versions pinned in `requirements.txt`.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python benchmark.py
```

The program runs from any directory, regenerates `data/` and `figures/`, and exits nonzero if any assertion fails.

## Outputs

| File | Description |
|---|---|
| data/summary.json | Core checks and pass flags |
| data/spectral_benchmark.csv | Spectral sums and subtracted residuals |
| data/mass_deformation_slopes.csv | Illustration of operator dependence |
| data/scheme_reexpansion.csv | Cutoff-coordinate and seed-offset comparisons |
| data/ads_anomaly_checks.csv | Bulk action/counterterm and cell-capacity checks |
| data/flrw_and_hbmb_checks.json | Elementary moments, the preprint-prefactor audit and conditional HBMB sign test |
| figures/spectral_filters.pdf, .png | Sharp and exponential spectral weights |
| figures/determinant_comparison.pdf, .png | Finite residues and sharp-sum asymptotic checks |

The numerical prefactor audit addresses the accessible arXiv:2210.02629v3 equations; it does not assert that the published journal version retains those discrepancies. The HBMB sign test substitutes an alternative subtraction while keeping the effective response parameters unchanged; it does not invalidate the original subtraction identity or independently recompute the full inflationary dynamics.

## Key sources
- S. Jalalzadeh, Phys. Lett. B **833**, 137285 (2022), https://doi.org/10.1016/j.physletb.2022.137285
- S. Jalalzadeh, A. Mohammadi and D. Demir, Phys. Dark Universe **40**, 101227 (2023), https://doi.org/10.1016/j.dark.2023.101227; preprint: https://arxiv.org/abs/2210.02629v3
- D. Nagy, Quantum Rep. **8**, 85 (2026), https://doi.org/10.3390/quantum8030085
- M. Henningson and K. Skenderis, JHEP **07**, 023 (1998), https://doi.org/10.1088/1126-6708/1998/07/023
- D. V. Vassilevich, Phys. Rep. **388**, 279–360 (2003), https://doi.org/10.1016/j.physrep.2003.09.002

Code and generated outputs are released under the MIT license
