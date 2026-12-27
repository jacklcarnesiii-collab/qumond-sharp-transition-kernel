# Sharp-Transition QUMOND Interpolating Kernel for Galactic Dynamics

A phenomenological one-parameter quasi-linear MOND (QUMOND) interpolating kernel family:

    nu_p(y) = (1 - exp(-y^(2p)))^(-1/(4p)),   y = |grad(Phi_N)| / a_0

evaluated at p = 1.00 (nu(x_N) = (1 - exp(-x_N))^(-1/4), x_N = (g_N / a_0)^2) with a_0 = 1.15e-10 m/s^2 and zero per-galaxy dark matter halo parameters.

## Quick Verification
    python verify_all_benchmarks.py

## Interactive Browser Lab
    python -m streamlit run app.py

## Repository Contents
* `wavetime_model.py`: Core physical constants, QUMOND ellipticity ratio, and interpolating kernel `nu_p(y)`.
* `qumond_3d_pde.py`: Isolated zero-padded 3D Hockney-Eastwood Poisson PDE solver for wide binaries, Cassini Q2, and DF2.
* `blind_dsph_benchmark.py`: Out-of-sample 3D QUMOND benchmark across 10 Local Group dSphs and NGC 1052 UDGs.
* `sparc_sharpness_and_nuisance.py`: Raw-error SPARC sharpness scan and M/L + distance + inclination marginalization.
* `verify_all_benchmarks.py`: Automated 10-benchmark verification suite generating `outputs/master_scorecard.txt`.
* `generate_figures.py`: Reproducible rotation-curve figure generator (`outputs/sparc_qumond_showcase.png`).
* `app.py`: Interactive Streamlit dashboard.
* `Unified_WaveTime_Manuscript.tex`: Complete LaTeX manuscript with full bibliography.
