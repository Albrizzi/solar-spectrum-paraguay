# Code for "Joint spectral analysis of photovoltaic and thermal conversion of solar radiation in Paraguay, 2001-2024"

Python 3.12 with analisis/requirements-lock.txt (sympy is also needed for revision/adversarial_checks.py). The raw NASA POWER series (about 640 MB) are not included: download_power.py retrieves them and analisis/data/SHA256SUMS_power lists the hashes of the files used. AERONET measurements are not redistributed (download_contrast.py retrieves them). Lean 4 proofs are in analisis/lean. Comments are in Spanish.

Run from analisis/:

    python download_power.py
    python prepare_atlas.py        (needs the official Global Solar Atlas ZIP for Paraguay in ../datos/gsa/)
    python -m pytest -q tests
    python run_analysis.py --cache CACHE
    python analyse.py --cache CACHE
    python zones.py
    python wind_contrast.py --cache CACHE
    python sensitivity.py
    python verify_results.py
    python check_hypotheses.py
    python figures.py
    python build_article.py --no-compile   (writes the numbers of the manuscript to ../articulo/resultados.tex)

Data sources. NASA POWER (CERES SYN1deg and MERRA-2); Global Solar Atlas 2.0 (World Bank Group and Solargis, CC BY 4.0); ERA5 through Open-Meteo.com (CC BY 4.0); Natural Earth (public domain). The derived tables in this archive are computed from these sources.

Licence. The code is released under the MIT licence (LICENSE). Data obtained from third parties keep the terms of their providers, listed above.
