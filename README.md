# Code for "Satellite-constrained hourly solar spectra for photovoltaic and thermal conversion: Formulation, ground validation and regional application"

Python 3.12 with analisis/requirements-lock.txt (sympy is also needed for revision/adversarial_checks.py). The raw NASA POWER series (about 640 MB) are not included: download_power.py retrieves them and analisis/data/SHA256SUMS_power lists the hashes of the files used. AERONET measurements are not redistributed (download_contrast.py retrieves them). Lean 4 proofs are in analisis/lean. Comments are in Spanish.

Run from analisis/:

    python download_power.py
    python prepare_atlas.py        (needs the official Global Solar Atlas ZIP for Paraguay in ../datos/gsa/)
    python -m pytest -q tests
    python run_analysis.py --cache CACHE
    python analyse.py --cache CACHE
    python download_ground.py      (ground spectra and POWER data for Golden, Colorado; --check YYYYMMDD compares one day)
    python validate_ground.py      (comparison with the ground spectra, which the model does not use)
    python revision/pvspec2_bias_check.py   (mean difference and scatter of the model and of PVSPEC2)
    python validate_second_site.py --raw FOLDER   (Florianopolis, Brazil; download the dataset by hand from doi:10.17632/s64cc8mskr.1)
    python technology_range.py     (regional spectral factors without and with the correction)
    python wavelength_weighted.py  (weighted correction learned at Golden, tested at Florianopolis, not adopted)
    python zones.py
    python wind_contrast.py --cache CACHE
    python sensitivity.py
    python verify_results.py
    python check_hypotheses.py
    python figures.py
    python build_article.py --no-compile   (writes the numbers of the manuscript to ../articulo/resultados.tex)

The SRRL measurements are not redistributed (download_ground.py retrieves them), nor are the spectra of the Federal University of Santa Catarina.

Data sources. NREL/NLR SRRL Baseline Measurement System (doi:10.5439/1052221); Mantelli Neto, Martins, Assis da Silva and Ruether (2020), spectra of Florianopolis (doi:10.17632/s64cc8mskr.1); NASA POWER (CERES SYN1deg and MERRA-2); Global Solar Atlas 2.0 (World Bank Group and Solargis, CC BY 4.0); ERA5 through Open-Meteo.com (CC BY 4.0); Natural Earth (public domain). The derived tables in this archive are computed from these sources.

Licence. The code is released under the MIT licence (LICENSE), except the PVSPEC2 coefficients in validate_ground.py (S. Pelland, doi:10.5281/zenodo.24982028; BSD 3-clause, analisis/LICENSE_PVSPEC2.md). Data obtained from third parties keep the terms of their providers, listed above.
