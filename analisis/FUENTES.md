# Fuentes

Consultadas el 23 de diciembre de 2026. Solo se enviaron coordenadas y nombres de variables.

| Dato | Fuente | Uso |
|---|---|---|
| Radiación total, directa, difusa, visible y ultravioleta, horaria, 1° | [NASA POWER](https://power.larc.nasa.gov) (CERES SYN1deg) | Entrada. El ultravioleta solo se usa como contraste |
| Temperatura, vapor, ozono, presión, aerosoles | NASA POWER (MERRA-2) | Entrada |
| Viento a 10 m (`WS10M`, descargado el 2026-12-25) | NASA POWER (MERRA-2) | Su media nacional, llevada a 2 m, es el viento uniforme de referencia; el de cada celda es un caso de sensibilidad |
| Viento a 2 m (`WS2M`) | NASA POWER (MERRA-2) | Solo sensibilidad: es casi nulo en celdas con bosque |
| Irradiación y rendimiento, media 1999–2018 | [Global Solar Atlas](https://globalsolaratlas.info/download/paraguay), descarga oficial por país, CC BY 4.0 (ver nota) | Contraste |
| Irradiación diaria en 8 ciudades | ERA5 a través de [Open-Meteo](https://open-meteo.com) | Contraste |
| Vapor y aerosoles, aeropuerto de Asunción, 2021–2022 | [AERONET](https://aeronet.gsfc.nasa.gov), nivel 1.5 | Contraste. Su política recomienda contactar al investigador del sitio antes de publicar |
| Vidrio sódico-cálcico y agua | [refractiveindex.info](https://refractiveindex.info) (CC0): Rubin 1985 y Segelstein 1981, según Hale y Querry 1973 | Colector y nubes |
| Respuesta del silicio, AM1.5G, SPECTRL2 | pvlib 0.16.2 | Modelo |
| Coeficientes de PVSPEC2 v0.1.0 | [NRCan/pvspec2](https://github.com/NRCan/pvspec2), doi:10.5281/zenodo.24982028, BSD de 3 cláusulas (`LICENSE_PVSPEC2.md`) | Solo comparación de métodos |
| Frontera | Natural Earth, la misma del paper eólico | Dominio |
| Espectros globales horizontales (WISER, 300–1650 nm) y radiómetros BMS, todo 2023 (Golden, CO) | [NREL/NLR MIDC SRRL](https://midcdmz.nlr.gov/apps/sitehome.pl?site=BMS), API pública, consultada el 2026-12-26 (`download_ground.py`) | Solo comparación (`validate_ground.py`): el modelo no recibe el espectro medido |
| Radiación y atmósfera horaria de Golden, CO, 2023 | [NASA POWER](https://power.larc.nasa.gov) (CERES SYN1deg + MERRA-2) | Entrada del contraste en suelo |
| Espectros globales (EKO MS-711, 300–1100 nm), 10-2017 a 12-2018, Florianópolis | [Mantelli Neto et al. (2020)](https://doi.org/10.17632/s64cc8mskr.1), CC BY 4.0 («Free for academic purposes only» en la página); descarga manual del autor, 2026-12-26 | Solo comparación (`validate_second_site.py`); no se redistribuye |
| Radiación y atmósfera horaria de Florianópolis, 10-2017 a 12-2018 | [NASA POWER](https://power.larc.nasa.gov) | Entrada del segundo contraste |

**Nota sobre el atlas.** El ZIP oficial (GeoTIFF, versión de 2019) se bajó el 24-12-2026 y está en `datos/gsa/`; `prepare_atlas.py` calcula las medias por celda. Reemplaza a 565 puntos obtenidos con consultas automáticas, que las [condiciones de uso](https://globalsolaratlas.info/support/terms-of-use) no permiten. Esos puntos y su código se eliminaron.

No disponibles: PVGIS (fuera de servicio hasta el 4 de enero, según su página) y la biblioteca de respuestas espectrales de 12 módulos de Sandia/NREL (el enlace da error 404).
