"""Mediciones de NREL/NLR SRRL (espectro WISER y radiómetros BMS) y NASA POWER para Golden, Colorado, 2023.

Todos los días del año, medias horarias en UTC. Reanudable: cada día se guarda en `--cache` y se une al final. Solo se envían fechas, la coordenada del sitio y nombres de variables.
Con `--check AAAAMMDD` descarga un único día en memoria y lo compara con los archivos ya guardados, sin escribir nada.
"""
import argparse, io, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests

HERE = Path(__file__).resolve().parent
LAT, LON = 39.7423, -105.1785
DATES = [f"{d:%Y%m%d}" for d in pd.date_range("2023-01-01", "2023-12-31")]
SRRL = "https://midcdmz.nlr.gov/apps/data_api.pl"
POWER = "https://power.larc.nasa.gov/api/temporal/hourly/point"
BMS = ["Year", "DOY", "MST", "Zenith Angle [degrees]", "Global CMP22 (vent/cor) [W/m^2]", "Direct CHP1-1 [W/m^2]",
       "Diffuse CM22-1 (vent/cor) [W/m^2]", "Diffuse 8-48 (vent) [W/m^2]", "Station Pressure [mBar]",
       "Tower Dry Bulb Temp [deg C]", "500nm Research AOD"]
RAD = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF",
       "ALLSKY_SFC_PAR_TOT", "CLRSKY_SFC_PAR_TOT", "ALLSKY_SFC_UVA", "ALLSKY_SRF_ALB", "CLOUD_OD"]
MET = ["T2M", "WS10M", "TQV", "AOD_55", "AOD_84", "PS", "TO3"]


def get(url, **p):
    for k in range(5):
        try:
            q = requests.get(url, params=p, timeout=300)
            if q.ok:
                return q.text
            print(url, q.status_code, q.text[:150], flush=True)
        except requests.RequestException as e:
            print(url, type(e).__name__, flush=True)
        time.sleep(5 * 2 ** k)
    raise RuntimeError(url)


def utc_hour(d):
    t = pd.to_datetime(d.Year.astype(int) * 1000 + d.DOY.astype(int), format="%Y%j")
    m = d.MST.astype(int)
    return (t + pd.to_timedelta(m // 100 * 60 + m % 100, "min") + pd.Timedelta(hours=7)).dt.floor("h")


def srrl_day(ymd):
    w = pd.read_csv(io.StringIO(get(SRRL, site="WISER", begin=ymd, end=ymd)))
    b = pd.read_csv(io.StringIO(get(SRRL, site="BMS", begin=ymd, end=ymd)), usecols=lambda c: c in BMS)
    w["utc_hr"], b["utc_hr"] = utc_hour(w), utc_hour(b)
    sc = [c for c in w.columns if "MS-7XX Spectra" in c]
    w = w[(w[sc] >= -.01).all(axis=1) & (w["Wavelength (start) [nm]"] == 290) & (w["Wavelength (end) [nm]"] == 1650)]
    hw = w.groupby("utc_hr")[sc].mean(); hw["n_wiser"] = w.groupby("utc_hr").size()
    hb = b.replace(-99999, np.nan).groupby("utc_hr").mean(numeric_only=True); hb["n_bms"] = b.groupby("utc_hr").size()
    return hw.join(hb, how="inner")


def cached(ymd, cache):
    """Un día; si la estación no tiene espectros válidos ese día, se anota y se devuelve None."""
    f, none = cache / f"{ymd}.parquet", cache / f"{ymd}.vacio"
    if none.exists():
        return None
    if not f.exists():
        try:
            d = srrl_day(ymd)
        except (KeyError, ValueError, AttributeError) as e:   # respuesta sin las columnas del espectro
            none.write_text(f"{type(e).__name__}: {e}"); print(ymd, "sin datos", type(e).__name__, flush=True); return None
        if d.empty:
            none.write_text("sin espectros válidos"); print(ymd, "sin espectros válidos", flush=True); return None
        t = f.with_suffix(".tmp"); d.astype("float32").to_parquet(t); t.rename(f)
    return pd.read_parquet(f)


def power(start, end, lat=LAT, lon=LON):
    fr = []
    for v in (RAD, MET):
        t = get(POWER, community="RE", longitude=lon, latitude=lat, format="CSV", start=start, end=end,
                parameters=",".join(v), **{"time-standard": "UTC"})
        d = pd.read_csv(io.StringIO(t.split("-END HEADER-")[1].lstrip())).replace(-999, np.nan)
        d.index = pd.to_datetime(d[["YEAR", "MO", "DY", "HR"]].rename(columns=dict(YEAR="year", MO="month", DY="day", HR="hour")))
        fr.append(d if not fr else d[v])
    return pd.concat(fr, axis=1).rename_axis("time")


def compare(new, old, name):
    c = [k for k in new.columns if k in old.columns]; i = new.index.intersection(old.index)
    a, b = new.loc[i, c].to_numpy(float), old.loc[i, c].to_numpy(float)
    print(f"{name}: {len(i)} horas, {len(c)} columnas, diferencia máxima {np.nanmax(np.abs(a - b)):.3g}, "
          f"huecos iguales {bool((np.isnan(a) == np.isnan(b)).all())}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--check"); a.add_argument("--cache", type=Path, default=HERE / "data/srrl_days"); a.add_argument("--skip-power", action="store_true"); a = a.parse_args(); D = HERE / "data"
    if a.check:
        compare(srrl_day(a.check), pd.read_parquet(D / "srrl_hourly_2023.parquet"), "SRRL")
        compare(power(a.check, a.check), pd.read_parquet(D / "golden_power_2023.parquet"), "POWER")
    else:
        a.cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(6) as ex:
            parts = [d for d in ex.map(lambda y: cached(y, a.cache), DATES) if d is not None]
        pd.concat(parts).sort_index().to_parquet(D / "srrl_hourly_2023.parquet"); print("días con datos:", len(parts), "de", len(DATES))
        if not a.skip_power:
            power("20230101", "20231231").to_parquet(D / "golden_power_2023.parquet")
