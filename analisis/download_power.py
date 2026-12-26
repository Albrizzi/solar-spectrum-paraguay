"""Descarga las series horarias de NASA POWER para las celdas de 1 grado que tocan Paraguay.

Solo se envían coordenadas de la malla y nombres de variables. Reanudable.
"""
import argparse, io, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
from shapely.geometry import box, shape

HERE = Path(__file__).resolve().parent
URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
SETS = {
    "rad": ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DNI",
            "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_PAR_TOT", "CLRSKY_SFC_PAR_TOT", "ALLSKY_SFC_UVA",
            "ALLSKY_SRF_ALB", "CLOUD_OD"],
    "met": ["T2M", "WS2M", "TQV", "AOD_55", "AOD_84", "PS", "TO3"],
    "ws10": ["WS10M"],   # viento a 10 m; WS2M es casi nulo en celdas con bosque
}


def grid():
    """Celdas CERES de 1 grado y fracción de cada una dentro de la frontera."""
    g = json.load(open(HERE / "data/paraguay.geojson"))
    geom = shape(g["features"][0]["geometry"] if "features" in g else g.get("geometry", g))
    rows = []
    for lat in np.arange(-28.5, -18, 1.0):
        for lon in np.arange(-63.5, -53, 1.0):
            b = box(lon - .5, lat - .5, lon + .5, lat + .5)
            f = geom.intersection(b).area / b.area
            if f > 0:
                rows.append((lat, lon, f, f * np.cos(np.radians(lat))))
    d = pd.DataFrame(rows, columns=["lat", "lon", "fraction", "weight"])
    d["weight"] /= d.weight.sum()
    d.insert(0, "cell", range(len(d)))
    return d


def fetch(args):
    r, kind, out, y0, y1 = args
    f = out / f"{int(r.cell):02d}_{kind}_{y0}.parquet"
    if f.exists():
        return f.name
    p = dict(community="RE", longitude=r.lon, latitude=r.lat, format="CSV", start=f"{y0}0101", end=f"{y1}1231",
             parameters=",".join(SETS[kind])) | {"time-standard": "UTC"}
    for k in range(5):
        try:
            q = requests.get(URL, params=p, timeout=300)
            if q.ok:
                break
            print(f.name, q.status_code, q.text[:300], flush=True)
            if q.status_code == 422:
                return f"FALLO {f.name}"
        except requests.RequestException as e:
            print(f.name, type(e).__name__, flush=True)
        time.sleep(5 * 2 ** k)
    else:
        return f"FALLO {f.name}"
    head, body = q.text.split("-END HEADER-")
    d = pd.read_csv(io.StringIO(body.lstrip()))
    t = pd.to_datetime(dict(year=d.YEAR, month=d.MO, day=d.DY, hour=d.HR))
    d = d[SETS[kind]].astype("float32").replace(-999, np.nan)
    d.insert(0, "time", t)
    tmp = f.with_suffix(".tmp"); d.to_parquet(tmp); tmp.rename(f)
    (out / "headers").mkdir(exist_ok=True); (out / "headers" / f"{f.stem}.txt").write_text(head)
    return f.name


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out", type=Path, default=HERE.parent / "datos/power")
    a.add_argument("--start", type=int, default=2001); a.add_argument("--end", type=int, default=2024)
    a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    g = grid(); g.to_csv(HERE / "data/grid.csv", index=False); print(len(g), "celdas", flush=True)
    # La API admite como máximo unos seis años de CSV horario por petición
    jobs = [(r, k, a.out, y, min(y + 5, a.end)) for y in range(a.start, a.end + 1, 6)
            for r in g.itertuples() for k in SETS]
    with ThreadPoolExecutor(5) as ex:   # POWER pide no pasar de cinco peticiones simultáneas
        for n in ex.map(fetch, jobs):
            print(n, flush=True)
    print("FIN", flush=True)
