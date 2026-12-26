"""Medias del Global Solar Atlas por celda de 1°, a partir de la descarga oficial de Paraguay (GeoTIFF).

Descargar a mano desde https://globalsolaratlas.info/download/paraguay el archivo LTAym_YearlyMonthlyTotals (GeoTIFF)
y dejar el ZIP en datos/gsa/. Se promedian los píxeles válidos cuyo centro cae dentro del país.
"""
import json, zipfile
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile

HERE = Path(__file__).resolve().parent
ZIP = HERE.parent / "datos/gsa/Paraguay_GISdata_LTAym_YearlyMonthlyTotals_GlobalSolarAtlas-v2_GEOTIFF.zip"


def main():
    g = pd.read_csv(HERE / "data/grid.csv").set_index("cell"); out = g[["lat", "lon", "fraction"]].copy()
    b = json.loads((HERE / "data/paraguay.geojson").read_text())
    geo = [f["geometry"] for f in b["features"]] if "features" in b else [b.get("geometry", b)]
    with zipfile.ZipFile(ZIP) as z:
        for v in ("GHI", "DIF", "GTI", "PVOUT"):
            n = next(k for k in z.namelist() if k.endswith(f"/{v}.tif") and "/monthly/" not in k)
            with MemoryFile(z.read(n)) as mf, mf.open() as d:
                a = d.read(1, masked=True); t = d.transform
                inside = geometry_mask(geo, a.shape, t, invert=True)
                ok = inside & ~np.ma.getmaskarray(a) & np.isfinite(a.data) & (a.data > 0)
                lon = t.c + t.a * (np.arange(a.shape[1]) + .5); lat = t.f + t.e * (np.arange(a.shape[0]) + .5)
            for c, r in g.iterrows():
                iy = np.flatnonzero(abs(lat - r.lat) < .5); ix = np.flatnonzero(abs(lon - r.lon) < .5)
                if not len(iy) or not len(ix):
                    out.loc[c, v] = np.nan; continue
                s = np.s_[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]; m = ok[s]
                out.loc[c, v] = a.data[s][m].astype(float).mean() if m.any() else np.nan
                out.loc[c, f"cover_{v}"] = m.sum() / max(inside[s].sum(), 1)
    out.to_csv(HERE / "data/atlas_cells.csv", float_format="%.5f"); return out


if __name__ == "__main__":
    print(main().describe().to_string())
