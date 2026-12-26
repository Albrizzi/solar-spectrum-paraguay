"""Comprobación del sensor de Florianópolis: inclinación en días claros y posición de dos líneas espectrales.

El conjunto de datos no dice cómo estaba montado el EKO MS-711. En cada día claro se ajustan una escala y dos componentes de
inclinación (este y norte) de la energía en 300-1100 nm al cielo claro de SPECTRL2. Es un indicio, no una medida: la escala y la
componente norte están correlacionadas. Uso, desde `analisis/`: python revision/florianopolis_sensor_check.py [--raw CARPETA]
"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pvlib
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import model as M
import validate_second_site as W


def minutes(p):
    """Por minuto: energía de la ventana y longitudes de onda de los mínimos cerca de 430 y 762 nm."""
    try:
        L = p.read_text(encoding="latin1").splitlines(); d, t = [x.rstrip(",").split(",")[1:] for x in L[:2]]
        a = np.array([[float(v) for v in x.rstrip(",").split(",")] for x in L[8:] if x.strip(", ")])
        T = pd.to_datetime([f"{x} {y}" for x, y in zip(d, t)], format="%Y/%m/%d %H:%M:%S")
        if not len(T) or a.shape[1] != len(T) + 1:
            return None
    except (ValueError, IndexError):
        return None
    E = np.array([np.interp(W.WL, a[:, 0], c) for c in a[:, 1:].T]) / 1000
    low = lambda lo, hi: W.WL[(W.WL >= lo) & (W.WL <= hi)][E[:, (W.WL >= lo) & (W.WL <= hi)].argmin(1)]
    return pd.DataFrame(dict(I=np.trapezoid(E, W.WL, axis=1), fe=low(425, 436), o2=low(752, 770)), index=T)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--raw", type=Path, default=HERE.parent / "datos/florianopolis_ufsc"); a = a.parse_args()
    with ProcessPoolExecutor(6) as ex:
        X = pd.concat([x for x in ex.map(minutes, sorted(p for p in a.raw.glob("20*/*.CSV") if len(p.stem) == 10), chunksize=20) if x is not None]).sort_index()
    X = X[~X.index.duplicated()]; i = X.index; I = X.I.to_numpy()
    q = X[X.I > 200]; print("mínimos por mes (430 y 762 nm):\n", q.groupby(q.index.to_period("M"))[["fe", "o2"]].median().T.to_string())
    P = pd.read_parquet(HERE / "data/florianopolis_power.parquet"); sp = pvlib.solarposition.get_solarposition(i, W.LAT, W.LON, 6)
    z, az = sp.apparent_zenith.to_numpy(), sp.azimuth.to_numpy(); s = M.Spectra(mode="clear"); w = M.band_weights(300, 1100); h = P.reindex(i.floor("h")); res = []
    al = np.clip(np.log(h.AOD_55 / h.AOD_84) / np.log(84 / 55), 0, 2.5).to_numpy(); aod = (h.AOD_55 * (500 / 550.) ** -al).to_numpy()
    for d, ix in pd.Series(np.arange(len(i))).groupby(np.asarray(i.normalize())):
        ix = ix.to_numpy(); ix = ix[z[ix] < 70]
        if len(ix) < 350:
            continue
        b, f = s.clear(z[ix], i[ix].dayofyear.to_numpy(float), h.PS.to_numpy()[ix] * 1000, h.TQV.to_numpy()[ix] / 10, h.TO3.to_numpy()[ix] / 1000, aod[ix], al[ix])
        b, f = w @ b, w @ f; r = I[ix] / (b + f); ok = np.abs(r / np.median(r) - 1) < .15
        if ok.mean() < .93 or np.std(np.diff(I[ix])) / I[ix].mean() > .02:        # día claro: suave y proporcional al cielo claro
            continue
        b, f, y, k = b[ok], f[ok], I[ix][ok], np.tan(np.radians(z[ix][ok])); u = np.radians(az[ix][ok])
        fit = least_squares(lambda p: p[0] * (b * (1 + k * (p[1] * np.sin(u) + p[2] * np.cos(u))) + f) / y - 1, [1, 0, 0]).x
        res.append((str(d)[:10], fit[0], *np.degrees(np.arctan(fit[1:]))))
    R = pd.DataFrame(res, columns=["dia", "escala", "este", "norte"]); print(R.round(2).to_string()); print(len(R), "días claros\n", R[["escala", "este", "norte"]].describe().loc[["mean", "std", "min", "50%", "max"]].round(2))
    # contraste sin selección por el propio sensor (hallazgo m1 de SE-5): horas claras según CERES y cociente por estación
    H = pd.read_parquet(HERE / "data/florianopolis_hourly.parquet"); E, p, zen, doy = W.site(H, P, W.LAT, W.LON); k = (p.ALLSKY_SFC_SW_DWN / p.CLRSKY_SFC_SW_DWN).to_numpy() >= .92
    E, p, zen, doy = E[k], p[k], zen[k], doy[k]; g = W.V._power_inputs(p.assign(zen=zen, doy=doy)); b, f = s.clear(*[g[c] for c in ("zen", "doy", "ps", "pw", "o3", "aod500", "alpha")]); b, f = w @ b, w @ f
    az = pvlib.solarposition.get_solarposition(p.index + pd.Timedelta(minutes=30), W.LAT, W.LON).azimuth.to_numpy(); beta = 27.43
    cz = np.cos(np.radians(zen)); rb = np.maximum(np.cos(np.radians(beta)) + np.tan(np.radians(zen)) * np.sin(np.radians(beta)) * np.cos(np.radians(az)), 0)
    I = np.trapezoid(E, W.WL, axis=1); tilt = b * rb + f * (1 + np.cos(np.radians(beta))) / 2; season = p.index.month.map({12: "verano", 1: "verano", 2: "verano", 6: "invierno", 7: "invierno", 8: "invierno"}).fillna("equinoccios").to_numpy()
    print("horas claras según CERES (kc >= 0,92): medido/cielo claro horizontal; esperado si el sensor mirara 27,4° al norte")
    for n in ("verano", "equinoccios", "invierno"):
        q = season == n; print(f"{n:12} n={q.sum():4}  {I[q].sum() / (b + f)[q].sum():.3f}  {tilt[q].sum() / (b + f)[q].sum():.3f}")
