"""Segundo sitio: espectros EKO MS-711 de la UFSC en Florianópolis, Brasil (17-10-2017 a 31-12-2018).

Datos: Mantelli Neto, Martins, Assis da Silva y Rüther (2020), doi:10.17632/s64cc8mskr.1. No se redistribuyen: se descargan a mano
de Mendeley Data y se indican con `--raw`. El espectro medido solo se usa para comparar; el modelo recibe satélite y reanálisis.

Reglas fijadas antes de comparar con el modelo:
- el conjunto no trae irradiancia de banda ancha, así que todo se evalúa dentro de 300-1100 nm: factor espectral de ventana
  (corriente entre energía de la ventana, relativo a AM1.5G en la misma ventana) y fracciones por banda. Golden se recalcula igual;
- se descartan archivos con columnas rotas y minutos con valores no finitos, menores que -0,01 W/m2/nm o por encima del límite físico;
- hora válida: al menos 45 espectros, cenit < 80 grados y entradas completas, como en Golden. El error horario usa horas con más de
  40 W/m2 en la ventana (equivale a unos 50 W/m2 de banda ancha). No se excluye ninguna hora por desacuerdo con el modelo o CERES.

Después de la revisión SE-5 se omiten además las 18 horas de Golden cuya media incluye el código de dato faltante (-7999).
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pvlib
import model as M
import validate_ground as V

HERE = Path(__file__).resolve().parent
LAT, LON = -27.430891, -48.441406
WL = np.arange(300, 1101, dtype=float)
BANDS = [(300, 400), (400, 700), (700, 900), (900, 1100)]
VARIANTS = ("pow_clr", "pow_free", "pow_proj", "pow_three")   # pow_three: ultravioleta de CERES como tercera banda, diagnóstico añadido después de ver el resultado


def read_file(p):
    """Un archivo horario: (hora UTC, espectros válidos, suma) o None si el formato está roto."""
    try:
        L = p.read_text(encoding="latin1").splitlines()
        d, t, _, sensor = [x.rstrip(",").split(",")[1:] for x in L[:4]]
        a = np.array([[float(v) for v in x.rstrip(",").split(",")] for x in L[8:] if x.strip(", ")])
        T = pd.to_datetime([f"{x} {y}" for x, y in zip(d, t)], format="%Y/%m/%d %H:%M:%S")
        if not len(T) or a.shape[1] != len(T) + 1:
            return None
    except (ValueError, IndexError):
        return None
    E = np.array([np.interp(WL, a[:, 0], c) for c in a[:, 1:].T]) / 1000      # W/m2/um -> W/m2/nm
    keep = ~T.duplicated(); T, E = T[keep], E[keep]
    mu = np.maximum(np.cos(np.radians(pvlib.solarposition.get_solarposition(T, LAT, LON)["zenith"].to_numpy())), 0)
    ok = np.isfinite(E).all(1) & (E >= -.01).all(1) & (np.trapezoid(E, WL, axis=1) < 1.5 * 1361 * mu ** 1.2 + 100)
    return [(h, E[ok & (T.floor("h") == h)].sum(0), int((ok & (T.floor("h") == h)).sum()), int(len(T))) for h in T.floor("h").unique()]


def prepare(raw, out):
    files = sorted(p for p in raw.glob("20*/*.CSV") if len(p.stem) == 10)      # el conjunto trae una copia: 2017102820(1).CSV
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(read_file, files, chunksize=20))
    acc = {}
    for r in R:
        for h, s, n, _ in r or []:
            o = acc.setdefault(h, [0, 0]); o[0] = o[0] + s; o[1] += n
    acc = {h: v for h, v in acc.items() if v[1]}
    df = pd.DataFrame([v[0] / v[1] for v in acc.values()], index=pd.DatetimeIndex(acc), columns=[str(int(x)) for x in WL]).astype("float32")
    df["n"] = [v[1] for v in acc.values()]
    df.sort_index().to_parquet(out)
    print(f"archivos {len(files)}, descartados por formato {sum(r is None for r in R)}, horas {len(df)}")


def compare(E, dfp, zen, doy, energy_min=40., n_boot=4000):
    """Métricas de ventana de un sitio. E: espectros medidos (hora, nm) en WL; dfp: entradas POWER de las mismas horas."""
    h = V._power_inputs(dfp.assign(zen=zen, doy=doy)); par = dfp.ALLSKY_SFC_PAR_TOT.to_numpy(float)
    cloud = M.Spectra(); b, d, _ = cloud(h); bp, dp, _, _ = M.project(b, d, par); bc, dc, _ = M.Spectra(mode="clear")(h)
    b3, d3, _, _ = M.project_bands(b, d, np.vstack([M.band_weights(315, 400), M.PAR]), [dfp.ALLSKY_SFC_UVA.to_numpy(float), par, M.W @ (b + d)])
    X = {"measured": E, "pow_clr": V._interp_1nm(bc + dc, WL), "pow_free": V._interp_1nm(b + d, WL), "pow_proj": V._interp_1nm(bp + dp, WL), "pow_three": V._interp_1nm(b3 + d3, WL)}
    T = {k: V._band(v, WL, 300, 1100) for k, v in X.items()}; hi = T["measured"] > energy_min; w = np.where(hi, T["measured"], 0.)
    wk = ((dfp.index - dfp.index.min().normalize()).days // 7).to_numpy(); u = np.unique(wk); rng = np.random.default_rng(20261226)
    c = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n_boot)])
    add = lambda x: c @ np.array([x[wk == k].sum() for k in u]); ci = lambda x: [float(q) for q in np.percentile(x, [2.5, 97.5])]
    x, y = M.am15g(); m = (x >= 300) & (x <= 1100); out = dict(hours=len(E), days=int(pd.Series(dfp.index.normalize()).nunique()), weeks=len(u), hours_rmse=int(hi.sum()), technologies={}, bands={})
    month = dfp.index.month.to_numpy(); kc = h["ghi"] / h["ghi_c"]
    for t in V.TECH:
        s = np.interp(WL, M.LAM, V.S[t]); ref = np.trapezoid(y[m] * np.interp(x[m], M.LAM, V.S[t]), x[m]) / np.trapezoid(y[m], x[m])
        J = {k: np.trapezoid(v * s, WL, axis=1) / ref for k, v in X.items()}; f = {k: J[k] / np.maximum(T[k], 1e-9) for k in X}
        se = {k: add(w * (f[k] - f["measured"]) ** 2) for k in VARIANTS}; mm = add(J["measured"]) / add(T["measured"])
        mean = lambda k, q=slice(None): float(J[k][q].sum() / T[k][q].sum())
        r = dict(measured=mean("measured"))
        for k in VARIANTS:
            r[k] = dict(mean=mean(k), diff=mean(k) - mean("measured"), diff_ci=ci(add(J[k]) / add(T[k]) - mm), rmse=float(np.sqrt((w * (f[k] - f["measured"]) ** 2).sum() / w.sum())))
        for k in ("pow_clr", "pow_free"):
            r[f"rmse_change_vs_{k}"] = r["pow_proj"]["rmse"] / r[k]["rmse"] - 1; r[f"rmse_change_vs_{k}_ci"] = ci(np.sqrt(se["pow_proj"] / se[k]) - 1)
        r["months"] = {int(q): {k: mean(k, month == q) for k in X} for q in np.unique(month)}
        r["clearness"] = {n: dict(hours=int(q.sum()), **{k: mean(k, q) for k in X}) for n, q in (("overcast", kc < .6), ("clear", kc >= .9)) if q.any()}
        out["technologies"][t] = r
    for lo, hi_ in BANDS:
        out["bands"][f"{lo}-{hi_}"] = {k: float(V._band(v, WL, lo, hi_).sum() / T[k].sum()) for k, v in X.items()}
    return out


def inputs_ok(p, zen):
    need = ["ALLSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_PAR_TOT", "ALLSKY_SFC_UVA", "AOD_55", "AOD_84", "PS", "TQV", "TO3"]
    return ((zen < 80) & (p.ALLSKY_SFC_SW_DWN > 10) & (p.CLRSKY_SFC_SW_DWN > 10) & p[need].notna().all(axis=1) & (p.AOD_55 > 0) & (p.AOD_84 > 0)).to_numpy()


def site(meas, power, lat, lon):
    d = power.join(meas, how="inner"); mid = d.index + pd.Timedelta(minutes=30)
    zen = pvlib.solarposition.get_solarposition(mid, lat, lon)["zenith"].to_numpy(); q = inputs_ok(d, zen) & (d["n"] >= 45).to_numpy()
    d = d[q]; return np.maximum(d[[str(int(x)) for x in WL]].to_numpy(float), 0), d[power.columns], zen[q], mid[q].dayofyear.to_numpy(float)


def run(data, out):
    r = {"florianopolis": compare(*site(pd.read_parquet(data / "florianopolis_hourly.parquet"), pd.read_parquet(data / "florianopolis_power.parquet"), LAT, LON))}
    g = pd.read_parquet(data / "srrl_hourly_2023.parquet"); c = {f"MS-7XX Spectra ({int(l)} nm) [W/m^2/nm]": str(int(l)) for l in WL}
    g = g[(g["Global CMP22 (vent/cor) [W/m^2]"] > 10) & (g[[k for k in g if "MS-7XX" in k]] >= -.01).all(axis=1)].rename(columns={**c, "n_wiser": "n"})[[*c.values(), "n"]]
    r["golden"] = compare(*site(g, pd.read_parquet(data / "golden_power_2023.parquet"), V.LAT, V.LON))
    (out / "second_site.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--raw", type=Path); a.add_argument("--data", type=Path, default=HERE / "data"); a.add_argument("--results", type=Path, default=HERE / "results"); a = a.parse_args()
    f = a.data / "florianopolis_power.parquet"
    if not f.exists():
        import download_ground
        download_ground.power("20171017", "20181231", lat=round(LAT, 4), lon=round(LON, 4)).to_parquet(f)
    if a.raw:
        prepare(a.raw, a.data / "florianopolis_hourly.parquet")
    for k, v in run(a.data, a.results).items():
        print("\n", k, {q: v[q] for q in ("hours", "days", "weeks", "hours_rmse")})
        for t, r in v["technologies"].items():
            print(t, "medido %.4f" % r["measured"], *[f"{q[4:]} {r[q]['mean']:.4f} [{r[q]['diff_ci'][0]:+.4f},{r[q]['diff_ci'][1]:+.4f}] rmse {r[q]['rmse']:.4f}" for q in VARIANTS], "cambio %.3f" % r["rmse_change_vs_pow_free"], np.round(r["rmse_change_vs_pow_free_ci"], 3))
        for b, r in v["bands"].items(): print(b, {q: round(x * 100, 2) for q, x in r.items()})
