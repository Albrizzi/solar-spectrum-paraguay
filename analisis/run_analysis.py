"""Ejecución nacional: 53 celdas, 24 años de horas diurnas. Un proceso por celda."""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np, pandas as pd, pvlib
import model as M

HERE = Path(__file__).resolve().parent
C = M.CFG
S = M.normalised_responses(); TECH = list(S)
SM = np.array([S[t] for t in TECH]) * M.W
PAR = M.PAR; UVA = M.band_weights(315, 400)
GLASS = M.glass_transmittance(C["thermal"]["glass_mm"]); OPT = GLASS * M.absorber()
KC = np.array([0, .3, .6, .9, 9.])          # clases de índice de claridad respecto de cielo despejado
NL = len(M.LAM)


def wind_factor(z0=C["roughness_m"]):
    return np.log(C["wind_height_m"] / z0) / np.log(10 / z0)


def load(cell, lat, lon, data):
    years = range(C["start_year"], C["end_year"] + 1, 6)
    r, m = [pd.concat([pd.read_parquet(data / f"{cell:02d}_{k}_{y}.parquet") for y in years]).set_index("time") for k in ("rad", "met")]
    v = pd.concat([pd.read_parquet(data / f"{cell:02d}_ws10_{y}.parquet") for y in years]).set_index("time")
    d = r.join(m).join(v); assert d.index.is_unique and len(d) == len(r) == len(m) == len(v)
    d["WIND"] = C["wind_uniform_ms"]        # referencia: igual en todo el país; un reanálisis de 1 grado no resuelve el viento en un módulo
    d["WCELL"] = wind_factor() * d.WS10M    # viento de la celda llevado a la altura del módulo (sensibilidad)
    n_all = len(d); mid = d.index + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon)
    ha = np.radians(((mid.hour + mid.minute / 60 + lon / 15 + sp.equation_of_time.to_numpy() / 60) - 12) * 15)
    ha = np.asarray(ha); la = np.radians(lat); el = np.radians(90 - sp.zenith.to_numpy()); az = np.radians(sp.azimuth.to_numpy())
    dec = np.arcsin(np.sin(el) * np.sin(la) + np.cos(el) * np.cos(la) * np.cos(az)); cz = np.sin(el)
    d["zen"] = np.degrees(np.arccos(np.clip(cz, -1, 1)))
    # plano inclinado hacia el norte: equivale a un plano horizontal en la latitud lat + beta
    lb = la + np.radians(C["tilt_deg"])
    d["aoi"] = np.degrees(np.arccos(np.clip(np.sin(lb) * np.sin(dec) + np.cos(lb) * np.cos(dec) * np.cos(ha), -1, 1)))
    d["doy"] = mid.dayofyear; d["solar_hour"] = (np.degrees(ha) / 15 + 12) % 24
    return d, n_all


def inputs(d):
    al = np.clip(np.log(d.AOD_55 / d.AOD_84) / np.log(84 / 55), 0, 2.5).to_numpy(float)
    g = {k: d[v].to_numpy(float) for k, v in dict(zen="zen", aoi="aoi", doy="doy", ghi="ALLSKY_SFC_SW_DWN", ghi_c="CLRSKY_SFC_SW_DWN",
         dif="ALLSKY_SFC_SW_DIFF", dni="ALLSKY_SFC_SW_DNI", dni_c="CLRSKY_SFC_SW_DNI", ta="T2M", ws="WIND").items()}
    g["dif"] = np.minimum(g["dif"], g["ghi"])
    return g | dict(ps=d.PS.to_numpy(float) * 1000, pw=d.TQV.to_numpy(float) / 10, o3=d.TO3.to_numpy(float) / 1000,
                    aod500=d.AOD_55.to_numpy(float) * (500 / 550.) ** -al, alpha=al)


NEED = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF",
        "T2M", "WCELL", "WS2M", "TQV", "AOD_55", "AOD_84", "PS", "TO3"]


def select(d):
    day = d.CLRSKY_SFC_SW_DWN > 0
    ok = d[NEED].notna().all(axis=1) & (d.AOD_55 > 0) & (d.AOD_84 > 0)
    use = day & ok & (d.zen < C["max_zenith_deg"]) & (d.ALLSKY_SFC_SW_DWN > 0)
    return day, use


def run_cell(a):
    cell, lat, lon, data, out = a
    d, n_all = load(cell, lat, lon, data); day, use = select(d)
    aud = dict(cell=cell, hours=n_all, day=int(day.sum()), used=int(use.sum()),
               missing_day=int((day & d[NEED].isna().any(axis=1)).sum()),
               ghi_all=float(d.ALLSKY_SFC_SW_DWN.sum() / 1e3), ghi_used=float(d.ALLSKY_SFC_SW_DWN[use].sum() / 1e3))
    d = d[use]; sp = M.Spectra(); ny = C["end_year"] - C["start_year"] + 1
    acc = {k: np.zeros((ny, 12, NL)) for k in ("Eh", "Ec", "Ep", "A1", "A2", "Q")}
    hr = np.zeros((24, NL)); kc = np.zeros((4, NL)); rows = []
    rho = M.ground_albedo()
    for i in range(0, len(d), 4000):
        p = d.iloc[i:i + 4000]; h = inputs(p)
        b, df, info = sp(h); free = b + df
        Jf = SM[0] @ M.tilt(b, df, h["zen"], h["aoi"], rho, C["tilt_deg"])
        b, df, u_par, u_out = M.project(b, df, p.ALLSKY_SFC_PAR_TOT.to_numpy(float)); eh = b + df
        cb, cd = sp.clear(*[h[k] for k in ("zen", "doy", "ps", "pw", "o3", "aod500", "alpha")]); cs = (cb + cd) / (M.W @ (cb + cd))
        ep = M.tilt(b, df, h["zen"], h["aoi"], rho, C["tilt_deg"]); G = M.W @ ep
        J = SM @ ep; R, f, tc = M.pv_state(G, h["ta"], h["ws"])
        ga = (OPT * M.W) @ ep; q = M.useful_heat(ga, h["ta"]); th = q / np.maximum(ga, 1e-9)
        y = p.index.year.to_numpy() - C["start_year"]; mo = p.index.month.to_numpy() - 1; ym = y * 12 + mo
        I = np.zeros((ny * 12, len(p))); I[ym, np.arange(len(p))] = 1
        for k, v in dict(Eh=eh, Ec=cs * h["ghi_c"], Ep=ep, A1=ep * f, A2=ep * (-C["pv"]["gamma_per_K"] * R * J[0]), Q=ep * th).items():
            acc[k] += (I @ v.T).reshape(ny, 12, NL)
        H = np.zeros((24, len(p))); H[p.solar_hour.to_numpy().astype(int), np.arange(len(p))] = 1; hr += H @ eh.T
        c = np.clip(np.digitize(h["ghi"] / h["ghi_c"], KC) - 1, 0, 3); K = np.zeros((4, len(p))); K[c, np.arange(len(p))] = 1; kc += K @ eh.T
        rows.append(pd.DataFrame(dict(ghi=h["ghi"], ghi_c=h["ghi_c"], poa=G, tc=tc, f=f, heat=q, ga=ga, zen=h["zen"], pw=h["pw"], aod=h["aod500"],
             ta=h["ta"], ws=h["ws"], ws_cell=p.WCELL.to_numpy(), ws2=p.WS2M.to_numpy(), raw=info["raw_ratio"], clip=info["clipped"], tau=info["tau"], frac=info["f"], par=PAR @ free, uva=UVA @ eh, uva_free=UVA @ free, u=u_par, v=u_out, Jfree=Jf,
             par_clear=(PAR @ cs) * h["ghi"], uva_clear=(UVA @ cs) * h["ghi"], parc_mod=(PAR @ cs) * h["ghi_c"],
             par_ceres=p.ALLSKY_SFC_PAR_TOT.to_numpy(), parc_ceres=p.CLRSKY_SFC_PAR_TOT.to_numpy(), uva_ceres=p.ALLSKY_SFC_UVA.to_numpy(), cod=p.CLOUD_OD.to_numpy(),
             **{f"J_{t}": J[n] for n, t in enumerate(TECH)}), index=p.index).astype("float32"))
    h = pd.concat(rows); h["clip"] = h["clip"].astype(bool); h.to_parquet(out / f"hourly_{cell:02d}.parquet")
    np.savez_compressed(out / f"spec_{cell:02d}.npz", hr=hr / ny / 1e3, kc=kc / ny / 1e3, **{k: (v / 1e3).astype("float32") for k, v in acc.items()})
    return aud


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--cache", type=Path, required=True); a.add_argument("--data", type=Path, default=HERE.parent / "datos/power")
    a.add_argument("--cells", type=int, nargs="*"); a.add_argument("--workers", type=int, default=6); a = a.parse_args(); a.cache.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(HERE / "data/grid.csv"); g = g[g.cell.isin(a.cells)] if a.cells else g
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        au = pd.DataFrame(ex.map(run_cell, [(int(r.cell), r.lat, r.lon, a.data, a.cache) for r in g.itertuples()]))
    au.to_csv(a.cache / "audit.csv", index=False); print(au.sum(numeric_only=True).to_string()); print(f"{time.time()-t:.0f} s")
