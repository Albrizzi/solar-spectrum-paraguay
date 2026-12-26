"""Tablas, contrastes y sensibilidad a partir de la caché de run_analysis.py."""
import argparse, json
from pathlib import Path
import run_analysis as R
import numpy as np, pandas as pd
import model as M

HERE = Path(__file__).resolve().parent; C = M.CFG; L = M.LAM; ETA = C["pv"]["eta_stc"]
B = C["bands_nm"]; BN = [f"{a}-{b}" for a, b in zip(B, B[1:])]; BW = np.array([M.band_weights(a, b) for a, b in zip(B, B[1:])])
S = R.S; s0 = S["cSi"]; TECH = R.TECH
NY = C["end_year"] - C["start_year"] + 1


def boot(x):
    """IC del 95 % de la media anual por bloques móviles circulares de años."""
    r = np.random.default_rng(C["seed"]); b = C["block_years"]; n = len(x)
    i = (r.integers(0, n, (C["bootstrap"], int(np.ceil(n / b))))[:, :, None] + np.arange(b)) % n
    return np.quantile(x[i.reshape(C["bootstrap"], -1)[:, :n]].mean(1), [.025, .975])


def crossing(y):
    """Último cruce por cero descendente, por interpolación lineal."""
    k = np.where((y[:-1] > 0) & (y[1:] <= 0))[0][-1]
    return float(L[k] + (L[k + 1] - L[k]) * y[k] / (y[k] - y[k + 1]))


def quantile_lambda(dens, q):
    w = dens * M.W; c = np.r_[0, np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(L))]
    return [float(np.interp(p * c[-1], c, L)) for p in q]


def shares(lnparts):
    y = sum(lnparts.values()); v = np.var(y)
    return {k: float(np.cov(x, y, ddof=0)[0, 1] / v) for k, x in lnparts.items()}


def main(cache, out):
    out.mkdir(exist_ok=True); g = pd.read_csv(HERE / "data/grid.csv"); w = g.weight.to_numpy(); res = {}
    Z = [np.load(cache / f"spec_{c:02d}.npz") for c in g.cell]
    A = {k: np.stack([z[k] for z in Z]).astype(float) for k in ("Eh", "Ec", "Ep", "A1", "A2", "Q")}   # celda, año, mes, lambda (kWh/m2/nm)
    HR = np.tensordot(w, np.stack([z["hr"] for z in Z]), 1); KC = np.tensordot(w, np.stack([z["kc"] for z in Z]), 1)
    nat = {k: np.tensordot(w, v.sum(2).mean(1), 1) for k, v in A.items()}
    pvl = ETA * s0 * nat["A1"]; hl = nat["Q"] * R.OPT
    aud = pd.read_csv(cache / "audit.csv"); aud.to_csv(out / "audit.csv", index=False)
    # magnitudes por celda y año
    ann = {}
    for i, c in enumerate(g.cell):
        h = pd.read_parquet(cache / f"hourly_{c:02d}.parquet")
        h["pv"] = ETA * h.J_cSi * h.f / 1e3; h["jf"] = h.J_cSi * h.f; h["kcl"] = np.digitize(h.ghi / h.ghi_c, R.KC) - 1
        for t in TECH: h[f"P_{t}"] = h[f"J_{t}"] * h.f
        ann[c] = h
    keys = ["ghi", "ghi_c", "poa", "pv", "heat", "ga", "jf", "par", "par_clear", "par_ceres", "parc_mod", "parc_ceres", "uva", "uva_ceres", "Jfree"] + [f"J_{t}" for t in TECH]
    ym = {c: h.assign(y=h.index.year, m=h.index.month).groupby(["y", "m"])[keys].sum() for c, h in ann.items()}
    T = pd.concat(ym, names=["cell"]).reset_index().astype({k: float for k in keys})
    for k in ("ghi", "ghi_c", "poa", "heat", "ga"): T[k] /= 1e3
    T["w"] = T.cell.map(dict(zip(g.cell, w))); T.to_csv(out / "monthly_cells.csv.gz", index=False, float_format="%.6g")
    Y = T.groupby(["cell", "y"])[keys].sum(); N = Y.mul(g.set_index("cell").weight, level=0, axis=0).groupby("y").sum(); N.to_csv(out / "national_years.csv")
    raw = aud.set_index("cell"); res["ghi_total"] = float((raw.ghi_all * w).sum() / NY); res["energy_used"] = float((raw.ghi_used * w).sum() / (raw.ghi_all * w).sum())
    for k in ("ghi", "poa", "pv", "heat", "ghi_c"):
        x = N[k].to_numpy(); lo, hi = boot(x); res[k] = dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), cv=float(x.std(ddof=1) / x.mean()))
    res["pv_eff"] = res["pv"]["mean"] / res["poa"]["mean"]; res["heat_eff"] = res["heat"]["mean"] / res["poa"]["mean"]
    cl = Y.groupby("cell").mean(); cl["M"] = cl.J_cSi / cl.poa / 1e3; cl["F"] = cl.jf / cl.J_cSi; cl["Aopt"] = cl.ga / cl.poa; cl["U"] = cl.heat / cl.ga
    cl = g.set_index("cell").join(cl); cl["ghi_total"] = raw.ghi_all / NY
    par_h = np.array([M.PAR @ A["Eh"][i].sum(1).mean(0) for i in range(len(g))]); cl["par_share"] = par_h / cl.ghi
    cl.to_csv(out / "cells.csv")
    # 1. bandas
    bt = pd.DataFrame({"band": BN, "horizontal": BW @ nat["Eh"], "clear": BW @ nat["Ec"], "poa": BW @ nat["Ep"], "pv": BW @ pvl, "heat": BW @ hl})
    for k in ("horizontal", "clear", "poa", "pv", "heat"): bt[k + "_share"] = bt[k] / bt[k].sum()
    marg = ETA * (s0 * nat["A1"] - nat["A2"]) / nat["Ep"]; mh = hl / nat["Ep"]
    bt["pv_marginal"] = BW @ (marg * nat["Ep"]) / bt.poa; bt["heat_eff"] = bt.heat / bt.poa; bt.to_csv(out / "bands.csv", index=False)
    res["lambda_star"] = crossing(marg); ls = res["lambda_star"]; wb = M.band_weights(ls, 4000)
    res["share_beyond"] = float(wb @ nat["Ep"] / (M.W @ nat["Ep"])); res["loss_beyond"] = float(-(wb @ (marg * nat["Ep"])) / (M.W @ pvl))
    res["heating_penalty_total"] = float(ETA * (M.W @ nat["A2"]) / (M.W @ pvl)); res["marg_max"] = float(marg.max()); res["marg_max_lambda"] = float(L[marg.argmax()])
    res["marg_beyond_mean"] = float(wb @ (marg * nat["Ep"]) / (wb @ nat["Ep"]))
    res["heat_beyond_share"] = float(wb @ hl / (M.W @ hl))
    Am = {k: np.tensordot(w, A[k].mean(1), 1) for k in ("Ep", "A1", "A2")}
    res["lambda_star_months"] = [crossing(s0 * Am["A1"][m] - Am["A2"][m]) for m in range(12)]
    Ac = {k: A[k].sum(2).mean(1) for k in ("A1", "A2")}; x = [crossing(s0 * p - q) for p, q in zip(Ac["A1"], Ac["A2"])]; res["lambda_star_cells"] = [min(x), max(x)]
    q = (.05, .25, .5, .75, .95); res["quantiles"] = {k: quantile_lambda(v, q) for k, v in dict(radiation=nat["Ep"], pv=pvl, heat=hl).items()}
    res["peak"] = {k: float(L[np.argmax(v)]) for k, v in dict(radiation=nat["Ep"], pv=pvl, heat=hl).items()}
    # 2. pérdidas del silicio (umbral 1,12 eV)
    lg = M.HC_Q / 1.12; e = nat["Ep"]; tot = M.W @ e; below = M.band_weights(lg, 4000) @ e / tot; use = M.band_weights(300, lg) @ (e * L / lg) / tot
    res["si_ideal"] = dict(gap_nm=lg, below=float(below), thermal=float(1 - below - use), remaining=float(use))
    np.savetxt(out / "spectra.csv", np.c_[L, nat["Eh"], nat["Ec"], nat["Ep"], pvl, hl, marg, mh, s0, R.OPT], delimiter=",", comments="",
               header="lambda_nm,horizontal,clear,poa,pv,heat,pv_marginal,heat_eff,s_cSi,optics", fmt="%.7g")
    pd.DataFrame(HR @ BW.T, columns=BN).to_csv(out / "hour_bands.csv", index_label="solar_hour"); pd.DataFrame(KC @ BW.T, columns=BN, index=["<0.3", "0.3-0.6", "0.6-0.9", ">0.9"]).to_csv(out / "clearness_bands.csv")
    mb = np.tensordot(w, A["Eh"].mean(1), 1) @ BW.T; pd.DataFrame(mb, columns=BN, index=range(1, 13)).to_csv(out / "month_bands.csv", index_label="month")
    # 3. factor espectral
    mth = T.assign(**{k: T[k] * T.w for k in keys}).groupby("m")[keys].sum() / NY; mth["M"] = mth.J_cSi / mth.poa / 1e3; mth["F"] = mth.jf / mth.J_cSi; mth["Aopt"] = mth.ga / mth.poa; mth["U"] = mth.heat / mth.ga; mth.to_csv(out / "months.csv")
    H = pd.concat([h[["kcl", "ghi", "poa", "uva", "uva_ceres", "par", "par_ceres", "par_clear"] + [f"J_{t}" for t in TECH]].astype(float).groupby("kcl").sum() * ww for h, ww in zip(ann.values(), w)]).groupby("kcl").sum()
    tr = []
    for t in TECH:
        c = cl[f"J_{t}"] / cl.poa / 1e3; m = mth[f"J_{t}"] / mth.poa / 1e3; k = H[f"J_{t}"] / H.poa
        tr.append(dict(tech=t, annual=float(N[f"J_{t}"].sum() / N.poa.sum() / 1e3), cell_min=c.min(), cell_max=c.max(), month_min=m.min(), month_max=m.max(), month_argmin=int(m.idxmin()), month_argmax=int(m.idxmax()), **{f"kc{i}": k[i] for i in range(4)}))
    pd.DataFrame(tr).to_csv(out / "technology.csv", index=False)
    cls = pd.DataFrame({"ghi_share": H.ghi / H.ghi.sum(), "free": H.par / H.ghi, "clear": H.par_clear / H.ghi, "ceres": H.par_ceres / H.ghi, "uva": H.uva / H.ghi, "uva_ceres": H.uva_ceres / H.ghi}); cls.to_csv(out / "par_classes.csv")
    # 4. descomposición de la variación (identidad exacta en logaritmos)
    big = cl[cl.fraction >= .2]
    d = {}
    for n, t in (("spatial", big), ("monthly", mth)):
        d[n] = dict(pv=shares({"irradiation": np.log(t.poa), "spectrum": np.log(t.M), "temperature": np.log(t.F)}), heat=shares({"irradiation": np.log(t.poa), "optics": np.log(t.Aopt), "threshold": np.log(t.U)}),
                    range_pv=[float(t.pv.min()), float(t.pv.max())], range_heat=[float(t.heat.min()), float(t.heat.max())])
    dd = pd.concat([h[["poa", "pv", "heat", "J_cSi", "jf", "ga"]].astype(float).groupby((h.index - pd.Timedelta(hours=4)).date).sum() for h in [ann[int(c)] for c in big.index[::4]]])
    dd = dd[dd.pv > 0]; d["daily_pv"] = shares({"irradiation": np.log(dd.poa), "spectrum": np.log(dd.J_cSi / dd.poa), "temperature": np.log(dd.jf / dd.J_cSi)}); d["zero_heat_days"] = float((dd.heat == 0).mean())
    d["zero_heat_energy"] = float(sum((h.poa[h.heat == 0].astype(float).sum() * ww) for h, ww in zip(ann.values(), w)) / sum(h.poa.astype(float).sum() * ww for h, ww in zip(ann.values(), w)))
    res["decomposition"] = d
    # 5. contrastes
    val = {}
    P = pd.concat([h[["ghi", "par", "par_clear", "par_ceres", "uva", "uva_ceres", "parc_mod", "parc_ceres", "raw", "ghi_c", "clip", "u", "v", "tau", "cod"]].iloc[::7] for h in ann.values()]); 
    for n, a, b in (("par_free", "par", "par_ceres"), ("par_clear_shape", "par_clear", "par_ceres"), ("uva", "uva", "uva_ceres"), ("par_clear_sky", "parc_mod", "parc_ceres")):
        x, y = P[a].astype(float), P[b].astype(float); val[n] = dict(bias=float(x.sum() / y.sum() - 1), rmse=float(np.sqrt(((x - y) ** 2).mean()) / y.mean()), r=float(np.corrcoef(x, y)[0, 1]))
    val["raw_clear_ratio"] = float((P.raw.astype(float) * P.ghi_c).sum() / P.ghi_c.astype(float).sum()); val["clipped_energy"] = float(P.ghi[P["clip"].astype(bool)].astype(float).sum() / P.ghi.astype(float).sum())
    val["factors"] = {k: [float(z) for z in P[k].astype(float).quantile([.01, .5, .99])] for k in ("u", "v")}
    z = P[(P.cod.notna()) & (P.tau > 0)]; val["tau_vs_cod_spearman"] = float(z.tau.corr(z.cod, method="spearman"))
    # descarga oficial del atlas (1999-2018), media de cada celda dentro del país; ver prepare_atlas.py
    gm = pd.read_csv(HERE / "data/atlas_cells.csv").set_index("cell")[["GHI", "GTI", "PVOUT", "DIF", "fraction"]].rename(columns={"fraction": "inside"})
    j = cl.join(gm, how="inner"); j = j[j.inside >= .25]; ww = j.weight / j.weight.sum()
    j[["lat", "lon", "weight", "ghi_total", "poa", "pv", "GHI", "GTI", "PVOUT", "inside"]].to_csv(out / "atlas_contrast.csv")
    val["gsa"] = dict(cells=len(j), power=float((j.ghi_total * ww).sum()), atlas=float((j.GHI * ww).sum()), r=float(np.corrcoef(j.ghi_total, j.GHI)[0, 1]), mad=float((abs(j.ghi_total - j.GHI) * ww).sum()),
        yield_model=float((j.pv / ETA * ww).sum()), yield_atlas=float((j.PVOUT * ww).sum()), r_yield=float(np.corrcoef(j.pv, j.PVOUT)[0, 1]), spearman_yield=float(j.pv.corr(j.PVOUT, method="spearman")), top_overlap=int(len(set(j.pv.nlargest(10).index) & set(j.PVOUT.nlargest(10).index))))
    # misma comparación en los años que comparten el atlas (1999-2018) y POWER
    c18 = pd.Series({c: sum(pd.read_parquet(p, columns=["ALLSKY_SFC_SW_DWN", "time"]).query("time.dt.year <= 2018").ALLSKY_SFC_SW_DWN.astype(float).sum()
                            for p in (HERE.parent / "datos/power").glob(f"{c:02d}_rad_*.parquet")) / 18e3 for c in j.index})
    val["gsa"].update(power_2001_2018=float((c18 * ww).sum()), r_2001_2018=float(np.corrcoef(c18, j.GHI)[0, 1]))
    if (HERE / "data/era5_sites_daily.csv.gz").exists():
        e5 = pd.read_csv(HERE / "data/era5_sites_daily.csv.gz", parse_dates=["date"]); rows = []
        for n, x in e5.groupby("site", sort=False):
            c = int(g[(abs(g.lat - x.lat.iloc[0]) <= .5) & (abs(g.lon - x.lon.iloc[0]) <= .5)].cell.iloc[0])
            r = pd.concat([pd.read_parquet(HERE.parent / f"datos/power/{c:02d}_rad_{y}.parquet", columns=["time", "ALLSKY_SFC_SW_DWN"]) for y in range(2001, 2025, 6)]); r = r.groupby(r.time.dt.normalize()).ALLSKY_SFC_SW_DWN.sum().astype(float) / 1e3
            x = x.set_index("date").ghi_kwh; k = pd.concat([x, r], axis=1, keys=["e", "p"]).dropna(); an = k.groupby(k.index.year).sum()
            rows.append(dict(site=n, cell=c, days=len(k), era5=k.e.sum() / NY, power=k.p.sum() / NY, r_daily=k.e.corr(k.p), rmse_daily=float(np.sqrt(((k.e - k.p) ** 2).mean())), r_annual=an.e.corr(an.p), atlas=float(gm.GHI.get(c, np.nan))))
        pd.DataFrame(rows).to_csv(out / "era5_sites.csv", index=False)
    f = HERE / "data/aeronet_asuncion_hourly.csv"
    if f.exists():
        a = pd.read_csv(f, parse_dates=["time"]).set_index("time"); c = int(g[(abs(g.lat + 25.236) <= .5) & (abs(g.lon + 57.515) <= .5)].cell.iloc[0]); m = pd.read_parquet(HERE.parent / f"datos/power/{c:02d}_met_2019.parquet").set_index("time")
        k = a.join(m, how="inner"); al = np.clip(np.log(k.AOD_55 / k.AOD_84) / np.log(84 / 55), 0, 2.5); k["aodm"] = k.AOD_55 * (500 / 550) ** -al; k["pwm"] = k.TQV / 10; k = k[(k.n >= 2)]
        dd2 = k.groupby(k.index.date).mean(numeric_only=True)
        val["aeronet"] = dict(cell=c, hours=len(k), days=len(dd2), start=str(k.index.min().date()), end=str(k.index.max().date()), **{f"{n}_{q}": float(v) for n, (p, o) in dict(pw=("pwm", "pw"), aod=("aodm", "aod500")).items() for q, v in dict(obs=dd2[o].mean(), bias=(dd2[p] - dd2[o]).mean(), rmse=np.sqrt(((dd2[p] - dd2[o]) ** 2).mean()), r=dd2[p].corr(dd2[o])).items()})
    res["validation"] = val
    # consistencia numérica del factor espectral
    import pvlib
    x, y = M.am15g(); En = np.interp(L, x, y); r = pvlib.spectrum.spectrl2(48.19, 11.19, 37., .2, 101325., 1.5, 1.42, .34, .084, dayofyear=93)["poa_global"][:, 0]
    res["offset"] = {t: dict(astm=float(M.W @ (s * En) / (M.W @ En)), spectrl2=float(M.W @ (s * r) / (M.W @ r))) for t, s in S.items()}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); return res


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--cache", type=Path, required=True); a.add_argument("--results", type=Path, default=HERE / "results"); a = a.parse_args()
    print(json.dumps(main(a.cache, a.results), indent=1, ensure_ascii=False))
