"""Validación del modelo espectral contra mediciones en suelo de NREL/NLR SRRL (Golden, CO, 2023).

El espectro medido (WISER) solo se usa para comparar: ninguna variante del modelo lo recibe como entrada.
`pow_*` usa únicamente datos de satélite y reanálisis. `loc_*` usa la irradiancia de banda ancha medida por
los radiómetros (BMS) y, en `loc_proj`, la fracción visible de CERES; nunca la visible medida, porque un
absorbedor de 1,75 eV responde casi solo en 400-700 nm y la comparación sería circular.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, pvlib
import model as M

HERE = Path(__file__).resolve().parent
LAT, LON = 39.7423, -105.1785
BANDS_1650 = [(300, 400), (400, 700), (700, 900), (900, 1100), (1100, 1400), (1400, 1650)]
S = M.normalised_responses()
TECH = list(S)


def _power_inputs(df):
    al = np.clip(np.log(df.AOD_55 / df.AOD_84) / np.log(84 / 55), 0, 2.5).to_numpy(float)
    ghi = df.ALLSKY_SFC_SW_DWN.to_numpy(float)
    return dict(
        zen=df.zen.to_numpy(float), aoi=df.zen.to_numpy(float), doy=df.doy.to_numpy(float),
        ghi=ghi, ghi_c=df.CLRSKY_SFC_SW_DWN.to_numpy(float),
        dif=np.minimum(df.ALLSKY_SFC_SW_DIFF.to_numpy(float), ghi),
        dni=df.ALLSKY_SFC_SW_DNI.to_numpy(float), dni_c=df.CLRSKY_SFC_SW_DNI.to_numpy(float),
        ps=df.PS.to_numpy(float) * 1000, pw=df.TQV.to_numpy(float) / 10, o3=df.TO3.to_numpy(float) / 1000,
        aod500=df.AOD_55.to_numpy(float) * (500 / 550.) ** -al, alpha=al,
    )


def _interp_1nm(E_mod, wl):
    return np.array([np.interp(wl, M.LAM, E_mod[:, i]) for i in range(E_mod.shape[1])])


def _band(E, wl, a, b):
    idx = (wl >= a) & (wl <= b)
    return np.trapezoid(E[:, idx], wl[idx], axis=1)


def _boot(day, num, den, jw, ghi, day_hi, mod_h, meas_h, w, n=4000, seed=20261226):
    """Intervalos al 95 % remuestreando semanas completas (el tiempo atmosférico persiste varios días): diferencia de M agregado y cambio relativo del RMSE horario."""
    days = np.unique(day); rng = np.random.default_rng(seed)
    c = np.array([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)) for _ in range(n)])
    add = lambda x, d: np.array([x[d == k].sum() for k in days])
    ci = lambda x: [float(q) for q in np.percentile(x, [2.5, 97.5])]
    mw = (c @ add(jw, day)) / (c @ add(ghi, day))
    out = {f"{k}_diff": ci((c @ add(num[k], day)) / (c @ add(den[k], day)) - mw) for k in num}
    r = {k: np.sqrt((c @ add(w * (v - meas_h) ** 2, day_hi)) / (c @ add(w, day_hi))) for k, v in mod_h.items()}
    out["rmse_change_proj_vs_free"] = ci(r["pow_proj"] / r["pow_free"] - 1)
    return out


def clear_sky_fit(sp):
    """Forma de Lee y Panchula (masa de aire absoluta y agua precipitable) ajustada a cada absorbente.

    Como en el método original, los coeficientes salen de espectros simulados de cielo claro, aquí con SPECTRL2.
    Devuelve los coeficientes por absorbente en el orden de `pvlib.spectrum.spectral_factor_firstsolar`.
    """
    z, pw = [a.ravel() for a in np.meshgrid(np.linspace(0, 80, 41), np.geomspace(.1, 6, 25))]; o = np.ones_like(z)
    b, d = sp.clear(z, 80 * o, 101325 * o, pw, .3 * o, .084 * o, 1.14 * o); E = b + d
    am = pvlib.atmosphere.get_relative_airmass(z, "kastenyoung1989")
    X = np.c_[o, am, pw, np.sqrt(am), np.sqrt(pw), am / np.sqrt(pw)]
    return {t: np.linalg.lstsq(X, ((M.W * S[t]) @ E) / (M.W @ E), rcond=None)[0] for t in TECH}


# PVSPEC2 v0.1.0 (S. Pelland, 2026, doi:10.5281/zenodo.24982028): M = a1 kt^a2 AMa^a3 Pw^a4, con Pw en cm.
# Coeficientes de `pvspec2.py`, (c) His Majesty the King in Right of Canada, licencia BSD de 3 cláusulas.
# Su entrenamiento incluye espectros WISER de Golden: aquí no es una prueba independiente para ese método.
PVSPEC2 = {
    "monosi": (0.977441769263496, -0.0543329798168606, 0.00120025670627887, 0.0106241618175835),
    "asi": (1.01217765488144, -0.0738705387412094, -0.0219461151691231, 0.0221986656005533),
}


def pvspec2(am, kt, pw, module_type):
    a1, a2, a3, a4 = PVSPEC2[module_type]
    return a1 * kt ** a2 * am ** a3 * pw ** a4


def standard_methods(h, coef):
    """Factores espectrales de métodos en uso, con las mismas entradas de satélite y reanálisis."""
    f = pvlib.spectrum; am = pvlib.atmosphere.get_relative_airmass(h["zen"], "kastenyoung1989") * h["ps"] / 101325
    kc = np.clip(h["ghi"] / h["ghi_c"], .05, None); pw = np.clip(h["pw"], .1, 8); a = h["aod500"]
    kt = h["ghi"] / (pvlib.irradiance.get_extra_radiation(h["doy"]) * np.cos(np.radians(h["zen"])))   # índice de claridad de Maxwell (1987)
    out = {t: dict(none=np.ones_like(am), fitted=f.spectral_factor_firstsolar(pw, am, coefficients=coef[t])) for t in TECH}
    for t, lp, ca, pv in (("cSi", "monosi", "monosi", "monosi"), ("g160", None, "perovskite", None), ("g175", "asi", "asi", "asi")):
        if lp: out[t]["lee_panchula"] = f.spectral_factor_firstsolar(pw, am, module_type=lp)
        if ca: out[t]["caballero"] = f.spectral_factor_caballero(pw, am, a, module_type=ca)
        if pv: out[t]["pvspec"] = f.spectral_factor_pvspec(am, kc, module_type=pv)
        if pv: out[t]["pvspec2"] = pvspec2(am, kt, pw, pv)
    return out


CHECK = (0.85, 1.03)   # cociente admisible entre la integral de WISER y el piranómetro, fijado antes de ver el año completo


def run(data_dir, out_dir, check=CHECK, tag=""):
    out_dir.mkdir(exist_ok=True)
    wiser = pd.read_parquet(data_dir / "srrl_hourly_2023.parquet")
    power = pd.read_parquet(data_dir / "golden_power_2023.parquet")
    wl = np.arange(300, 1651, dtype=float)
    sc = [f"MS-7XX Spectra ({int(l)} nm) [W/m^2/nm]" for l in wl]

    df = wiser.join(power, how="inner")
    mid = df.index + pd.Timedelta(minutes=30)
    sp_pos = pvlib.solarposition.get_solarposition(mid, LAT, LON)
    df["zen"] = sp_pos["zenith"].to_numpy()
    df["doy"] = mid.dayofyear
    df["bms_ghi"] = df["Global CMP22 (vent/cor) [W/m^2]"].astype(float)
    df["bms_dni"] = np.maximum(df["Direct CHP1-1 [W/m^2]"].astype(float), 0)
    df["bms_dif"] = np.maximum(df["Diffuse CM22-1 (vent/cor) [W/m^2]"].astype(float), 0)

    need = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DNI",
            "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_PAR_TOT", "ALLSKY_SFC_UVA", "AOD_55", "AOD_84", "PS", "TQV", "TO3"]
    ok = (df["n_wiser"] >= 45) & (df["zen"] < 80) & (df["bms_ghi"] > 10) & (df["ALLSKY_SFC_SW_DWN"] > 10) & (df["CLRSKY_SFC_SW_DWN"] > 10) & df[need].notna().all(axis=1) & (df["AOD_55"] > 0) & (df["AOD_84"] > 0)
    missing = (df[sc] < -.01).any(axis=1)      # la media incluye el código de dato faltante de SRRL (-7999)
    n_missing = int((ok & missing).sum()); df = df[ok & ~missing].copy()

    E_meas = np.maximum(df[sc].to_numpy(float), 0)
    q = _band(E_meas, wl, 300, 1650) / df.bms_ghi.to_numpy(); keep = (q > check[0]) & (q < check[1]) if check else q > 0
    removed = dict(missing_code=n_missing, hours_before=int(len(df)), removed=int((~keep).sum()), low=int((q <= (check or CHECK)[0]).sum()), high=int((q >= (check or CHECK)[1]).sum()))
    df, E_meas = df[keep].copy(), E_meas[keep]
    h_pow = _power_inputs(df)
    sp_cloud = M.Spectra()
    sp_clr = M.Spectra(mode="clear")

    b_p, d_p, _ = sp_cloud(h_pow)
    E_pow_free = b_p + d_p
    bp2, dp2, u_p, v_p = M.project(b_p, d_p, df.ALLSKY_SFC_PAR_TOT.to_numpy(float))
    E_pow_proj = bp2 + dp2
    bc, dc, _ = sp_clr(h_pow)
    E_pow_clr = bc + dc

    # Modelo impulsado por irradiancia local BMS para aislar el error espectral del salto espacial de 1 grado
    cb, cd = sp_cloud.clear(*[h_pow[k] for k in ("zen", "doy", "ps", "pw", "o3", "aod500", "alpha")])
    ghi_c_sp = M.W @ (cb + cd)
    dni_c_sp = (M.W @ cb) / np.cos(np.radians(h_pow["zen"]))
    h_loc = dict(h_pow)
    h_loc["ghi"] = df.bms_ghi.to_numpy()
    h_loc["dif"] = np.minimum(df.bms_dif.to_numpy(), h_loc["ghi"])
    h_loc["dni"] = df.bms_dni.to_numpy()
    h_loc["ghi_c"] = np.maximum(ghi_c_sp, h_loc["ghi"])
    h_loc["dni_c"] = np.maximum(dni_c_sp, h_loc["dni"])
    bl, dl, _ = sp_cloud(h_loc)
    E_loc_free = bl + dl
    par_meas = _band(E_meas, wl, 400, 700)          # solo para comparar
    share_ceres = (df.ALLSKY_SFC_PAR_TOT / df.ALLSKY_SFC_SW_DWN).to_numpy(float)
    bl2, dl2, _, _ = M.project(bl, dl, share_ceres * h_loc["ghi"])
    E_loc_proj = bl2 + dl2
    blc, dlc, _ = sp_clr(h_loc)
    E_loc_clr = blc + dlc

    E1 = {
        "wiser": E_meas,
        "pow_proj": _interp_1nm(E_pow_proj, wl),
        "pow_free": _interp_1nm(E_pow_free, wl),
        "pow_clr": _interp_1nm(E_pow_clr, wl),
        "loc_proj": _interp_1nm(E_loc_proj, wl),
        "loc_free": _interp_1nm(E_loc_free, wl),
        "loc_clr": _interp_1nm(E_loc_clr, wl),
    }

    # Resumen de banda ancha, PAR, UVA y cola > 1650 nm
    uva_w = _band(E_meas, wl, 315, 400)
    tot_w = _band(E_meas, wl, 300, 1650)
    uva_pp = _band(E1["pow_proj"], wl, 315, 400)
    uva_lf = _band(E1["loc_free"], wl, 315, 400)

    broadband = dict(
        hours=int(len(df)),
        days_mst=int(pd.Series(df.index - pd.Timedelta(hours=7)).dt.date.nunique()),
        ghi_bms_mean=float(df.bms_ghi.mean()),
        ghi_ceres_mean=float(df.ALLSKY_SFC_SW_DWN.mean()),
        wiser_300_1650_mean=float(tot_w.mean()),
        par_wiser_mean=float(par_meas.mean()),
        par_ceres_mean=float(df.ALLSKY_SFC_PAR_TOT.mean()),
        par_ceres_vs_wiser_bias=float(df.ALLSKY_SFC_PAR_TOT.sum() / par_meas.sum() - 1),
        par_share_wiser_ghi=float(par_meas.sum() / df.bms_ghi.sum()),
        par_share_ceres_ghi=float(df.ALLSKY_SFC_PAR_TOT.sum() / df.ALLSKY_SFC_SW_DWN.sum()),
        uva_wiser_mean=float(uva_w.mean()),
        uva_ceres_mean=float(df.ALLSKY_SFC_UVA.mean()),
        uva_ceres_vs_wiser_bias=float(df.ALLSKY_SFC_UVA.sum() / uva_w.sum() - 1),   # en W/m2: incluye la diferencia de irradiancia total
        uva_ceres_vs_wiser_share=float((df.ALLSKY_SFC_UVA.sum() / df.ALLSKY_SFC_SW_DWN.sum()) / (uva_w.sum() / df.bms_ghi.sum()) - 1),
        uva_share_wiser_ghi=float(uva_w.sum() / df.bms_ghi.sum()),
        uva_share_ceres_ghi=float(df.ALLSKY_SFC_UVA.sum() / df.ALLSKY_SFC_SW_DWN.sum()),
        uva_share_model_ghi=float(uva_pp.sum() / (M.W @ E_pow_proj).sum()),
        uva_model_vs_ceres_bias=float((uva_pp.sum() / (M.W @ E_pow_proj).sum()) / (df.ALLSKY_SFC_UVA.sum() / df.ALLSKY_SFC_SW_DWN.sum()) - 1),
        uva_model_vs_wiser_bias=float((uva_pp.sum() / (M.W @ E_pow_proj).sum()) / (uva_w.sum() / df.bms_ghi.sum()) - 1),
        tail_gt1650_bms_minus_wiser=float(1 - tot_w.sum() / df.bms_ghi.sum()),
        tail_gt1650_pow_proj=float((M.band_weights(1650, 4000) @ E_pow_proj.sum(1)) / (M.W @ E_pow_proj).sum()),
        tail_gt1650_loc_proj=float((M.band_weights(1650, 4000) @ E_loc_proj.sum(1)) / (M.W @ E_loc_proj).sum()),
    )

    # Fracciones por banda dentro de 300-1650 nm y errores horarios (en horas con GHI_BMS > 50 W/m2)
    hi = df.bms_ghi.to_numpy() > 50
    w_e = tot_w[hi]
    tots = {k: _band(v, wl, 300, 1650) for k, v in E1.items()}
    band_rows = []
    for a, b in BANDS_1650:
        row = {"band": f"{a}-{b}"}
        for k, v in E1.items():
            row[k] = float(_band(v, wl, a, b).sum() / tots[k].sum())
        sw = _band(E1["wiser"], wl, a, b)[hi] / tots["wiser"][hi]
        for k in ("loc_free", "loc_proj", "pow_free", "pow_proj", "pow_clr"):
            sk = _band(E1[k], wl, a, b)[hi] / tots[k][hi]
            row[f"{k}_bias_pp"] = float(np.average(sk - sw, weights=w_e))
            row[f"{k}_rmse_pp"] = float(np.sqrt(np.average((sk - sw) ** 2, weights=w_e)))
        band_rows.append(row)
    pd.DataFrame(band_rows).to_csv(out_dir / f"ground_bands{tag}.csv", index=False)

    # Factores espectrales M (sobre GHI de banda ancha y sobre la ventana 300-1650 nm)
    x_am, y_am = M.am15g()
    m_am = (x_am >= 300) & (x_am <= 1650)
    tech_rows = {}
    day = (df.index - pd.Timedelta(hours=7)).dayofyear.to_numpy() // 7      # semana local: bloque del bootstrap
    sat = {"pow_clr": E_pow_clr, "pow_free": E_pow_free, "pow_proj": E_pow_proj}
    for t in TECH:
        s_1nm = np.interp(wl, M.LAM, S[t])
        m_am_win = np.trapezoid(y_am[m_am] * np.interp(x_am[m_am], M.LAM, S[t]), x_am[m_am]) / np.trapezoid(y_am[m_am], x_am[m_am])
        jw = np.trapezoid(E_meas * s_1nm[None, :], wl, axis=1)
        mw_full = float(jw.sum() / df.bms_ghi.sum())
        mw_win = float((jw.sum() / tot_w.sum()) / m_am_win)
        mod_full = {
            "pow_proj": float(((M.W * S[t]) @ E_pow_proj).sum() / (M.W @ E_pow_proj).sum()),
            "pow_free": float(((M.W * S[t]) @ E_pow_free).sum() / (M.W @ E_pow_free).sum()),
            "pow_clr": float(((M.W * S[t]) @ E_pow_clr).sum() / (M.W @ E_pow_clr).sum()),
            "loc_proj": float(((M.W * S[t]) @ E_loc_proj).sum() / (M.W @ E_loc_proj).sum()),
            "loc_free": float(((M.W * S[t]) @ E_loc_free).sum() / (M.W @ E_loc_free).sum()),
        }
        mod_win = {k: float((np.trapezoid(v * s_1nm[None, :], wl, axis=1).sum() / tots[k].sum()) / m_am_win)
                   for k, v in E1.items() if k != "wiser"}
        # Error horario en GHI_BMS > 50 W/m2
        mw_h = jw[hi] / df.bms_ghi.to_numpy()[hi]
        lf_h = ((M.W * S[t]) @ E_loc_free)[hi] / (M.W @ E_loc_free)[hi]
        lp_h = ((M.W * S[t]) @ E_loc_proj)[hi] / (M.W @ E_loc_proj)[hi]
        pw_h = {k: ((M.W * S[t]) @ E)[hi] / (M.W @ E)[hi] for k, E in (("pow_clr", E_pow_clr), ("pow_free", E_pow_free), ("pow_proj", E_pow_proj))}
        tech_rows[t] = dict(
            full=dict(wiser=mw_full, **mod_full,
                      loc_free_bias=float(np.average(lf_h - mw_h, weights=w_e)),
                      loc_free_rmse=float(np.sqrt(np.average((lf_h - mw_h) ** 2, weights=w_e))),
                      loc_proj_bias=float(np.average(lp_h - mw_h, weights=w_e)),
                      loc_proj_rmse=float(np.sqrt(np.average((lp_h - mw_h) ** 2, weights=w_e))),
                      **{f"{k}_rmse": float(np.sqrt(np.average((v - mw_h) ** 2, weights=w_e))) for k, v in pw_h.items()},
                      bootstrap=_boot(day, {k: (M.W * S[t]) @ E for k, E in sat.items()}, {k: M.W @ E for k, E in sat.items()},
                                      jw, df.bms_ghi.to_numpy(), day[hi], pw_h, mw_h, w_e)),
            win=dict(wiser=mw_win, **mod_win),
        )

    # Métodos estándar: factor medio (ponderado por la irradiancia de cada fuente), intervalo semanal y error horario
    std = standard_methods(h_pow, clear_sky_fit(sp_cloud)); std_rows = {}; ghi_m = df.bms_ghi.to_numpy(); G0 = h_pow["ghi"]
    wk = np.unique(day); rng = np.random.default_rng(20261227)
    cw = np.array([np.bincount(rng.integers(0, len(wk), len(wk)), minlength=len(wk)) for _ in range(4000)])
    add = lambda x: cw @ np.array([x[day == k].sum() for k in wk])
    for t in TECH:
        s1 = np.interp(wl, M.LAM, S[t]); j = np.trapezoid(E_meas * s1[None, :], wl, axis=1); m_h = j / ghi_m; std_rows[t] = {}
        ours = {"model": ((M.W * S[t]) @ E_pow_proj) / (M.W @ E_pow_proj), "uncorrected": ((M.W * S[t]) @ E_pow_free) / (M.W @ E_pow_free)}
        w_all = np.where(hi, tot_w, 0.); sq = {}; sd = {}; rm = lambda v, m: float(np.sqrt(np.average((v[hi] - m[hi]) ** 2, weights=tot_w[hi])))
        for k, v in {**ours, **std[t]}.items():
            sq[k] = np.sqrt(add(w_all * (v - m_h) ** 2) / add(w_all))
            sd[k] = np.sqrt(sq[k] ** 2 - (add(w_all * (v - m_h)) / add(w_all)) ** 2)      # dispersión: RMSE sin la diferencia media
            q = np.percentile(add(v * G0) / add(G0) - add(j) / add(ghi_m), [2.5, 97.5])
            std_rows[t][k] = dict(mean=float((v * G0).sum() / G0.sum()), diff=float((v * G0).sum() / G0.sum() - j.sum() / ghi_m.sum()),
                                  diff_ci=[float(x) for x in q], rmse=rm(v, m_h), sd=float(np.sqrt(rm(v, m_h) ** 2 - np.average((v - m_h)[hi], weights=tot_w[hi]) ** 2)),
                                  rmse_if_measured_higher={s: rm(v, m_h * float(s)) for s in ("1.0025", "1.005", "1.01")},
                                  overcast=float((v * G0)[G0 / h_pow["ghi_c"] < .6].sum() / G0[G0 / h_pow["ghi_c"] < .6].sum()))
        for k in sq:
            if k != "model":   # cambio relativo del error del modelo frente a cada método
                std_rows[t][k]["model_rmse_change_ci"] = [float(x) for x in np.percentile(sq["model"] / sq[k] - 1, [2.5, 97.5])]
                std_rows[t][k]["model_sd_change_ci"] = [float(x) for x in np.percentile(sd["model"] / sd[k] - 1, [2.5, 97.5])]

    # Dependencia de la nubosidad (índice de claridad)
    kc_loc = df.bms_ghi.to_numpy() / h_loc["ghi_c"]
    kc_pow = h_pow["ghi"] / h_pow["ghi_c"]
    s_175_1nm = np.interp(wl, M.LAM, S["g175"])
    s_si_1nm = np.interp(wl, M.LAM, S["cSi"])
    kc_rows = []
    for lo, hi_b, lbl in [(0, 0.3, "<0.3"), (0.3, 0.6, "0.3-0.6"), (0.6, 0.9, "0.6-0.9"), (0.9, 9.0, ">0.9")]:
        ml = (kc_loc >= lo) & (kc_loc < hi_b)
        mp = (kc_pow >= lo) & (kc_pow < hi_b)
        kc_rows.append(dict(
            kc_class=lbl, n_loc=int(ml.sum()), n_pow=int(mp.sum()),
            vis_wiser=float(par_meas[ml].sum() / df.bms_ghi[ml].sum()),
            vis_loc_free=float(_band(E1["loc_free"][ml], wl, 400, 700).sum() / df.bms_ghi[ml].sum()),
            vis_loc_clr=float(_band(E1["loc_clr"][ml], wl, 400, 700).sum() / df.bms_ghi[ml].sum()),
            vis_ceres=float(df.ALLSKY_SFC_PAR_TOT[mp].sum() / df.ALLSKY_SFC_SW_DWN[mp].sum()),
            vis_ceres_same_hours=float(df.ALLSKY_SFC_PAR_TOT[ml].sum() / df.ALLSKY_SFC_SW_DWN[ml].sum()),
            vis_loc_proj=float(_band(E1["loc_proj"][ml], wl, 400, 700).sum() / df.bms_ghi[ml].sum()),
            m175_wiser=float(np.trapezoid(E_meas[ml] * s_175_1nm[None, :], wl, axis=1).sum() / df.bms_ghi[ml].sum()),
            m175_loc_free=float(((M.W * S["g175"]) @ E_loc_free[:, ml]).sum() / (M.W @ E_loc_free[:, ml]).sum()),
            m175_loc_proj=float(((M.W * S["g175"]) @ E_loc_proj[:, ml]).sum() / (M.W @ E_loc_proj[:, ml]).sum()),
            m175_pow_proj=float(((M.W * S["g175"]) @ E_pow_proj[:, mp]).sum() / (M.W @ E_pow_proj[:, mp]).sum()),
            msi_wiser=float(np.trapezoid(E_meas[ml] * s_si_1nm[None, :], wl, axis=1).sum() / df.bms_ghi[ml].sum()),
            msi_loc_free=float(((M.W * S["cSi"]) @ E_loc_free[:, ml]).sum() / (M.W @ E_loc_free[:, ml]).sum()),
            msi_loc_proj=float(((M.W * S["cSi"]) @ E_loc_proj[:, ml]).sum() / (M.W @ E_loc_proj[:, ml]).sum()),
            msi_pow_proj=float(((M.W * S["cSi"]) @ E_pow_proj[:, mp]).sum() / (M.W @ E_pow_proj[:, mp]).sum()),
        ))
    pd.DataFrame(kc_rows).to_csv(out_dir / f"ground_clearness{tag}.csv", index=False)

    # Año completo 2023 en Golden CO con POWER (todas las horas zen < 80)
    mid_y = power.index + pd.Timedelta(minutes=30)
    sp_y = pvlib.solarposition.get_solarposition(mid_y, LAT, LON)
    power["zen"] = sp_y["zenith"].to_numpy()
    power["doy"] = mid_y.dayofyear
    use_y = (power.CLRSKY_SFC_SW_DWN > 0) & (power.zen < 80) & (power.ALLSKY_SFC_SW_DWN > 0) & power[need].notna().all(axis=1) & (power.AOD_55 > 0) & (power.AOD_84 > 0)
    dy = power[use_y]
    hy = _power_inputs(dy)
    by, dyf, _ = sp_cloud(hy)
    by2, dy2, _, _ = M.project(by, dyf, dy.ALLSKY_SFC_PAR_TOT.to_numpy(float))
    Ey = by2 + dy2
    annual_golden = dict(
        hours=int(len(dy)),
        ghi_all_kwh=float(power.ALLSKY_SFC_SW_DWN.sum() / 1e3),
        ghi_used_kwh=float(dy.ALLSKY_SFC_SW_DWN.sum() / 1e3),
        bands_horizontal={f"{a}-{b}": float((M.band_weights(a, b) @ Ey.sum(1)) / (M.W @ Ey).sum())
                          for a, b in [(300, 400), (400, 700), (700, 1100), (1100, 4000)]},
        M={t: float(((M.W * S[t]) @ Ey).sum() / (M.W @ Ey).sum()) for t in TECH},
        uva_bias_vs_ceres=float((M.band_weights(315, 400) @ Ey.sum(1)) / dy.ALLSKY_SFC_UVA.sum() - 1),
    )

    # Factor espectral dentro de 300-1650 nm: solo interviene un instrumento, así que no depende de la calibración relativa
    window = {}
    for t in TECH:
        s1 = np.interp(wl, M.LAM, S[t]); jm = np.trapezoid(E_meas * s1[None, :], wl, axis=1); window[t] = dict(measured=float(jm.sum() / tot_w.sum()))
        for k in ("pow_clr", "pow_free", "pow_proj"):
            j = np.trapezoid(E1[k] * s1[None, :], wl, axis=1); T = tots[k]; e = (j / T - jm / tot_w)[hi]
            window[t][k] = dict(mean=float(j.sum() / T.sum()), rmse=float(np.sqrt(np.average(e ** 2, weights=w_e))),
                                diff_ci=[float(x) for x in np.percentile(add(j) / add(T) - add(jm) / add(tot_w), [2.5, 97.5])])

    # Estabilidad: días que no estaban en la primera muestra (5, 15 y 25), control instrumental fijado de antemano y meses
    loc_day = df.index - pd.Timedelta(hours=7); ghi_m = df.bms_ghi.to_numpy(); mon = loc_day.month.to_numpy()
    first = np.isin(loc_day.day, [5, 15, 25])
    ratio = tot_w / ghi_m
    def subset(sel):
        if not sel.any():
            return None
        o = dict(hours=int(sel.sum()), days=int(pd.Series(loc_day[sel].normalize()).nunique()))
        ed = (df.bms_ghi.to_numpy() > 50) & sel
        for t in ("cSi", "g175"):
            s1 = np.interp(wl, M.LAM, S[t]); j = np.trapezoid(E_meas * s1[None, :], wl, axis=1); o[t] = dict(wiser=float(j[sel].sum() / ghi_m[sel].sum()))
            for k, E in sat.items():
                num, den = (M.W * S[t]) @ E, M.W @ E
                o[t][k] = float(num[sel].sum() / den[sel].sum())
                o[t][f"{k}_rmse"] = float(np.sqrt(np.average((num[ed] / den[ed] - j[ed] / ghi_m[ed]) ** 2, weights=tot_w[ed])))
        o["uva_model_vs_wiser"] = float((uva_pp[sel].sum() / (M.W @ E_pow_proj)[sel].sum()) / (uva_w[sel].sum() / ghi_m[sel].sum()) - 1)
        o["uva_ceres_vs_wiser"] = float((df.ALLSKY_SFC_UVA.to_numpy()[sel].sum() / df.ALLSKY_SFC_SW_DWN.to_numpy()[sel].sum()) / (uva_w[sel].sum() / ghi_m[sel].sum()) - 1)
        o["band_max_diff_pp"] = float(max(abs(_band(E1["pow_proj"][sel], wl, a, b).sum() / tots["pow_proj"][sel].sum() - _band(E_meas[sel], wl, a, b).sum() / tot_w[sel].sum()) for a, b in BANDS_1650) * 100)
        return o
    subsets = dict(first_sample=subset(first), other_days=subset(~first),
                   months={int(m): subset(mon == m) for m in np.unique(mon)},
                   wiser_over_bms_percentiles=[float(x) for x in np.percentile(ratio, [0, 1, 5, 50, 95, 99, 100])])

    out = dict(broadband=broadband, technologies=tech_rows, annual_golden_2023=annual_golden, subsets=subsets, standard_methods=std_rows, window=window, instrument_check=dict(limits=check, **removed))
    (out_dir / f"ground_validation{tag}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=HERE / "data")
    a.add_argument("--results", type=Path, default=HERE / "results")
    a = a.parse_args()
    run(a.data, a.results, check=None, tag="_nocheck"); print(json.dumps(run(a.data, a.results), indent=1))
