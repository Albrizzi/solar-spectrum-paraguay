"""Sensibilidad y reparto espectral óptimo sobre una muestra aleatoria ponderada por área."""
import argparse, copy, json
from pathlib import Path
import run_analysis as R
import numpy as np, pandas as pd
import model as M
from analyse import crossing

HERE = Path(__file__).resolve().parent; C = M.CFG; L = M.LAM; s0 = R.S["cSi"]; ETA = C["pv"]["eta_stc"]


def sample(n, seed):
    g = pd.read_csv(HERE / "data/grid.csv"); rng = np.random.default_rng(seed); k = rng.multinomial(n, g.weight / g.weight.sum()); fr = []
    for r, m in zip(g.itertuples(), k):
        if m:
            d, _ = R.load(int(r.cell), r.lat, r.lon, HERE.parent / "datos/power"); d = d[R.select(d)[1]]; fr.append(d.iloc[rng.integers(0, len(d), m)])
    return pd.concat(fr).sample(frac=1, random_state=seed)   # sin orden por celda: el reparto usa un prefijo


def poa(h, par, sp, project=True, beta=C["tilt_deg"]):
    b, d, _ = sp(h)
    if project: b, d, *_ = M.project(b, d, par)
    return M.tilt(b, d, h["zen"], h["aoi"] if beta else h["zen"], M.ground_albedo(), beta)


def summary(E, h, pv=C["pv"], th=C["thermal"], opt=R.OPT):
    G = M.W @ E; Rt, f, _ = M.pv_state(G, h["ta"], h["ws"], pv); J = (M.W * s0) @ E; ga = (M.W * opt) @ E; q = M.useful_heat(ga, h["ta"], th)
    A1, A2, Ep = E @ f, E @ (-pv["gamma_per_K"] * Rt * J), E.sum(1); m = s0 * A1 - A2; ls = crossing(m); w = M.band_weights(ls, 4000)
    hl = (E @ (q / np.maximum(ga, 1e-9))) * opt; pvl = s0 * A1; b = M.band_weights(400, 1100)
    return dict(M_cSi=J.sum() / G.sum(), M_g175=((M.W * R.S["g175"]) @ E).sum() / G.sum(), pv_eff=ETA * (J * f).sum() / G.sum(), heat_eff=q.sum() / G.sum(), lambda_star=ls,
                share_beyond=w @ Ep / (M.W @ Ep), loss_beyond=-(w @ m) / (M.W @ pvl), pv_400_1100=b @ pvl / (M.W @ pvl), heat_400_1100=b @ hl / (M.W @ hl))


def shifted_edge(E, h, dl=.293):
    """Umbral si el borde de la respuesta se desplaza con la celda: dl nm/K, por dEg/dT = -0,27 meV/K cerca de 1161 nm."""
    import pvlib
    r = pvlib.spectrum.get_example_spectral_response(); x, y = r.index.to_numpy(float), r.to_numpy(); c = s0[60] / np.interp(L[60], x, y)
    Rt, f, tc = M.pv_state(M.W @ E, h["ta"], h["ws"])
    s = np.where(L[:, None] > 1000, np.maximum(np.interp(L[:, None] - dl * (tc - 25), x, y, right=0) * c, 0), s0[:, None])
    J = (M.W[:, None] * s * E).sum(0); return (s * E) @ f - E @ (-C["pv"]["gamma_per_K"] * Rt * J), (s * E) @ f


def heat_balance(E, h, a_sub, a_vis=.93):
    """Marginal si solo calienta la luz absorbida que no sale como electricidad. a_sub: absortancia sobre 1200 nm."""
    k = -C["pv"]["gamma_per_K"]; a = np.interp(L, [1100, 1200], [a_vis, a_sub]); J = (M.W * s0) @ E
    Rp = M.pv_state(M.W @ E, h["ta"], h["ws"])[0] / (a_vis - ETA * .95); aE = (M.W * a) @ E; den = 1 - ETA * J * k * Rp   # Rp: igual temperatura que Faiman a eficiencia 0,19
    P = ETA * J * (1 - k * (h["ta"] + Rp * aE - 25)) / den; f = 1 - k * (h["ta"] + Rp * (aE - P) - 25)
    return s0 * (E @ (f / den)) - a * (E @ (J * k * Rp / den)), s0 * (E @ f)


def threshold_case(E, m, pvl):
    ls = crossing(m); w = M.band_weights(ls, 4000); return dict(lambda_star=ls, share_beyond=w @ E.sum(1) / (M.W @ E.sum(1)), loss_beyond=-(w @ m) / (M.W @ pvl))


def allocate(E0, h):
    # reparto: la banda [L_i, L_j] va a la celda y el resto al colector
    m = min(12000, E0.shape[1]); E = E0[:, :m]; ta, ws = h["ta"][:m], h["ws"][:m]; c = C["thermal"]; Rt = 1 / (C["pv"]["U0"] + C["pv"]["U1"] * ws); g0 = 1 + C["pv"]["gamma_per_K"] * (ta - 25)
    cum = lambda y: np.vstack([np.zeros(m), np.cumsum((y[:, None] * E)[1:] * np.diff(L)[:, None] / 2 + (y[:, None] * E)[:-1] * np.diff(L)[:, None] / 2, axis=0)])
    cG, cJ, cA = cum(np.ones_like(L)), cum(s0), cum(R.OPT); loss = c["F"] * c["UL"] * (c["Tm_C"] - ta)
    hi = np.where(L <= 1300)[0]; P = np.full((len(L), len(L)), np.nan); Q = P.copy()
    for i in np.where(L < 1200)[0]:
        j = hi[hi >= i]; G, J, A = cG[j] - cG[i], cJ[j] - cJ[i], cA[-1] - (cA[j] - cA[i])
        P[i, j] = ETA * (J * (g0 + C["pv"]["gamma_per_K"] * Rt * G)).sum(1); Q[i, j] = np.maximum(c["F"] * A - loss, 0).sum(1)
    full = ETA * (cJ[-1] * (g0 + C["pv"]["gamma_per_K"] * Rt * cG[-1])).sum(); heat = np.maximum(c["F"] * cA[-1] - loss, 0).sum(); al = []
    for w in np.round(np.r_[0, .04, .0805, np.arange(.1, .61, .05)], 4):
        V = P + w * Q; i, j = np.unravel_index(np.nanargmax(V), V.shape); r = dict(w=w, lo=L[i], hi=L[j], empty=bool(i == j), pv=P[i, j] / full, heat=Q[i, j] / heat, value=V[i, j] / max(full, w * heat))
        # condición de primer orden evaluada en el óptimo
        G, J, A = cG[j] - cG[i], cJ[j] - cJ[i], cA[-1] - (cA[j] - cA[i]); on = c["F"] * A > loss
        D = ETA * (s0 * (E @ (g0 + C["pv"]["gamma_per_K"] * Rt * G)) + C["pv"]["gamma_per_K"] * (E @ (Rt * J))) - w * c["F"] * R.OPT * (E @ on)
        ins = (L > L[i]) & (L < L[j]); wrong = np.where(ins, D < 0, D > 0) & (L != L[i]) & (L != L[j]); r["foc_violation"] = float((M.W * wrong) @ E.sum(1) / (M.W @ E.sum(1))); al.append(r)
    return pd.DataFrame(al)


def main(out, n):
    d = sample(n, C["seed"]); h = R.inputs(d); par = d.ALLSKY_SFC_PAR_TOT.to_numpy(float); S = M.Spectra; veg = M.ground_albedo(); rows = []
    E0 = poa(h, par, S()); add = lambda name, E, **k: rows.append(dict(case=name, **summary(E, k.pop("h", h), **k)))
    add("reference", E0)
    add("no PAR constraint", poa(h, par, S(), False)); add("clear-sky shape, no constraint", poa(h, par, S(mode="clear"), False)); add("clear-sky shape, constrained", poa(h, par, S(mode="clear")))
    add("vegetated ground below cloud", poa(h, par, S(rho_cloud=veg))); add("droplet radius 15 um", poa(h, par, S(r_um=15.))); add("droplet radius 6 um", poa(h, par, S(r_um=6.)))
    dbl = h | {"pw": h["pw"] * (2 - np.clip(h["dni"] / h["dni_c"], 0, 1))}; add("double vapour path in cloud", poa(dbl, par, S()))
    add("aerosol SSA 0.88", poa(h, par, S(ssa=.88))); add("water vapour +20%", poa(h | {"pw": h["pw"] * 1.2}, par, S())); add("horizontal plane", poa(h, par, S(), beta=0.))
    p = lambda **k: {**C["pv"], **k}; t = lambda **k: {**C["thermal"], **k}
    add("temperature coefficient -0.0026/K", E0, pv=p(gamma_per_K=-.0026)); add("temperature coefficient -0.0045/K", E0, pv=p(gamma_per_K=-.0045)); add("poorly ventilated module (U0=15)", E0, pv=p(U0=15.))
    add("fluid 35 C", E0, th=t(Tm_C=35.)); add("fluid 80 C", E0, th=t(Tm_C=80.)); add("evacuated (UL=1.2), 80 C", E0, th=t(UL=1.2, Tm_C=80.))
    add("clear float glass", E0, opt=M.glass_transmittance(3.2, "Rubin-clear") * M.absorber()); add("absorber cut-off 1.6 um", E0, opt=R.GLASS * M.absorber(t(cutoff_um=1.6)))
    w = lambda v: h | {"ws": np.broadcast_to(np.asarray(v, float), h["ws"].shape)}
    add("wind of each cell, from 10 m", E0, h=w(d.WCELL.to_numpy(float))); add("wind of each cell at 2 m", E0, h=w(d.WS2M.to_numpy(float)))
    add("uniform wind 1.5 m/s", E0, h=w(1.5)); add("uniform wind 3.5 m/s", E0, h=w(3.5))
    uv = R.UVA; uva = d.ALLSKY_SFC_UVA.to_numpy(float); b0, d0, _ = S()(h); F0 = sum(M.project(b0, d0, par)[:2])
    b3, d3, c3, ok = M.project_bands(b0, d0, np.vstack([uv, M.PAR]), [uva, par, M.W @ (b0 + d0)]); F3 = b3 + d3
    E3 = M.tilt(b3, d3, h["zen"], h["aoi"], veg, C["tilt_deg"]); add("ultraviolet of CERES as third band", E3)
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    # supuestos del balance térmico del módulo, luz retirada al colector y horas sin solución
    thr = {"response edge shifted with cell temperature": threshold_case(E0, *shifted_edge(E0, h))}
    for a_ in (.9, .7, .5): thr[f"heat balance, infrared absorptance {a_}"] = threshold_case(E0, *heat_balance(E0, h, a_))
    pd.DataFrame(thr).T.to_csv(out / "threshold_cases.csv", index_label="case")
    ls = rows[0]["lambda_star"]; wb = M.band_weights(ls, 4000); ga = (M.W * R.OPT) @ E0; q0 = M.useful_heat(ga, h["ta"]).sum()
    clip = S()(h)[2]["clipped"]; bn = [(300, 400), (400, 700), (700, 1100), (1100, 4000)]; sh = lambda X: [float(M.band_weights(*b) @ X.sum(1) / (M.W @ X.sum(1))) for b in bn]
    extra = dict(heat_lost_without_beyond=float(1 - M.useful_heat(ga - (wb * R.OPT) @ E0, h["ta"]).sum() / q0), heat_from_beyond_alone=float(M.useful_heat((wb * R.OPT) @ E0, h["ta"]).sum() / q0),
                 clipped_energy=float((M.W @ E0)[clip].sum() / (M.W @ E0).sum()), shares_all=sh(E0), shares_without_clipped=sh(E0[:, ~clip]))
    (out / "review_checks.json").write_text(json.dumps(extra, indent=1)); print(pd.DataFrame(thr).T.round(4).to_string()); print(json.dumps(extra))
    al = allocate(E0, h); al.to_csv(out / "allocation.csv", index=False)
    # tercera banda: ultravioleta de CERES (315-400 nm) junto con el visible y el total
    al3 = allocate(E3, h); one = al3[al3["empty"]].w.min(); r0, r3 = rows[0], rows[-1]; ref = uv @ F0.sum(1) / uva.sum()
    uvx = dict(uva_bias_reference=float(ref - 1), uva_bias_three_bands=float(uv @ F3.sum(1) / uva.sum() - 1), unsolved_energy=float(h["ghi"][~ok].sum() / h["ghi"].sum()),
               factors={k: [float(x) for x in np.percentile(c3[i][ok], [1, 50, 99])] for i, k in enumerate(("ultraviolet", "visible", "rest"))},
               shares_reference=sh(E0), shares_three_bands=sh(E3), electricity_change=float(r3["pv_eff"] * (M.W @ E3).sum() / (r0["pv_eff"] * (M.W @ E0).sum()) - 1),
               heat_change=float(r3["heat_eff"] * (M.W @ E3).sum() / (r0["heat_eff"] * (M.W @ E0).sum()) - 1), heat_to_electricity=[r0["heat_eff"] / r0["pv_eff"], r3["heat_eff"] / r3["pv_eff"]],
               collector_alone_from_w=[float(al[al["empty"]].w.min()), float(one)], allocation_w03=al3[al3.w == .3].iloc[0][["lo", "hi", "pv", "heat", "value"]].astype(float).to_dict())
    (out / "ultraviolet_variant.json").write_text(json.dumps(uvx, indent=1)); print(json.dumps(uvx, indent=1))
    print(pd.DataFrame(rows).round(4).to_string()); print(al.round(4).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--results", type=Path, default=HERE / "results"); a.add_argument("--n", type=int, default=30000); a = a.parse_args(); main(a.results, a.n)
